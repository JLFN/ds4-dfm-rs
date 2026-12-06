/* Qwen4-35B routed-expert cache -- the --moe-cache-mib shape.
 *
 * Reference: llama.cpp b12992 docs/moe-cache.md and
 * src/llama-moe-cache.cpp:960-1080. The experts stay host-cold in the model
 * map; a bounded device slot pool is filled on a routed miss; a large batch
 * bypasses the cache. This is the Qwen4 arm of the Gemma-4 lane
 * (ds4_gemma4_stream.inc), without the VQ record header: a Qwen4 expert is
 * three plain Q4_K slices at one fixed stride.
 *
 * The key is (layer, expert). One slot holds the gate, up and down slices of
 * the same expert, so a slot table has exactly the layout the routed matmuls
 * already read from the model map; the slot id replaces the expert id in the
 * kernel's id array. A hit therefore returns bytes identical to the resident
 * path: the option changes residency, never arithmetic.
 *
 * One pool serves every layer with a single LRU order, exactly as
 * llama.cpp's moe_cache_lru does (src/llama-moe-cache.cpp:26-52: one
 * `key_of` and one list pair over `n_slots`, with `slot_map[il][e]` only a
 * per-layer index). A per-layer partition sizes each layer for the worst
 * case and strands slots in cold layers; routing is skewed, so the shared
 * pool keeps the hot (layer, expert) pairs of the whole model. Decode width
 * is the default; a prefill chunk routes through the same pool only when
 * DS4_QWEN4_PREFILL_CACHE=1, because a pool smaller than one chunk's working
 * set gains nothing from cross-chunk reuse (bench/qwen4-2026-12-06). */

#ifndef DS4_QWEN4_CACHE_INC
#define DS4_QWEN4_CACHE_INC

/* Slots are counted from bytes at open; the knob is the only sizing input. */
enum {
    QWEN4_CACHE_MAX_MIB = 1 << 20, /* 1 TiB: past any card, never a wrap */
    QWEN4_CACHE_MAX_IDS = 32,      /* every routed family's top-k fits */
    QWEN4_CACHE_MAX_ROWS = 2,      /* one decode row plus one MTP draft row */
    /* The widest prefill chunk the slot lane accepts; the graph clamps to its
     * own capacity (the auto rule never exceeds 2,048). One int32 per id. */
    QWEN4_CACHE_MAX_PREFILL_ROWS = 16384,
};

typedef struct {
    uint64_t hits, misses, evictions, upload_bytes;
} ds4_qwen4_cache_stats;

typedef struct ds4_qwen4_cache {
    const ds4_model *model;
    uint32_t n_layer;        /* trunk layers cached, DS4_N_LAYER */
    uint32_t n_expert;       /* DS4_N_EXPERT */
    uint32_t n_used;         /* DS4_N_EXPERT_USED */
    uint32_t slots;          /* total slots, shared by every layer */
    uint64_t stride;         /* bytes of one gate/up/down expert slice */
    uint64_t gate_off[DS4_MAX_LAYER];
    uint64_t up_off[DS4_MAX_LAYER];
    uint64_t down_off[DS4_MAX_LAYER];
    /* The embedded nextn block's routed slices; cold like the trunk's. */
    uint64_t mtp_gate_off, mtp_up_off, mtp_down_off;
    /* (layer, expert) -> slot, or -1. One int32 per pair; the only
     * per-layer state the shared pool needs. */
    int32_t *slot_of;
    /* slot -> layer * n_expert + expert, or -1; the eviction book. */
    int32_t *key_of;
    /* LRU stamp per slot; 0 means never used. */
    uint64_t *used;
    uint32_t free_slots;     /* never-used slots left, over the whole pool */
    uint64_t clock;
    ds4_gpu_tensor *gate, *up, *down; /* [slots][stride] */
    /* [rows][n_used] int32, uploaded per layer. A prefill chunk routes every
     * row through the same pool when DS4_QWEN4_PREFILL_CACHE=1; decode uses
     * row 0 and the two-row MTP verify uses rows 0-1. */
    ds4_gpu_tensor *slot_ids;
    uint32_t max_rows;
    uint32_t id_rows;        /* rows qwen4_cache_route accepts */
    ds4_qwen4_cache_stats stats;
} ds4_qwen4_cache;

static uint64_t qwen4_moe_cache_bytes(void) {
    const char *v = getenv("DS4_QWEN4_MOE_CACHE_MIB");
    long mib = v ? strtol(v, NULL, 10) : 0;
    if (mib <= 0) { return 0; }
    if (mib > QWEN4_CACHE_MAX_MIB) { mib = QWEN4_CACHE_MAX_MIB; }
    return (uint64_t)mib << 20;
}

/* Bytes of one expert slice, computed exactly as the routed matmul does
 * (ds4_cuda.cu:34326 required_bytes / n_expert). */
static uint64_t qwen4_cache_expert_bytes(const ds4_tensor *w) {
    const gguf_type_info *info = tensor_type(w->type);
    if (!info || info->block_elems == 0) { return 0; }
    const uint64_t blocks = (w->dim[0] + info->block_elems - 1) /
                            info->block_elems;
    return w->dim[1] * blocks * info->block_bytes;
}

static void qwen4_cache_free(ds4_qwen4_cache *c) {
    if (!c) { return; }
#ifndef DS4_NO_GPU
    ds4_gpu_tensor_free(c->gate);
    ds4_gpu_tensor_free(c->up);
    ds4_gpu_tensor_free(c->down);
    ds4_gpu_tensor_free(c->slot_ids);
#endif
    free(c->slot_of);
    free(c->key_of);
    free(c->used);
    free(c);
}

static void qwen4_cache_report(const ds4_qwen4_cache *c) {
    if (!c) { return; }
    const uint64_t total = c->stats.hits + c->stats.misses;
    fprintf(stderr,
            "ds4: Qwen4 expert cache: %u slots (global LRU), %.0f MiB, "
            "hits %llu misses %llu evictions %llu (%.1f%% hit), "
            "uploaded %.0f MiB\n",
            c->slots,
            3.0 * (double)c->slots * (double)c->stride / 1048576.0,
            (unsigned long long)c->stats.hits,
            (unsigned long long)c->stats.misses,
            (unsigned long long)c->stats.evictions,
            total ? 100.0 * (double)c->stats.hits / (double)total : 0.0,
            (double)c->stats.upload_bytes / 1048576.0);
}

/* Build the per-layer partition. Returns NULL when the knob is off or the
 * artifact does not give every trunk layer the same routed slice; the
 * engine then refuses the open rather than running a half-sized pool. */
static ds4_qwen4_cache *qwen4_cache_create(const ds4_model *m,
                                           const ds4_weights *w,
                                           uint64_t bytes) {
    if (!m || !w || bytes == 0 || DS4_N_LAYER == 0 ||
        DS4_N_LAYER > DS4_MAX_LAYER || DS4_N_EXPERT == 0 ||
        DS4_N_EXPERT_USED == 0 || DS4_N_EXPERT_USED > QWEN4_CACHE_MAX_IDS) {
        return NULL;
    }
    const ds4_tensor *g0 = w->layer[0].ffn_gate_exps;
    const ds4_tensor *u0 = w->layer[0].ffn_up_exps;
    const ds4_tensor *d0 = w->layer[0].ffn_down_exps;
    if (!g0 || !u0 || !d0) { return NULL; }
    const uint64_t stride = qwen4_cache_expert_bytes(g0);
    if (!stride || stride != qwen4_cache_expert_bytes(u0) ||
        stride != qwen4_cache_expert_bytes(d0)) {
        fprintf(stderr,
                "ds4: Qwen4 expert cache: layer 0 slices are not equal\n");
        return NULL;
    }
    const uint64_t per_expert = 3u * stride;
    uint64_t slots = bytes / per_expert;
    if (slots > (uint64_t)DS4_N_LAYER * DS4_N_EXPERT) {
        slots = (uint64_t)DS4_N_LAYER * DS4_N_EXPERT;
    }
    if (slots < DS4_N_EXPERT_USED) {
        /* One token needs one slot per routed expert of its widest layer,
         * so a pool below top-k slots can never serve a decode step. */
        fprintf(stderr,
                "ds4: Qwen4 expert cache: %llu MiB gives %llu slots, "
                "below the top-%u decode minimum (%llu MiB)\n",
                (unsigned long long)(bytes >> 20),
                (unsigned long long)slots, DS4_N_EXPERT_USED,
                (unsigned long long)((per_expert * DS4_N_EXPERT_USED) >> 20));
        return NULL;
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps ||
            qwen4_cache_expert_bytes(l->ffn_gate_exps) != stride ||
            qwen4_cache_expert_bytes(l->ffn_up_exps) != stride ||
            qwen4_cache_expert_bytes(l->ffn_down_exps) != stride) {
            fprintf(stderr,
                    "ds4: Qwen4 expert cache: layer %u slices differ from "
                    "layer 0\n", il);
            return NULL;
        }
    }
    ds4_qwen4_cache *c = xcalloc(1, sizeof(*c));
    c->model = m;
    c->n_layer = DS4_N_LAYER;
    c->n_expert = DS4_N_EXPERT;
    c->n_used = DS4_N_EXPERT_USED;
    c->slots = (uint32_t)slots;
    c->stride = stride;
    for (uint32_t il = 0; il < c->n_layer; il++) {
        c->gate_off[il] = w->layer[il].ffn_gate_exps->abs_offset;
        c->up_off[il] = w->layer[il].ffn_up_exps->abs_offset;
        c->down_off[il] = w->layer[il].ffn_down_exps->abs_offset;
    }
    c->mtp_gate_off = w->qwen_mtp.ffn_gate_exps
        ? w->qwen_mtp.ffn_gate_exps->abs_offset : UINT64_MAX;
    c->mtp_up_off = w->qwen_mtp.ffn_up_exps
        ? w->qwen_mtp.ffn_up_exps->abs_offset : UINT64_MAX;
    c->mtp_down_off = w->qwen_mtp.ffn_down_exps
        ? w->qwen_mtp.ffn_down_exps->abs_offset : UINT64_MAX;
    c->slot_of = xmalloc((size_t)c->n_layer * c->n_expert *
                         sizeof(c->slot_of[0]));
    c->key_of = xmalloc((size_t)c->slots * sizeof(c->key_of[0]));
    c->used = xcalloc(c->slots, sizeof(c->used[0]));
    c->free_slots = c->slots;
    for (uint32_t i = 0; i < c->n_layer * c->n_expert; i++) {
        c->slot_of[i] = -1;
    }
    for (uint32_t i = 0; i < c->slots; i++) {
        c->key_of[i] = -1;
    }
#ifndef DS4_NO_GPU
    const uint64_t table_bytes = (uint64_t)c->slots * stride;
    c->gate = ds4_gpu_tensor_alloc(table_bytes);
    c->up = ds4_gpu_tensor_alloc(table_bytes);
    c->down = ds4_gpu_tensor_alloc(table_bytes);
    c->max_rows = 2u;
    c->id_rows = QWEN4_CACHE_MAX_PREFILL_ROWS;
    c->slot_ids = ds4_gpu_tensor_alloc(
        (uint64_t)c->id_rows * c->n_used * sizeof(int32_t));
    if (!c->gate || !c->up || !c->down || !c->slot_ids) {
        fprintf(stderr,
                "ds4: Qwen4 expert cache: device allocation of %.0f MiB "
                "failed\n", 3.0 * (double)table_bytes / 1048576.0);
        qwen4_cache_free(c);
        return NULL;
    }
#endif
    fprintf(stderr,
            "ds4: Qwen4 expert cache: %u slots (global LRU), %.0f MiB, "
            "slice %.0f KiB\n",
            c->slots,
            3.0 * (double)c->slots * (double)stride / 1048576.0,
            (double)stride / 1024.0);
    return c;
}

/* Least-recently-used slot of the shared pool. Slots are few (thousands at
 * 6 GiB), so the linear scan is cheaper than an index that has to stay
 * coherent. The plan touches each slot it fills, so a slot filled by the
 * current layer is never the oldest. */
static int32_t qwen4_cache_evict(ds4_qwen4_cache *c) {
    uint32_t victim = 0;
    for (uint32_t s = 1; s < c->slots; s++) {
        if (c->used[s] < c->used[victim]) { victim = s; }
    }
    const int32_t key = c->key_of[victim];
    if (key >= 0) { c->slot_of[key] = -1; }
    c->stats.evictions++;
    return (int32_t)victim;
}

/* Translate the selected experts of `n_rows` rows into pool slots and upload
 * the id array the slot GEMMs read. n_rows is 1 for an ordinary decode token,
 * 2 for the MTP verify, and the prefill chunk width when that lane is on. */
/* Async fill by default; DS4_QWEN4_MOE_ASYNC=0 keeps the blocking copy for an
 * A/B against the previous behaviour. */
static bool qwen4_cache_async_ok(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("DS4_QWEN4_MOE_ASYNC");
        cached = (v && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Submit one expert's three routed slices into its slot. Non-blocking on the
 * compute stream: the slot GEMMs are queued after this route on the same
 * stream and see the data in order (llama-moe-cache.cpp:951 fills the same
 * way and syncs only to read the routing ids, which this route also does). */
static bool qwen4_cache_fill(ds4_qwen4_cache *c, uint32_t il, uint32_t e,
                             uint32_t s) {
#ifdef DS4_NO_GPU
    (void)c; (void)il; (void)e; (void)s;
    return false;
#else
    const uint8_t *map = (const uint8_t *)c->model->map;
    const uint64_t dst = (uint64_t)s * c->stride;
    const uint64_t src = (uint64_t)e * c->stride;
    if (qwen4_cache_async_ok()) {
        return ds4_gpu_tensor_write_async(c->gate, dst,
                                          map + c->gate_off[il] + src, c->stride) &&
               ds4_gpu_tensor_write_async(c->up, dst,
                                          map + c->up_off[il] + src, c->stride) &&
               ds4_gpu_tensor_write_async(c->down, dst,
                                          map + c->down_off[il] + src, c->stride);
    }
    return ds4_gpu_tensor_write(c->gate, dst,
                                map + c->gate_off[il] + src, c->stride) &&
           ds4_gpu_tensor_write(c->up, dst,
                                map + c->up_off[il] + src, c->stride) &&
           ds4_gpu_tensor_write(c->down, dst,
                                map + c->down_off[il] + src, c->stride);
#endif
}

static bool qwen4_cache_route(ds4_qwen4_cache *c,
                              uint32_t il,
                              const ds4_gpu_tensor *selected,
                              uint32_t n_rows) {
#ifdef DS4_NO_GPU
    (void)c; (void)il; (void)selected;
    return false;
#else
    if (!c || !selected || il >= c->n_layer ||
        c->n_used > QWEN4_CACHE_MAX_IDS ||
        n_rows == 0u || n_rows > c->id_rows) {
        return false;
    }
    /* Diagnostic only: the readback and the fills are host-serialized, so
     * their share of a decode token decides whether the next change is a
     * faster source (pinned) or less work (routing). DS4_QWEN4_CACHE_PROBE=1.
     * Prefill widths are excluded: their cost is per chunk, not per token. */
    static int probe = -1;
    static uint64_t probe_read_ns, probe_fill_ns, probe_misses, probe_calls;
    if (probe < 0) {
        const char *v = getenv("DS4_QWEN4_CACHE_PROBE");
        probe = (v && v[0] == '1') ? 1 : 0;
    }
    const bool probe_here = probe && n_rows <= c->max_rows;
    struct timespec probe_t0, probe_t1;
    if (probe_here) { clock_gettime(CLOCK_MONOTONIC, &probe_t0); }
    const uint64_t misses_before = c->stats.misses;
    const uint64_t id_bytes =
        (uint64_t)n_rows * c->n_used * sizeof(int32_t);
    /* Prefill widths need rows*top-k entries; the decode path's stack arrays
     * cannot hold them, so both cases share one heap pair. */
    int32_t *ids = xmalloc((size_t)id_bytes);
    int32_t *slots = xmalloc((size_t)id_bytes);
    if (!ds4_gpu_tensor_read(selected, 0, ids, id_bytes)) {
        free(ids);
        free(slots);
        return false;
    }
    if (probe_here) {
        clock_gettime(CLOCK_MONOTONIC, &probe_t1);
        probe_read_ns += (uint64_t)(probe_t1.tv_sec - probe_t0.tv_sec) * 1000000000u +
                         (uint64_t)(probe_t1.tv_nsec - probe_t0.tv_nsec);
    }
    for (uint32_t row = 0; row < n_rows; row++) {
      for (uint32_t i = 0; i < c->n_used; i++) {
        const int32_t e = ids[row * c->n_used + i];
        if (e < 0 || (uint32_t)e >= c->n_expert) {
            free(ids);
            free(slots);
            return false;
        }
        int32_t s = c->slot_of[(size_t)il * c->n_expert + (uint32_t)e];
        if (s < 0) {
            if (c->free_slots > 0) {
                s = (int32_t)(--c->free_slots);
            } else {
                s = qwen4_cache_evict(c);
            }
            if (!qwen4_cache_fill(c, il, (uint32_t)e, (uint32_t)s)) {
                free(ids);
                free(slots);
                return false;
            }
            c->slot_of[(size_t)il * c->n_expert + (uint32_t)e] = s;
            c->key_of[(size_t)s] = (int32_t)(il * c->n_expert + (uint32_t)e);
            c->stats.misses++;
            c->stats.upload_bytes += 3u * c->stride;
        } else {
            c->stats.hits++;
        }
        c->used[(size_t)s] = ++c->clock;
        slots[row * c->n_used + i] = s;
      }
    }
    free(ids);
    const bool ok = qwen4_cache_async_ok()
        ? (ds4_gpu_tensor_write_async(c->slot_ids, 0, slots, id_bytes) != 0)
        : (ds4_gpu_tensor_write(c->slot_ids, 0, slots, id_bytes) != 0);
    free(slots);
    if (probe_here) {
        struct timespec t2;
        clock_gettime(CLOCK_MONOTONIC, &t2);
        probe_fill_ns += (uint64_t)(t2.tv_sec - probe_t1.tv_sec) * 1000000000u +
                         (uint64_t)(t2.tv_nsec - probe_t1.tv_nsec);
        probe_misses += c->stats.misses - misses_before;
        if (++probe_calls == c->n_layer) {
            fprintf(stderr,
                    "ds4: Qwen4 cache probe: read %.2f + fill %.2f ms/token, "
                    "misses %llu\n",
                    (double)probe_read_ns / 1e6, (double)probe_fill_ns / 1e6,
                    (unsigned long long)probe_misses);
            probe_read_ns = probe_fill_ns = probe_misses = probe_calls = 0;
        }
    }
    return ok;
#endif
}

/* True when `off` starts a routed-expert slice. The dense lane keeps those
 * in the host map: they are what the slot pool fills from. */
static bool qwen4_cache_is_expert_off(const ds4_qwen4_cache *c, uint64_t off) {
    for (uint32_t il = 0; il < c->n_layer; il++) {
        if (off == c->gate_off[il] || off == c->up_off[il] ||
            off == c->down_off[il]) {
            return true;
        }
    }
    return off == c->mtp_gate_off || off == c->mtp_up_off ||
           off == c->mtp_down_off;
}

/* Diagnostic: append a prefill layer's routing map to the file named by
 * DS4_QWEN4_ROUTE_DUMP. The dump is the (layer, rows, ids) stream in
 * execution order, so an offline simulator can replay any slot policy
 * (LRU size, pinning, cross-chunk reuse) before one is implemented. Off by
 * default; the readback syncs the stream, so it never runs in a timed pass. */
static void qwen4_route_dump(const ds4_gpu_tensor *selected, uint32_t il,
                             uint32_t n_rows, uint32_t n_used) {
#ifdef DS4_NO_GPU
    (void)selected; (void)il; (void)n_rows; (void)n_used;
#else
    const char *path = getenv("DS4_QWEN4_ROUTE_DUMP");
    if (!path || !path[0] || !selected || n_rows == 0u || n_used == 0u) {
        return;
    }
    static FILE *out;
    static int failed;
    if (!out && !failed) {
        out = fopen(path, "wb");
        if (out) { setvbuf(out, NULL, _IONBF, 0); }
        else { failed = 1; }
    }
    if (!out) { return; }
    const uint64_t bytes = (uint64_t)n_rows * n_used * sizeof(int32_t);
    int32_t *ids = xmalloc((size_t)bytes);
    if (ds4_gpu_tensor_read(selected, 0, ids, bytes)) {
        const uint32_t hdr[3] = { il, n_rows, n_used };
        fwrite(hdr, sizeof(hdr), 1, out);
        fwrite(ids, 1, bytes, out);
    }
    free(ids);
#endif
}

static int qwen4_cache_tensor_cmp(const void *a, const void *b) {
    const ds4_tensor *ta = *(const ds4_tensor *const *)a;
    const ds4_tensor *tb = *(const ds4_tensor *const *)b;
    if (ta->abs_offset < tb->abs_offset) { return -1; }
    if (ta->abs_offset > tb->abs_offset) { return 1; }
    return 0;
}

/* Promote the non-expert spans to device memory on a discrete card. The
 * automatic eager pass is integrated-only (ds4_cuda.cu:7380); this is the
 * named discrete request for the same populate path. Without it every
 * decode token reads ~3.2 GiB of dense weights across PCIe, which dominates
 * the expert cache's gain (measured 12.11 s -> 10.73 s on a 60-token run
 * before this span lane existed). */
static bool qwen4_cache_promote_dense(ds4_qwen4_cache *c) {
#ifdef DS4_NO_GPU
    (void)c;
    return true;
#else
    if (!c || !c->model) { return true; }
    /* Diagnostic kill switch: the mapped lane stays available and is the
     * pre-Phase-5 behaviour. */
    if (getenv("DS4_QWEN4_NO_RESIDENT_DENSE") != NULL) { return true; }
    const ds4_model *m = c->model;
    if (!m->map || m->n_tensors == 0) { return true; }
    const uint32_t n = (uint32_t)m->n_tensors;
    const ds4_tensor **order = xmalloc((size_t)n * sizeof(order[0]));
    for (uint32_t i = 0; i < n; i++) { order[i] = &m->tensors[i]; }
    qsort(order, n, sizeof(order[0]), qwen4_cache_tensor_cmp);
    uint64_t span_off = 0, span_end = 0;
    uint64_t promoted = 0;
    uint32_t spans = 0, refused = 0;
    bool ok = true;
    for (uint32_t i = 0; i < n && ok; i++) {
        const ds4_tensor *t = order[i];
        if (t->bytes == 0 || qwen4_cache_is_expert_off(c, t->abs_offset)) {
            continue;
        }
        if (t->abs_offset > m->size || t->bytes > m->size - t->abs_offset) {
            ok = false;
            break;
        }
        const uint64_t end = t->abs_offset + t->bytes;
        /* The unit compiler merges across gaps up to 64 KiB; the gaps are
         * GGUF alignment padding, so one device span covers both tensors. */
        if (span_end && t->abs_offset <= span_end + 65536u) {
            if (end > span_end) { span_end = end; }
            continue;
        }
        if (span_end) {
            const int rc = ds4_gpu_cache_model_range_explicit(
                m->map, m->size, span_off, span_end - span_off,
                "qwen4-dense");
            spans++;
            if (rc == 1) { promoted += span_end - span_off; }
            else if (rc == 0) { ok = false; }
            else { refused++; }
        }
        span_off = t->abs_offset;
        span_end = end;
    }
    if (ok && span_end) {
        const int rc = ds4_gpu_cache_model_range_explicit(
            m->map, m->size, span_off, span_end - span_off, "qwen4-dense");
        spans++;
        if (rc == 1) { promoted += span_end - span_off; }
        else if (rc == 0) { ok = false; }
        else { refused++; }
    }
    free(order);
    if (!ok) {
        fprintf(stderr,
                "ds4: Qwen4 dense residency failed after %.2f GiB\n",
                (double)promoted / 1073741824.0);
        return false;
    }
    fprintf(stderr,
            "ds4: Qwen4 dense residency: %u spans, %.2f GiB device, "
            "%u refused by the weight-cache budget\n",
            spans, (double)promoted / 1073741824.0, refused);
    return true;
#endif
}

#endif
