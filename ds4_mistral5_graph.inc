/* Mistral 5 GPU graph: per-session persistent caches, transient scratch,
 * SSD routed-expert LRU streaming, embedded MTP predict and GDP rollback.
 * Included once by ds4.c inside #ifndef DS4_NO_GPU after
 * ds4_mistral5_ref.inc; no other translation unit includes this file.
 *
 * Source: pr-1421 (0454c459) ds4.c:64820-64930 (ds4_m5_gpu_graph) and
 * ds4.c:74325-75635 (helpers, SSD LRU, alloc/reset/free, forward_tokens_ex,
 * snap_copy/restore, mtp_predict_ex). Deviations, all forced by local
 * headers:
 *   - pr-1421 decode-graph fast paths (ds4_gpu_decode_graph_begin/end/abort/
 *     supported, ds4_decode_graph_key, ds4_gpu_decode_graphs_invalidate) are
 *     absent here; forward_tokens_ex, snap_copy and mtp_predict_ex always use
 *     the eager ds4_gpu_begin_commands/end_commands path, so pos0 is passed
 *     directly to every kernel and d_pos0 is never bound or read.
 *   - m5_graph_dense_mm uses local ds4_gpu_matmul_q8_0_tensor (Q8_0 with
 *     in_dim % 32 == 0), f16/f32 APIs, and ds4_gpu_m5_dense_gemv_tensor for
 *     every other type (qwen4_matmul_q8_0_tensor and matmul_quant_tensor do
 *     not exist here).
 *   - m5_tp_sum_partial fails for tp_world == 2 because
 *     ds4_gpu_tp_gate_encode/ds4_gpu_tp_big_gate_encode are absent; tp_*
 *     fields remain for layout parity and this tree keeps tp_world = 0.
 *   - SSD LRU default slot budget uses ds4_gpu_mem_info free bytes in place
 *     of ds4_gpu_recommended_working_set_size (8 GiB fallback when 0).
 *   - ds4_gpu_indexer_topk_tensor passes the local trailing (0, UINT32_MAX)
 *     legacy arguments (ds4_gpu.h:830-844).
 *   - The vision embedding row comes from local m5_ref_row instead of
 *     qwen4_ref_row.
 * Everything else (SSD LRU, MTP predict, tensor sizes, kernel arguments and
 * ordering) mirrors the pr-1421 lines above. */

typedef struct {
    uint32_t ctx_cap;
    uint32_t cap_tokens;
    uint32_t pos;
    uint32_t logit_rows_cap;
    /* Persistent per-block caches */
    ds4_gpu_tensor *kv_k[DS4_MAX_LAYER];
    ds4_gpu_tensor *kv_v[DS4_MAX_LAYER];
    ds4_gpu_tensor *idx_k[DS4_MAX_LAYER];
    bool            kv_nvfp4;       /* K/V and DSA index keys in NVFP4 blocks */
    uint64_t        kv_row_bytes;   /* F32: kv_dim*4; NVFP4: (kv_dim/64)*36 */
    uint64_t        idx_row_bytes;  /* F32: idx_dim*4; NVFP4: padded blocks*36 */
    ds4_gpu_tensor *idx_k_norm;     /* [cap_tokens, idx_dim] F32 scratch for NVFP4 store */
    ds4_gpu_tensor *gdp_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdp_q_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdp_k_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdp_v_hist[DS4_MAX_LAYER];
    /* Transient scratch for up to cap_tokens */
    ds4_gpu_tensor *token_ids;
    ds4_gpu_tensor *R;
    ds4_gpu_tensor *R_in;
    ds4_gpu_tensor *normed;
    ds4_gpu_tensor *rx;
    ds4_gpu_tensor *u;
    ds4_gpu_tensor *u_sh;
    ds4_gpu_tensor *q_buf;
    ds4_gpu_tensor *k_buf;
    ds4_gpu_tensor *v_buf;
    ds4_gpu_tensor *q_conv;
    ds4_gpu_tensor *k_conv;
    ds4_gpu_tensor *v_conv;
    ds4_gpu_tensor *dec_buf;
    ds4_gpu_tensor *beta_buf;
    ds4_gpu_tensor *gate_buf;
    ds4_gpu_tensor *o_buf;
    ds4_gpu_tensor *normed_o;
    ds4_gpu_tensor *idx_qin;
    ds4_gpu_tensor *idx_qi;
    ds4_gpu_tensor *idx_ki_raw;
    ds4_gpu_tensor *idx_wi;
    ds4_gpu_tensor *idx_scores;
    ds4_gpu_tensor *idx_sel;
    ds4_gpu_tensor *ffn_h;
    ds4_gpu_tensor *router_logits;
    ds4_gpu_tensor *top_idx;
    ds4_gpu_tensor *top_w;
    ds4_gpu_tensor *latent;
    ds4_gpu_tensor *routed_acc;
    ds4_gpu_tensor *routed_norm;
    ds4_gpu_tensor *moe_h;
    ds4_gpu_tensor *logits;
    ds4_gpu_tensor *argmax_id;      /* [2] int32 GPU argmax output for greedy decode & MTP */
    ds4_gpu_tensor *d_pos0;         /* unused: kept for pr-1421 layout parity */
    /* Optional SSD routed-expert LRU cache (--ssd-streaming) */
    bool            ssd_streaming;
    bool            ssd_direct_ptr;
    int             ssd_fd;
    uint32_t        ssd_n_slots;
    uint64_t        ssd_up_exp_bytes;
    uint64_t        ssd_dn_exp_bytes;
    ds4_gpu_tensor *ssd_up_pool;
    ds4_gpu_tensor *ssd_dn_pool;
    ds4_gpu_tensor *ssd_slots_gpu;
    int32_t        *ssd_slot_key;   /* (il << 16) | expert, or -1 */
    uint64_t       *ssd_slot_lru;
    int32_t        *ssd_lru_prev;   /* O(1) doubly-linked LRU prev (-1 = head) */
    int32_t        *ssd_lru_next;   /* O(1) doubly-linked LRU next (-1 = tail) */
    int32_t         ssd_lru_head;   /* MRU slot */
    int32_t         ssd_lru_tail;   /* LRU victim slot */
    uint32_t        ssd_free_next;  /* next never-used slot index */
    int32_t        *ssd_layer_slot; /* [n_blocks * n_experts] -> slot or -1 */
    int32_t        *ssd_top_idx_host;
    int32_t        *ssd_slots_host;
    uint8_t        *ssd_stage_buf;
    uint64_t        ssd_stage_cap;
    uint64_t        ssd_clock;
    uint64_t        ssd_hits;
    uint64_t        ssd_misses;
    double          ssd_wait_ms;
    double          ssd_io_ms;
    /* Optional 2-rank Tensor Parallel fields (deferred: tp_world stays 0) */
    uint32_t        tp_world;
    uint32_t        tp_rank;
    ds4_gpu_tensor **tp_out;
    ds4_gpu_tensor **tp_in;
    ds4_gpu_tensor *tp_idx;         /* [T * K] local expert index or -1 */
    ds4_gpu_tensor *tp_w;           /* [T * K] local expert weight or 0 */
    /* Optional embedded MTP predictor scratch + GDP rollback snapshot */
    ds4_gpu_tensor *mtp_h;          /* [2, E] last 1-2 trunk readout rows */
    ds4_gpu_tensor *mtp_e_raw;      /* [E] */
    ds4_gpu_tensor *mtp_cat;        /* [2 * E] */
    ds4_gpu_tensor *mtp_x;          /* [E] */
    ds4_gpu_tensor *mtp_xn;         /* [E] */
    ds4_gpu_tensor *mtp_ffh;        /* [FD] */
    ds4_gpu_tensor *mtp_y;          /* [E] */
    ds4_gpu_tensor *mtp_logits;     /* [V] */
    ds4_gpu_tensor *mtp_kv_k;       /* [ctx_cap, KV_DIM] MTP attention KV cache */
    ds4_gpu_tensor *mtp_kv_v;       /* [ctx_cap, KV_DIM] */
    ds4_gpu_tensor *mtp_idx_k;      /* [ctx_cap, dsa_head_dim] MTP DSA indexer key cache */
    uint32_t        mtp_pos;
    const ds4_vision_span *vis_spans;
    size_t          vis_span_count;
    ds4_gpu_tensor *mtp_snap_gdp_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *mtp_snap_gdp_q_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *mtp_snap_gdp_k_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *mtp_snap_gdp_v_hist[DS4_MAX_LAYER];
    uint32_t        mtp_h_rows;
} ds4_m5_gpu_graph;

static bool m5_graph_alloc(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                           uint32_t ctx_cap, uint32_t cap_tokens, uint32_t logit_rows,
                           bool ssd_streaming, uint32_t ssd_cache_experts, uint64_t ssd_cache_bytes,
                           bool kv_nvfp4);
static void m5_graph_reset(ds4_m5_gpu_graph *g);
static void m5_graph_free(ds4_m5_gpu_graph *g);
static bool m5_graph_forward_tokens(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                    const int *tokens, uint32_t n_tokens, bool all_logits, float *logits_out);
static bool m5_graph_forward_tokens_ex(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       const int *tokens, uint32_t n_tokens, bool all_logits,
                                       float *logits_out, int32_t *argmax_out);
static bool m5_graph_mtp_predict(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t h_row, int tok, float *logits_out);
static bool m5_graph_mtp_predict_ex(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                    uint32_t h_row, int tok, float *logits_out, int32_t *argmax_out);
static bool m5_graph_snap_restore(ds4_m5_gpu_graph *g);

static ds4_gpu_tensor *m5_alloc_f32(uint64_t n) {
    return ds4_gpu_tensor_alloc((n ? n : 1u) * sizeof(float));
}

static ds4_gpu_tensor *m5_alloc_i32(uint64_t n) {
    return ds4_gpu_tensor_alloc((n ? n : 1u) * sizeof(int32_t));
}

static bool m5_graph_dense_mm(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                              const ds4_gpu_tensor *x, uint32_t T) {
    const uint64_t in_dim = w->dim[0];
    const uint64_t out_dim = w->ndim >= 2 ? w->dim[1] : 1u;
    int rc = 0;
    switch (w->type) {
    case DS4_TENSOR_Q8_0:
        /* Deviation: local tree has no qwen4 Q8_0 matmul; Q8_0 needs a
         * 32-value block multiple, anything else takes the m5 dense GEMV. */
        if ((in_dim & 31u) == 0u) {
            rc = ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, w->abs_offset, in_dim, out_dim, x, T);
            break;
        }
        rc = ds4_gpu_m5_dense_gemv_tensor(out, x, m->map, m->size, w->abs_offset, w->type,
                                          T, (uint32_t)in_dim, (uint32_t)out_dim);
        break;
    case DS4_TENSOR_F16:
        rc = ds4_gpu_matmul_f16_tensor(out, m->map, m->size, w->abs_offset, in_dim, out_dim, x, T);
        break;
    case DS4_TENSOR_F32:
        rc = ds4_gpu_matmul_f32_tensor(out, m->map, m->size, w->abs_offset, in_dim, out_dim, x, T);
        break;
    default:
        /* Deviation: no ds4_gpu_matmul_quant_tensor here; Q4_0/Q4_K (and the
         * other quant types) use the m5 dense dispatcher. */
        rc = ds4_gpu_m5_dense_gemv_tensor(out, x, m->map, m->size, w->abs_offset, w->type,
                                          T, (uint32_t)in_dim, (uint32_t)out_dim);
        break;
    }
    return rc != 0;
}

static void m5_graph_free(ds4_m5_gpu_graph *g) {
    if (!g) return;
    if (g->ssd_streaming && getenv("DS4_M5_PROFILE")) {
        fprintf(stderr, "ds4: m5 ssd profile: hits=%llu misses=%llu (hit_rate=%.1f%%) wait_ms=%.1f io_ms=%.1f\n",
                (unsigned long long)g->ssd_hits, (unsigned long long)g->ssd_misses,
                (g->ssd_hits + g->ssd_misses) ? (100.0 * (double)g->ssd_hits / (double)(g->ssd_hits + g->ssd_misses)) : 0.0,
                g->ssd_wait_ms, g->ssd_io_ms);
    }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(g->kv_k[il]);
        ds4_gpu_tensor_free(g->kv_v[il]);
        ds4_gpu_tensor_free(g->idx_k[il]);
        ds4_gpu_tensor_free(g->gdp_state[il]);
        ds4_gpu_tensor_free(g->gdp_q_hist[il]);
        ds4_gpu_tensor_free(g->gdp_k_hist[il]);
        ds4_gpu_tensor_free(g->gdp_v_hist[il]);
        ds4_gpu_tensor_free(g->mtp_snap_gdp_state[il]);
        ds4_gpu_tensor_free(g->mtp_snap_gdp_q_hist[il]);
        ds4_gpu_tensor_free(g->mtp_snap_gdp_k_hist[il]);
        ds4_gpu_tensor_free(g->mtp_snap_gdp_v_hist[il]);
    }
    ds4_gpu_tensor_free(g->mtp_h);
    ds4_gpu_tensor_free(g->mtp_e_raw);
    ds4_gpu_tensor_free(g->mtp_cat);
    ds4_gpu_tensor_free(g->mtp_x);
    ds4_gpu_tensor_free(g->mtp_xn);
    ds4_gpu_tensor_free(g->mtp_ffh);
    ds4_gpu_tensor_free(g->mtp_y);
    ds4_gpu_tensor_free(g->mtp_logits);
    ds4_gpu_tensor_free(g->mtp_kv_k);
    ds4_gpu_tensor_free(g->mtp_kv_v);
    ds4_gpu_tensor_free(g->mtp_idx_k);
    ds4_gpu_tensor_free(g->token_ids);
    ds4_gpu_tensor_free(g->R);
    ds4_gpu_tensor_free(g->R_in);
    ds4_gpu_tensor_free(g->normed);
    ds4_gpu_tensor_free(g->rx);
    ds4_gpu_tensor_free(g->u);
    ds4_gpu_tensor_free(g->u_sh);
    ds4_gpu_tensor_free(g->q_buf);
    ds4_gpu_tensor_free(g->k_buf);
    ds4_gpu_tensor_free(g->v_buf);
    ds4_gpu_tensor_free(g->q_conv);
    ds4_gpu_tensor_free(g->k_conv);
    ds4_gpu_tensor_free(g->v_conv);
    ds4_gpu_tensor_free(g->dec_buf);
    ds4_gpu_tensor_free(g->beta_buf);
    ds4_gpu_tensor_free(g->gate_buf);
    ds4_gpu_tensor_free(g->o_buf);
    ds4_gpu_tensor_free(g->normed_o);
    ds4_gpu_tensor_free(g->idx_qin);
    ds4_gpu_tensor_free(g->idx_qi);
    ds4_gpu_tensor_free(g->idx_ki_raw);
    ds4_gpu_tensor_free(g->idx_k_norm);
    ds4_gpu_tensor_free(g->idx_wi);
    ds4_gpu_tensor_free(g->idx_scores);
    ds4_gpu_tensor_free(g->idx_sel);
    ds4_gpu_tensor_free(g->ffn_h);
    ds4_gpu_tensor_free(g->router_logits);
    ds4_gpu_tensor_free(g->top_idx);
    ds4_gpu_tensor_free(g->top_w);
    ds4_gpu_tensor_free(g->tp_idx);
    ds4_gpu_tensor_free(g->tp_w);
    ds4_gpu_tensor_free(g->latent);
    ds4_gpu_tensor_free(g->routed_acc);
    ds4_gpu_tensor_free(g->routed_norm);
    ds4_gpu_tensor_free(g->moe_h);
    ds4_gpu_tensor_free(g->logits);
    ds4_gpu_tensor_free(g->argmax_id);
    ds4_gpu_tensor_free(g->d_pos0);
    ds4_gpu_tensor_free(g->ssd_up_pool);
    ds4_gpu_tensor_free(g->ssd_dn_pool);
    ds4_gpu_tensor_free(g->ssd_slots_gpu);
    free(g->ssd_slot_key);
    free(g->ssd_slot_lru);
    free(g->ssd_lru_prev);
    free(g->ssd_lru_next);
    free(g->ssd_layer_slot);
    free(g->ssd_top_idx_host);
    free(g->ssd_slots_host);
    free(g->ssd_stage_buf);
    memset(g, 0, sizeof(*g));
}

static double m5_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static bool m5_ssd_pread_exact(int fd, void *buf, uint64_t nbytes, uint64_t offset) {
    uint8_t *p = (uint8_t *)buf;
    uint64_t done = 0;
    while (done < nbytes) {
        const ssize_t n = pread(fd, p + done, (size_t)(nbytes - done), (off_t)(offset + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += (uint64_t)n;
    }
    return true;
}

static inline void m5_ssd_lru_touch(ds4_m5_gpu_graph *g, int32_t s) {
    if (s == g->ssd_lru_head) return;
    const int32_t p = g->ssd_lru_prev[s];
    const int32_t n = g->ssd_lru_next[s];
    if (p >= 0) g->ssd_lru_next[p] = n;
    if (n >= 0) g->ssd_lru_prev[n] = p;
    else if (g->ssd_lru_tail == s) g->ssd_lru_tail = p;
    g->ssd_lru_prev[s] = -1;
    g->ssd_lru_next[s] = g->ssd_lru_head;
    if (g->ssd_lru_head >= 0) g->ssd_lru_prev[g->ssd_lru_head] = s;
    else g->ssd_lru_tail = s;
    g->ssd_lru_head = s;
}

static inline void m5_ssd_lru_insert_head(ds4_m5_gpu_graph *g, int32_t s) {
    g->ssd_lru_prev[s] = -1;
    g->ssd_lru_next[s] = g->ssd_lru_head;
    if (g->ssd_lru_head >= 0) g->ssd_lru_prev[g->ssd_lru_head] = s;
    else g->ssd_lru_tail = s;
    g->ssd_lru_head = s;
}

typedef struct {
    int32_t  victim;
    uint32_t expert;
} m5_ssd_miss_job;

typedef struct {
    int              fd;
    uint64_t         up_base;
    uint64_t         dn_base;
    uint64_t         up_bytes;
    uint64_t         dn_bytes;
    uint8_t         *up_pool_ptr;
    uint8_t         *dn_pool_ptr;
    const m5_ssd_miss_job *jobs;
    uint32_t         n_jobs;
    uint32_t         worker_id;
    uint32_t         n_workers;
    int              use_job_idx;
    int              failed;
} m5_ssd_pread_ctx;

#ifndef __APPLE__
static void *m5_ssd_pread_worker(void *arg) {
    m5_ssd_pread_ctx *c = (m5_ssd_pread_ctx *)arg;
    for (uint32_t idx = c->worker_id; idx < c->n_jobs; idx += c->n_workers) {
        const uint32_t e = c->jobs[idx].expert;
        const uint64_t dst_slot = c->use_job_idx ? (uint64_t)idx : (uint64_t)c->jobs[idx].victim;
        if (!m5_ssd_pread_exact(c->fd, c->up_pool_ptr + dst_slot * c->up_bytes,
                                c->up_bytes, c->up_base + (uint64_t)e * c->up_bytes) ||
            !m5_ssd_pread_exact(c->fd, c->dn_pool_ptr + dst_slot * c->dn_bytes,
                                c->dn_bytes, c->dn_base + (uint64_t)e * c->dn_bytes)) {
            c->failed = 1;
            break;
        }
    }
    return NULL;
}
#endif

/* Populate GPU LRU expert cache slots for layer `il` given `top_idx[T*K]`,
 * then upload the slot indices into `g->ssd_slots_gpu`.
 * `top_idx` must already be populated in `g->ssd_top_idx_host` before calling. */
static bool m5_ssd_prepare_layer_from_host(ds4_m5_gpu_graph *g, const ds4_layer_weights *l,
                                           uint32_t il, uint32_t T) {
    const double t0 = m5_now_ms();
    const uint32_t K = DS4_N_EXPERT_USED;
    const uint32_t NE = DS4_N_EXPERT;
    const uint32_t total = T * K;
    const uint32_t tp_low = NE / 2u;
    const uint32_t exp_first = (g->tp_world == 2u && g->tp_rank == 1u) ? tp_low : 0u;
    const uint32_t exp_end   = (g->tp_world == 2u) ? (g->tp_rank == 1u ? NE : tp_low) : NE;
    const int32_t *top_idx = g->ssd_top_idx_host;
    int32_t *slots = g->ssd_slots_host;

    /* Pin any already-cached experts needed by this chunk first so LRU eviction
     * cannot evict a peer expert in the same chunk. */
    const uint64_t pin_mark = ++g->ssd_clock;
    int32_t *layer_map = g->ssd_layer_slot + (size_t)il * NE;
    for (uint32_t i = 0; i < total; i++) {
        const uint32_t e = (uint32_t)top_idx[i];
        if (e < exp_first || e >= exp_end) continue;
        const int32_t slot = layer_map[e];
        if (slot >= 0) {
            g->ssd_slot_lru[slot] = pin_mark;
            m5_ssd_lru_touch(g, slot);
        }
    }

    m5_ssd_miss_job miss_stack[256];
    m5_ssd_miss_job *misses = total <= 256u ? miss_stack : xmalloc((size_t)total * sizeof(m5_ssd_miss_job));
    uint32_t n_miss = 0;
    bool ok = true;

    for (uint32_t i = 0; i < total; i++) {
        const uint32_t e = (uint32_t)top_idx[i];
        if (e < exp_first || e >= exp_end) {
            slots[i] = -1;
            continue;
        }
        int32_t slot = layer_map[e];
        if (slot >= 0) {
            g->ssd_slot_lru[slot] = pin_mark;
            g->ssd_hits++;
            slots[i] = slot;
            continue;
        }
        /* Pick free slot or oldest unpinned LRU tail in O(1) amortized */
        int32_t victim = -1;
        if (g->ssd_free_next < g->ssd_n_slots) {
            victim = (int32_t)(g->ssd_free_next++);
            m5_ssd_lru_insert_head(g, victim);
        } else {
            for (int32_t s = g->ssd_lru_tail; s >= 0; s = g->ssd_lru_prev[s]) {
                if (g->ssd_slot_lru[s] < pin_mark) {
                    victim = s;
                    break;
                }
            }
            if (victim < 0) { ok = false; break; }
            m5_ssd_lru_touch(g, victim);
        }

        if (g->ssd_slot_key[victim] >= 0) {
            const uint32_t old_il = (uint32_t)g->ssd_slot_key[victim] >> 16;
            const uint32_t old_e = (uint32_t)g->ssd_slot_key[victim] & 0xffffu;
            g->ssd_layer_slot[(size_t)old_il * NE + old_e] = -1;
        }

        g->ssd_slot_key[victim] = (int32_t)((il << 16) | e);
        g->ssd_slot_lru[victim] = pin_mark;
        layer_map[e] = victim;
        g->ssd_misses++;
        slots[i] = victim;
        misses[n_miss].victim = victim;
        misses[n_miss].expert = e;
        n_miss++;
    }

    if (ok && n_miss > 0) {
        const uint64_t up_base = l->ffn_up_exps->abs_offset;
        const uint64_t dn_base = l->ffn_down_exps->abs_offset;
        const uint64_t up_bytes = g->ssd_up_exp_bytes;
        const uint64_t dn_bytes = g->ssd_dn_exp_bytes;

        if (g->ssd_direct_ptr) {
            uint8_t *up_ptr = (uint8_t *)ds4_gpu_tensor_contents(g->ssd_up_pool);
            uint8_t *dn_ptr = (uint8_t *)ds4_gpu_tensor_contents(g->ssd_dn_pool);
            if (!up_ptr || !dn_ptr) {
                ok = false;
            } else if (n_miss == 1u) {
                const uint32_t e = misses[0].expert;
                const int32_t v = misses[0].victim;
                ok = m5_ssd_pread_exact(g->ssd_fd, up_ptr + (uint64_t)v * up_bytes,
                                        up_bytes, up_base + (uint64_t)e * up_bytes) &&
                     m5_ssd_pread_exact(g->ssd_fd, dn_ptr + (uint64_t)v * dn_bytes,
                                        dn_bytes, dn_base + (uint64_t)e * dn_bytes);
            } else {
#ifdef __APPLE__
                __block volatile int any_err = 0;
                const int fd = g->ssd_fd;
                dispatch_apply((size_t)n_miss,
                               dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                               ^(size_t idx) {
                    if (any_err) return;
                    const uint32_t e = misses[idx].expert;
                    const int32_t v = misses[idx].victim;
                    if (!m5_ssd_pread_exact(fd, up_ptr + (uint64_t)v * up_bytes,
                                            up_bytes, up_base + (uint64_t)e * up_bytes) ||
                        !m5_ssd_pread_exact(fd, dn_ptr + (uint64_t)v * dn_bytes,
                                            dn_bytes, dn_base + (uint64_t)e * dn_bytes)) {
                        any_err = 1;
                    }
                });
                ok = (any_err == 0);
#else
                const uint32_t nw = n_miss < 8u ? n_miss : 8u;
                pthread_t th[8];
                m5_ssd_pread_ctx ctx[8];
                for (uint32_t w = 0; w < nw; w++) {
                    ctx[w].fd = g->ssd_fd;
                    ctx[w].up_base = up_base; ctx[w].dn_base = dn_base;
                    ctx[w].up_bytes = up_bytes; ctx[w].dn_bytes = dn_bytes;
                    ctx[w].up_pool_ptr = up_ptr; ctx[w].dn_pool_ptr = dn_ptr;
                    ctx[w].jobs = misses; ctx[w].n_jobs = n_miss;
                    ctx[w].worker_id = w; ctx[w].n_workers = nw; ctx[w].use_job_idx = 0; ctx[w].failed = 0;
                    if (w > 0) pthread_create(&th[w], NULL, m5_ssd_pread_worker, &ctx[w]);
                }
                m5_ssd_pread_worker(&ctx[0]);
                for (uint32_t w = 1; w < nw; w++) pthread_join(th[w], NULL);
                for (uint32_t w = 0; w < nw; w++) if (ctx[w].failed) ok = false;
#endif
            }
        } else {
            /* Parallel NVMe pread into host staging buffer (overlapped with GPU
             * Mixer + Shared Expert already queued on the CUDA stream), then H2D upload. */
            const uint64_t need_bytes = (uint64_t)n_miss * (up_bytes + dn_bytes);
            if (need_bytes > g->ssd_stage_cap) {
                free(g->ssd_stage_buf);
                g->ssd_stage_buf = xmalloc((size_t)need_bytes);
                g->ssd_stage_cap = need_bytes;
            }
            uint8_t *stage_up = g->ssd_stage_buf;
            uint8_t *stage_dn = g->ssd_stage_buf + (uint64_t)n_miss * up_bytes;
#ifndef __APPLE__
            if (n_miss > 1u) {
                const uint32_t nw = n_miss < 8u ? n_miss : 8u;
                pthread_t th[8];
                m5_ssd_pread_ctx ctx[8];
                for (uint32_t w = 0; w < nw; w++) {
                    ctx[w].fd = g->ssd_fd;
                    ctx[w].up_base = up_base; ctx[w].dn_base = dn_base;
                    ctx[w].up_bytes = up_bytes; ctx[w].dn_bytes = dn_bytes;
                    ctx[w].up_pool_ptr = stage_up; ctx[w].dn_pool_ptr = stage_dn;
                    ctx[w].jobs = misses; ctx[w].n_jobs = n_miss;
                    ctx[w].worker_id = w; ctx[w].n_workers = nw; ctx[w].use_job_idx = 1; ctx[w].failed = 0;
                    if (w > 0) pthread_create(&th[w], NULL, m5_ssd_pread_worker, &ctx[w]);
                }
                m5_ssd_pread_worker(&ctx[0]);
                for (uint32_t w = 1; w < nw; w++) pthread_join(th[w], NULL);
                for (uint32_t w = 0; w < nw; w++) if (ctx[w].failed) ok = false;
            } else
#endif
            {
                for (uint32_t m_i = 0; m_i < n_miss && ok; m_i++) {
                    const uint32_t e = misses[m_i].expert;
                    ok = m5_ssd_pread_exact(g->ssd_fd, stage_up + (uint64_t)m_i * up_bytes,
                                            up_bytes, up_base + (uint64_t)e * up_bytes) &&
                         m5_ssd_pread_exact(g->ssd_fd, stage_dn + (uint64_t)m_i * dn_bytes,
                                            dn_bytes, dn_base + (uint64_t)e * dn_bytes);
                }
            }
            for (uint32_t m_i = 0; m_i < n_miss && ok; m_i++) {
                const int32_t v = misses[m_i].victim;
                ok = ds4_gpu_tensor_write(g->ssd_up_pool, (uint64_t)v * up_bytes,
                                          stage_up + (uint64_t)m_i * up_bytes, up_bytes) &&
                     ds4_gpu_tensor_write(g->ssd_dn_pool, (uint64_t)v * dn_bytes,
                                          stage_dn + (uint64_t)m_i * dn_bytes, dn_bytes);
            }
        }
    }

    if (misses != miss_stack) free(misses);

    if (ok) {
        if (g->ssd_direct_ptr) {
            void *dst = ds4_gpu_tensor_contents(g->ssd_slots_gpu);
            if (!dst) ok = false;
            else memcpy(dst, slots, (size_t)total * sizeof(int32_t));
        } else {
            ok = ds4_gpu_tensor_write(g->ssd_slots_gpu, 0, slots, (uint64_t)total * sizeof(int32_t)) != 0;
        }
    }
    g->ssd_io_ms += (m5_now_ms() - t0);
    return ok;
}

static void m5_graph_reset(ds4_m5_gpu_graph *g) {
    if (!g) return;
    const uint64_t qk_dim = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t v_dim = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t nh = g_ds4_m5.gdp_num_householder;
    const uint64_t ht = g_ds4_m5.gdp_conv_kernel > 1u ? (uint64_t)(g_ds4_m5.gdp_conv_kernel - 1u) : 0u;
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
        if (g->gdp_state[il]) {
            ds4_gpu_tensor_fill_f32(g->gdp_state[il], 0.0f,
                (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_qk_head_dim * g_ds4_m5.gdp_v_head_dim);
        }
        if (ht > 0) {
            if (g->gdp_q_hist[il]) ds4_gpu_tensor_fill_f32(g->gdp_q_hist[il], 0.0f, ht * qk_dim);
            if (g->gdp_k_hist[il]) ds4_gpu_tensor_fill_f32(g->gdp_k_hist[il], 0.0f, ht * nh * qk_dim);
            if (g->gdp_v_hist[il]) ds4_gpu_tensor_fill_f32(g->gdp_v_hist[il], 0.0f, ht * nh * v_dim);
        }
    }
    g->pos = 0;
    g->mtp_pos = 0;
}

static bool m5_graph_alloc(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                           uint32_t ctx_cap, uint32_t cap_tokens, uint32_t logit_rows,
                           bool ssd_streaming, uint32_t ssd_cache_experts, uint64_t ssd_cache_bytes,
                           bool kv_nvfp4) {
    memset(g, 0, sizeof(*g));
    if (ctx_cap == 0) ctx_cap = 1u;
    if (cap_tokens == 0) cap_tokens = 1u;
    if (cap_tokens > ctx_cap) cap_tokens = ctx_cap;
    if (logit_rows == 0) logit_rows = 1u;
    if (DS4_N_NEXTN_PREDICT > 0 && logit_rows < 2u) logit_rows = 2u;

    const uint64_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    const uint64_t WR = g_ds4_m5.wide_residual_count;
    const uint64_t Q_DIM = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t KV_DIM = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t ID = g_ds4_m5.dsa_head_dim;
    const uint64_t ID_PAD = ID ? ((ID + 63u) / 64u) * 64u : 0u;
    if (kv_nvfp4 && (DS4_N_HEAD_KV != 1u || (DS4_N_HEAD_DIM % 64u) != 0u ||
                     (KV_DIM % 64u) != 0u)) {
        return false;
    }
    g->kv_nvfp4 = kv_nvfp4;
    g->kv_row_bytes = kv_nvfp4 ? (KV_DIM / 64u) * 36u : KV_DIM * sizeof(float);
    g->idx_row_bytes = g_ds4_m5.dsa_n_head > 0
        ? (kv_nvfp4 ? (ID_PAD / 64u) * 36u : ID * sizeof(float)) : 0u;
    const uint64_t QK_DIM = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t V_DIM = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t NH = g_ds4_m5.gdp_num_householder;
    const uint64_t HT = g_ds4_m5.gdp_conv_kernel > 1u ? (uint64_t)(g_ds4_m5.gdp_conv_kernel - 1u) : 1u;
    const uint64_t LD = g_ds4_m5.expert_latent_dim;
    const uint64_t FE = DS4_N_FF_EXP, FD = DS4_N_FF_DENSE;
    const uint64_t NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;

    /* Determine SSD LRU expert cache size & cap_tokens bound before allocating */
    if (ssd_streaming) {
        if (!m || m->fd < 0 || !w) return false;
        uint32_t n_moe = 0;
        uint64_t up_exp_bytes = 0, dn_exp_bytes = 0;
        for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
            if (!ds4_m5_is_moe(il)) continue;
            n_moe++;
            const uint64_t ueb = w->layer[il].ffn_up_exps->bytes / NE;
            const uint64_t deb = w->layer[il].ffn_down_exps->bytes / NE;
            if (up_exp_bytes == 0) { up_exp_bytes = ueb; dn_exp_bytes = deb; }
            else if (ueb != up_exp_bytes || deb != dn_exp_bytes) return false;
        }
        if (n_moe > 0) {
            const uint64_t pair_bytes = up_exp_bytes + dn_exp_bytes;
            const uint64_t total_exps = (uint64_t)n_moe * NE;
            uint32_t n_slots = ssd_cache_experts;
            if (n_slots == 0 && ssd_cache_bytes > 0 && pair_bytes > 0) {
                n_slots = (uint32_t)(ssd_cache_bytes / pair_bytes);
            }
            if (n_slots == 0) {
                /* Deviation: pr-1421 asks the backend for its recommended
                 * working set; local ds4_gpu.h reports free device memory
                 * through ds4_gpu_mem_info instead. Keep its 40% policy and
                 * fall back to 8 GiB when the query answers nothing. */
                uint64_t free_bytes = 0, total_bytes = 0;
                (void)ds4_gpu_mem_info(&free_bytes, &total_bytes);
                const uint64_t ws = free_bytes ? free_bytes : (UINT64_C(8) << 30);
                const uint64_t budget = (ws * 2u) / 5u;
                n_slots = pair_bytes ? (uint32_t)(budget / pair_bytes) : (uint32_t)total_exps;
            }
            if (n_slots < (uint32_t)K) n_slots = (uint32_t)K;
            if ((uint64_t)n_slots > total_exps) n_slots = (uint32_t)total_exps;
            /* Ensure one chunk's active routed experts always fit in the LRU cache */
            const uint32_t max_t_for_slots = n_slots / (uint32_t)K;
            if (cap_tokens > max_t_for_slots) cap_tokens = max_t_for_slots ? max_t_for_slots : 1u;

            g->ssd_streaming = true;
            g->ssd_fd = m->fd;
            g->ssd_n_slots = n_slots;
            g->ssd_up_exp_bytes = up_exp_bytes;
            g->ssd_dn_exp_bytes = dn_exp_bytes;
        }
    }

    g->ctx_cap = ctx_cap;
    g->cap_tokens = cap_tokens;
    g->logit_rows_cap = logit_rows;
    const uint64_t T = cap_tokens;
    const uint64_t MAX_Q = Q_DIM > QK_DIM ? Q_DIM : QK_DIM;
    const uint64_t MAX_K = KV_DIM > NH * QK_DIM ? KV_DIM : NH * QK_DIM;
    const uint64_t MAX_V = KV_DIM > NH * V_DIM ? KV_DIM : NH * V_DIM;
    const uint64_t MAX_O = Q_DIM > V_DIM ? Q_DIM : V_DIM;
    const uint64_t MAX_FF = FD > FE ? FD : FE;

    bool ok = true;
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks && ok; il++) {
        if (ds4_m5_is_attn(il)) {
            g->kv_k[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * g->kv_row_bytes);
            g->kv_v[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * g->kv_row_bytes);
            ok = ok && g->kv_k[il] && g->kv_v[il];
            if (g_ds4_m5.dsa_n_head > 0) {
                g->idx_k[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * g->idx_row_bytes);
                ok = ok && g->idx_k[il];
            }
        } else if (ds4_m5_is_gdp(il)) {
            g->gdp_state[il] = m5_alloc_f32((uint64_t)g_ds4_m5.gdp_v_head *
                                            g_ds4_m5.gdp_qk_head_dim * g_ds4_m5.gdp_v_head_dim);
            g->gdp_q_hist[il] = m5_alloc_f32(HT * QK_DIM);
            g->gdp_k_hist[il] = m5_alloc_f32(HT * NH * QK_DIM);
            g->gdp_v_hist[il] = m5_alloc_f32(HT * NH * V_DIM);
            ok = ok && g->gdp_state[il] && g->gdp_q_hist[il] && g->gdp_k_hist[il] && g->gdp_v_hist[il];
        }
    }

    g->token_ids     = m5_alloc_i32(T);
    g->R             = m5_alloc_f32(T * WR * E);
    g->R_in          = m5_alloc_f32(T * WR * E);
    g->normed        = m5_alloc_f32(T * E);
    g->rx            = m5_alloc_f32(T * E);
    g->u             = m5_alloc_f32(T * E);
    g->u_sh          = m5_alloc_f32(T * E);
    g->q_buf         = m5_alloc_f32(T * MAX_Q);
    g->k_buf         = m5_alloc_f32(T * MAX_K);
    g->v_buf         = m5_alloc_f32(T * MAX_V);
    g->q_conv        = m5_alloc_f32(T * QK_DIM);
    g->k_conv        = m5_alloc_f32(T * NH * QK_DIM);
    g->v_conv        = m5_alloc_f32(T * NH * V_DIM);
    g->dec_buf       = m5_alloc_f32(T * g_ds4_m5.gdp_v_head);
    g->beta_buf      = m5_alloc_f32(T * NH * g_ds4_m5.gdp_v_head);
    g->gate_buf      = m5_alloc_f32(T * V_DIM);
    g->o_buf         = m5_alloc_f32(T * MAX_O);
    g->normed_o      = m5_alloc_f32(T * V_DIM);
    g->ffn_h         = m5_alloc_f32(T * MAX_FF);
    g->router_logits = m5_alloc_f32(T * NE);
    g->top_idx       = m5_alloc_i32(T * K);
    g->top_w         = m5_alloc_f32(T * K);
    g->tp_idx        = m5_alloc_i32(T * K);
    g->tp_w          = m5_alloc_f32(T * K);
    g->latent        = m5_alloc_f32(T * LD);
    g->routed_acc    = m5_alloc_f32(T * LD);
    g->routed_norm   = m5_alloc_f32(T * LD);
    g->moe_h         = m5_alloc_f32(T * K * FE);
    g->logits        = m5_alloc_f32((uint64_t)logit_rows * V);
    g->argmax_id     = m5_alloc_i32(logit_rows < 2u ? 2u : logit_rows);
    g->d_pos0        = m5_alloc_i32(1);

    ok = ok && g->token_ids && g->R && g->R_in && g->normed && g->rx && g->u && g->u_sh &&
         g->q_buf && g->k_buf && g->v_buf && g->q_conv && g->k_conv && g->v_conv &&
         g->dec_buf && g->beta_buf && g->gate_buf && g->o_buf && g->normed_o &&
         g->ffn_h && g->router_logits && g->top_idx && g->top_w && g->tp_idx && g->tp_w &&
         g->latent && g->routed_acc && g->routed_norm && g->moe_h && g->logits && g->argmax_id && g->d_pos0;

    if (ok && g->ssd_streaming) {
        const uint64_t stage_bytes = (uint64_t)K * (g->ssd_up_exp_bytes + g->ssd_dn_exp_bytes);
        g->ssd_up_pool      = ds4_gpu_tensor_alloc((uint64_t)g->ssd_n_slots * g->ssd_up_exp_bytes);
        g->ssd_dn_pool      = ds4_gpu_tensor_alloc((uint64_t)g->ssd_n_slots * g->ssd_dn_exp_bytes);
        g->ssd_slots_gpu    = m5_alloc_i32(T * K);
        g->ssd_slot_key     = xmalloc((size_t)g->ssd_n_slots * sizeof(int32_t));
        g->ssd_slot_lru     = xcalloc((size_t)g->ssd_n_slots, sizeof(uint64_t));
        g->ssd_lru_prev     = xmalloc((size_t)g->ssd_n_slots * sizeof(int32_t));
        g->ssd_lru_next     = xmalloc((size_t)g->ssd_n_slots * sizeof(int32_t));
        g->ssd_lru_head     = -1;
        g->ssd_lru_tail     = -1;
        g->ssd_free_next    = 0;
        const size_t n_ssd_layers = (size_t)g_ds4_m5.n_blocks + (DS4_N_NEXTN_PREDICT > 0 ? 1u : 0u);
        g->ssd_layer_slot   = xmalloc(n_ssd_layers * NE * sizeof(int32_t));
        g->ssd_top_idx_host = xmalloc((size_t)T * K * sizeof(int32_t));
        g->ssd_slots_host   = xmalloc((size_t)T * K * sizeof(int32_t));
#ifdef __APPLE__
        g->ssd_direct_ptr   = true;
        g->ssd_stage_buf    = NULL;
        g->ssd_stage_cap    = 0;
#else
        g->ssd_direct_ptr   = false;
        g->ssd_stage_buf    = xmalloc((size_t)stage_bytes);
        g->ssd_stage_cap    = stage_bytes;
#endif
        (void)stage_bytes;
        for (uint32_t s = 0; s < g->ssd_n_slots; s++) {
            g->ssd_slot_key[s] = -1;
            g->ssd_lru_prev[s] = -1;
            g->ssd_lru_next[s] = -1;
        }
        for (size_t i = 0; i < n_ssd_layers * NE; i++) g->ssd_layer_slot[i] = -1;
        ok = ok && g->ssd_up_pool && g->ssd_dn_pool && g->ssd_slots_gpu;
        if (ok) {
            fprintf(stderr, "ds4: Mistral 5 SSD expert cache: %u slots (%.2f GiB GPU pool, %s)\n",
                    g->ssd_n_slots,
                    (double)((uint64_t)g->ssd_n_slots * (g->ssd_up_exp_bytes + g->ssd_dn_exp_bytes)) /
                        (1024.0 * 1024.0 * 1024.0),
                    g->ssd_direct_ptr ? "zero-copy parallel NVMe" : "parallel staged NVMe");
        }
    }

    if (ok && g_ds4_m5.dsa_n_head > 0) {
        const uint64_t IH = g_ds4_m5.dsa_n_head, ID = g_ds4_m5.dsa_head_dim;
        g->idx_qin    = m5_alloc_f32(T * E);
        g->idx_qi     = m5_alloc_f32(T * IH * ID);
        g->idx_ki_raw = m5_alloc_f32(T * ID);
        g->idx_wi     = m5_alloc_f32(T * IH);
        g->idx_scores = m5_alloc_f32(T * ctx_cap);
        g->idx_sel    = m5_alloc_i32(T * g_ds4_m5.dsa_top_k);
        if (kv_nvfp4) g->idx_k_norm = m5_alloc_f32(T * ID);
        ok = ok && g->idx_qin && g->idx_qi && g->idx_ki_raw && g->idx_wi && g->idx_scores && g->idx_sel &&
             (!kv_nvfp4 || g->idx_k_norm);
    }

    if (ok && DS4_N_NEXTN_PREDICT > 0) {
        g->mtp_h      = m5_alloc_f32(2u * E);
        g->mtp_e_raw  = m5_alloc_f32(E);
        g->mtp_cat    = m5_alloc_f32(2u * E);
        g->mtp_x      = m5_alloc_f32(E);
        g->mtp_xn     = m5_alloc_f32(E);
        g->mtp_ffh    = m5_alloc_f32(FD);
        g->mtp_y      = m5_alloc_f32(E);
        g->mtp_logits = m5_alloc_f32(V);
        if (w->m5_mtp_attn_q) {
            g->mtp_kv_k = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * g->kv_row_bytes);
            g->mtp_kv_v = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * g->kv_row_bytes);
            ok = ok && g->mtp_kv_k && g->mtp_kv_v;
            if (g_ds4_m5.dsa_n_head > 0 && w->m5_mtp_idx_wq_b) {
                g->mtp_idx_k = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * g->idx_row_bytes);
                ok = ok && g->mtp_idx_k;
            }
        }
        ok = ok && g->mtp_h && g->mtp_e_raw && g->mtp_cat && g->mtp_x &&
             g->mtp_xn && g->mtp_ffh && g->mtp_y && g->mtp_logits;
        for (uint32_t il = 0; il < g_ds4_m5.n_blocks && ok; il++) {
            if (!ds4_m5_is_gdp(il)) continue;
            g->mtp_snap_gdp_state[il] = m5_alloc_f32((uint64_t)g_ds4_m5.gdp_v_head *
                                                     g_ds4_m5.gdp_qk_head_dim * g_ds4_m5.gdp_v_head_dim);
            g->mtp_snap_gdp_q_hist[il] = m5_alloc_f32(HT * QK_DIM);
            g->mtp_snap_gdp_k_hist[il] = m5_alloc_f32(HT * NH * QK_DIM);
            g->mtp_snap_gdp_v_hist[il] = m5_alloc_f32(HT * NH * V_DIM);
            ok = ok && g->mtp_snap_gdp_state[il] && g->mtp_snap_gdp_q_hist[il] &&
                 g->mtp_snap_gdp_k_hist[il] && g->mtp_snap_gdp_v_hist[il];
        }
    }

    if (!ok) {
        m5_graph_free(g);
        return false;
    }
    if (getenv("DS4_M5_PROFILE")) {
        uint32_t attn_layers = 0;
        uint64_t kv_bytes = 0, idx_bytes = 0, mtp_kv_bytes = 0, mtp_idx_bytes = 0;
        for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
            if (g->kv_k[il]) {
                attn_layers++;
                kv_bytes += 2ull * (uint64_t)ctx_cap * g->kv_row_bytes;
            }
            if (g->idx_k[il]) {
                idx_bytes += (uint64_t)ctx_cap * g->idx_row_bytes;
            }
        }
        if (g->mtp_kv_k) mtp_kv_bytes = 2ull * (uint64_t)ctx_cap * g->kv_row_bytes;
        if (g->mtp_idx_k) mtp_idx_bytes = (uint64_t)ctx_cap * g->idx_row_bytes;
        fprintf(stderr,
                "ds4: m5 kv profile: dtype=%s kv_row_bytes=%llu idx_row_bytes=%llu "
                "attn_layers=%u kv_bytes=%llu idx_bytes=%llu mtp_kv_bytes=%llu mtp_idx_bytes=%llu\n",
                g->kv_nvfp4 ? "nvfp4" : "f32",
                (unsigned long long)g->kv_row_bytes,
                (unsigned long long)g->idx_row_bytes,
                attn_layers,
                (unsigned long long)kv_bytes,
                (unsigned long long)idx_bytes,
                (unsigned long long)mtp_kv_bytes,
                (unsigned long long)mtp_idx_bytes);
    }
    m5_graph_reset(g);
    return true;
}

static bool m5_tp_sum_partial(ds4_m5_gpu_graph *g, ds4_gpu_tensor *x,
                              uint32_t il, uint32_t T, uint32_t dim) {
    /* Deviation: local ds4_gpu.h has no ds4_gpu_tp_gate_encode or
     * ds4_gpu_tp_big_gate_encode, so 2-rank TP cannot run in this tree.
     * tp_world is never set to 2; non-TP calls succeed untouched. */
    if (g->tp_world != 2u) return true;
    (void)x; (void)il; (void)T; (void)dim;
    return false;
}

static bool m5_graph_forward_tokens_ex(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       const int *tokens, uint32_t n_tokens, bool all_logits,
                                       float *logits_out, int32_t *argmax_out) {
    if (!g || n_tokens == 0 || n_tokens > g->cap_tokens || g->pos + n_tokens > g->ctx_cap) return false;
    if (all_logits && n_tokens > g->logit_rows_cap) return false;

    const uint32_t T = n_tokens;
    const uint32_t pos0 = g->pos;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    const uint32_t WR = g_ds4_m5.wide_residual_count;
    const float max_forget = g_ds4_m5.wide_residual_max_forget;
    const uint32_t qk_h = g_ds4_m5.gdp_qk_head, v_h = g_ds4_m5.gdp_v_head;
    const uint32_t qk_d = g_ds4_m5.gdp_qk_head_dim, v_d = g_ds4_m5.gdp_v_head_dim;
    const uint32_t qk_dim = qk_h * qk_d, v_dim = v_h * v_d;
    const uint32_t nh = g_ds4_m5.gdp_num_householder, ck = g_ds4_m5.gdp_conv_kernel;
    const uint32_t LD = g_ds4_m5.expert_latent_dim;
    const uint32_t FE = DS4_N_FF_EXP, FD = DS4_N_FF_DENSE;
    const uint32_t NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    const bool want_head = (logits_out != NULL || argmax_out != NULL);

    bool has_vision_in_chunk = false;
    if (g->vis_spans && g->vis_span_count > 0) {
        for (uint32_t i = 0; i < T; i++) {
            if (m5_vision_row_at(g->vis_spans, g->vis_span_count, pos0 + i) != NULL) {
                has_vision_in_chunk = true;
                break;
            }
        }
    }

    bool ok = true;
    if (has_vision_in_chunk) {
        float *R_host = xmalloc((size_t)T * WR * E * sizeof(float));
        for (uint32_t i = 0; i < T; i++) {
            float *dst0 = R_host + (size_t)i * WR * E;
            const float *vrow = m5_vision_row_at(g->vis_spans, g->vis_span_count, pos0 + i);
            if (vrow) memcpy(dst0, vrow, E * sizeof(float));
            else m5_ref_row(m, w->token_embd, (uint64_t)tokens[i], dst0);
            for (uint32_t s = 1; s < WR; s++) memcpy(dst0 + (size_t)s * E, dst0, E * sizeof(float));
        }
        ok = ds4_gpu_tensor_write(g->R, 0, R_host, (uint64_t)T * WR * E * sizeof(float)) != 0;
        free(R_host);
        if (!ok) return false;
    } else if (T <= 16u) {
        int32_t ids_stack[16];
        for (uint32_t i = 0; i < T; i++) ids_stack[i] = (int32_t)tokens[i];
        ok = ds4_gpu_tensor_write(g->token_ids, 0, ids_stack, (uint64_t)T * sizeof(int32_t)) != 0;
        if (!ok) return false;
    } else {
        int32_t *ids_i32 = xmalloc((size_t)T * sizeof(int32_t));
        for (uint32_t i = 0; i < T; i++) ids_i32[i] = (int32_t)tokens[i];
        ok = ds4_gpu_tensor_write(g->token_ids, 0, ids_i32, (uint64_t)T * sizeof(int32_t)) != 0;
        free(ids_i32);
        if (!ok) return false;
    }

    /* Deviation: no decode-graph capture API locally; always run the eager
     * command-scope path with the literal pos0. */
    bool in_cmd = false;
    if (!ds4_gpu_begin_commands()) return false;
    in_cmd = true;

    if (!has_vision_in_chunk) {
        ok = ds4_gpu_m5_embed_replicate_tensor(g->R, g->token_ids, m->map, m->size,
                w->token_embd->abs_offset, w->token_embd->type, T, E, V, WR) != 0;
    }

    for (uint32_t il = 0; il < g_ds4_m5.n_blocks && ok; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const bool is_moe = ds4_m5_is_moe(il);

        /* Shortcut-MoE reads R_in (the wide residual BEFORE the mixer).
         * Computing rx, router top_idx/top_w, and latent BEFORE the mixer
         * eliminates the full R_in tensor copy AND allows --ssd-streaming to
         * overlap parallel NVMe expert loads with the entire Mixer + Shared Expert! */
        if (is_moe) {
            ok = ok && ds4_gpu_m5_wr_read_rms_tensor(g->rx, g->R, m->map, m->size,
                    l->m5_moe_sc_read->abs_offset, l->m5_moe_sc_norm->abs_offset, T, E, WR, DS4_RMS_EPS);
            ok = ok && m5_graph_dense_mm(g->router_logits, m, l->ffn_gate_inp, g->rx, T);
            ok = ok && ds4_gpu_m5_moe_router_tensor(g->top_idx, g->top_w, g->router_logits,
                    m->map, m->size, l->ffn_exp_probs_b->abs_offset, T, NE, K,
                    g_ds4_m5.router_bias_logit, g_ds4_m5.routed_scale);
            ok = ok && m5_graph_dense_mm(g->latent, m, l->m5_moe_down_proj, g->rx, T);
            if (g->ssd_streaming && ok) {
                const double tw0 = m5_now_ms();
                ok = ds4_gpu_end_commands() != 0;
                in_cmd = false;
                g->ssd_wait_ms += (m5_now_ms() - tw0);
                if (ok) {
                    const size_t idx_bytes = (size_t)T * K * sizeof(int32_t);
                    if (g->ssd_direct_ptr) {
                        const void *src = ds4_gpu_tensor_contents(g->top_idx);
                        if (!src) ok = false;
                        else memcpy(g->ssd_top_idx_host, src, idx_bytes);
                    } else {
                        ok = ds4_gpu_tensor_read(g->top_idx, 0, g->ssd_top_idx_host, (uint64_t)idx_bytes) != 0;
                    }
                }
                if (ok) {
                    ok = ds4_gpu_begin_commands() != 0;
                    in_cmd = ok;
                }
            }
        }

        /* 1. Mixer */
        if (ds4_m5_has_mixer(il)) {
            ok = ok && ds4_gpu_m5_wr_read_rms_tensor(g->normed, g->R, m->map, m->size,
                    l->m5_attn_read->abs_offset, l->attn_norm->abs_offset, T, E, WR, DS4_RMS_EPS);
            if (ds4_m5_is_gdp(il)) {
                ok = ok && m5_graph_dense_mm(g->q_buf, m, l->m5_gdp_q, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->k_buf, m, l->m5_gdp_k, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->v_buf, m, l->m5_gdp_v, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->dec_buf, m, l->m5_gdp_decay, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->beta_buf, m, l->m5_gdp_beta, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->gate_buf, m, l->m5_gdp_gate, g->normed, T);
                const bool snap_t0 = (T == 2u && all_logits && g->mtp_h != NULL);
                ok = ok && ds4_gpu_m5_conv1d_silu_tensor(g->q_conv, g->gdp_q_hist[il],
                        snap_t0 ? g->mtp_snap_gdp_q_hist[il] : NULL, g->q_buf,
                        m->map, m->size, l->m5_gdp_q_conv->abs_offset, T, qk_dim, ck);
                ok = ok && ds4_gpu_m5_conv1d_silu_tensor(g->k_conv, g->gdp_k_hist[il],
                        snap_t0 ? g->mtp_snap_gdp_k_hist[il] : NULL, g->k_buf,
                        m->map, m->size, l->m5_gdp_k_conv->abs_offset, T, nh * qk_dim, ck);
                ok = ok && ds4_gpu_m5_conv1d_silu_tensor(g->v_conv, g->gdp_v_hist[il],
                        snap_t0 ? g->mtp_snap_gdp_v_hist[il] : NULL, g->v_buf,
                        m->map, m->size, l->m5_gdp_v_conv->abs_offset, T, nh * v_dim, ck);
                ok = ok && ds4_gpu_m5_gdp_scan_tensor(g->o_buf, g->gdp_state[il],
                        snap_t0 ? g->mtp_snap_gdp_state[il] : NULL,
                        g->q_conv, g->k_conv, g->v_conv, g->dec_buf, g->beta_buf,
                        m->map, m->size, l->m5_gdp_a_log->abs_offset, l->m5_gdp_dt_bias->abs_offset,
                        T, qk_h, v_h, qk_d, v_d, nh, g_ds4_m5.gdp_decay_lower_bound);
                ok = ok && ds4_gpu_m5_gdp_gated_rms_tensor(g->normed_o, g->o_buf, g->gate_buf,
                        m->map, m->size, l->m5_gdp_o_norm->abs_offset, T, qk_h, v_dim / qk_h, DS4_RMS_EPS);
                ok = ok && m5_graph_dense_mm(g->u, m, l->m5_gdp_out, g->normed_o, T);
            } else {
                ok = ok && m5_graph_dense_mm(g->q_buf, m, l->attn_q, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->k_buf, m, l->attn_k, g->normed, T);
                ok = ok && m5_graph_dense_mm(g->v_buf, m, l->attn_v, g->normed, T);
                ok = ok && (g->kv_nvfp4
                        ? ds4_gpu_m5_kv_store_nvfp4_tensor(g->kv_k[il], g->kv_v[il], g->k_buf, g->v_buf,
                                T, DS4_N_HEAD_KV * DS4_N_HEAD_DIM, pos0)
                        : ds4_gpu_m5_kv_store_tensor(g->kv_k[il], g->kv_v[il], g->k_buf, g->v_buf,
                                T, DS4_N_HEAD_KV * DS4_N_HEAD_DIM, pos0));
                if (g_ds4_m5.dsa_n_head > 0) {
                    const uint32_t ih = g_ds4_m5.dsa_n_head, id = g_ds4_m5.dsa_head_dim;
                    ok = ok && ds4_gpu_m5_layernorm_tensor(g->idx_qin, g->normed, m->map, m->size,
                            l->m5_idx_q_norm->abs_offset, l->m5_idx_q_norm_bias->abs_offset, T, E, 0, 1e-6f);
                    ok = ok && m5_graph_dense_mm(g->idx_qi, m, l->m5_idx_wq_b, g->idx_qin, T);
                    ok = ok && m5_graph_dense_mm(g->idx_ki_raw, m, l->m5_idx_wk, g->normed, T);
                    ok = ok && ds4_gpu_m5_layernorm_tensor(
                            g->kv_nvfp4 ? g->idx_k_norm : g->idx_k[il], g->idx_ki_raw,
                            m->map, m->size,
                            l->m5_idx_k_norm->abs_offset, l->m5_idx_k_norm_bias->abs_offset, T, id,
                            g->kv_nvfp4 ? 0u : pos0, 1e-6f);
                    if (ok && g->kv_nvfp4) {
                        ok = ds4_gpu_m5_idx_store_nvfp4_tensor(g->idx_k[il], g->idx_k_norm,
                                T, id, pos0) != 0;
                    }
                    ok = ok && m5_graph_dense_mm(g->idx_wi, m, l->m5_idx_weights, g->normed, T);
                    ok = ok && (g->kv_nvfp4
                            ? ds4_gpu_m5_dsa_select_nvfp4_tensor(g->idx_sel, g->idx_scores,
                                    g->idx_qi, g->idx_wi, g->idx_k[il], T, pos0, ih, id, g_ds4_m5.dsa_top_k)
                            : ds4_gpu_m5_dsa_select_tensor(g->idx_sel, g->idx_scores,
                                    g->idx_qi, g->idx_wi, g->idx_k[il], T, pos0, ih, id, g_ds4_m5.dsa_top_k));
                }
                ok = ok && (g->kv_nvfp4
                        ? ds4_gpu_m5_attn_nope_mqa_nvfp4_tensor(g->o_buf, g->q_buf, g->kv_k[il], g->kv_v[il],
                                g_ds4_m5.dsa_n_head > 0 ? g->idx_sel : NULL,
                                T, pos0, DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, g_ds4_m5.dsa_top_k)
                        : ds4_gpu_m5_attn_nope_mqa_tensor(g->o_buf, g->q_buf, g->kv_k[il], g->kv_v[il],
                                g_ds4_m5.dsa_n_head > 0 ? g->idx_sel : NULL,
                                T, pos0, DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, g_ds4_m5.dsa_top_k));
                ok = ok && m5_graph_dense_mm(g->u, m, l->attn_output, g->o_buf, T);
            }
            ok = ok && ds4_gpu_m5_wr_write_tensor(g->R, g->u, NULL, m->map, m->size,
                    l->m5_attn_write->abs_offset, l->m5_attn_retain->abs_offset, T, E, WR, max_forget);
        }

        /* 2. FFN */
        if (ds4_m5_is_dense_ffn(il)) {
            ok = ok && ds4_gpu_m5_wr_read_rms_tensor(g->normed, g->R, m->map, m->size,
                    l->m5_ffn_read->abs_offset, l->ffn_norm->abs_offset, T, E, WR, DS4_RMS_EPS);
            ok = ok && m5_graph_dense_mm(g->ffn_h, m, l->ffn_up, g->normed, T);
            ok = ok && ds4_gpu_m5_sqrelu_tensor(g->ffn_h, T * FD, g_ds4_m5.sqrelu_clamp);
            ok = ok && m5_graph_dense_mm(g->u, m, l->ffn_down, g->ffn_h, T);
            ok = ok && ds4_gpu_m5_wr_write_tensor(g->R, g->u, NULL, m->map, m->size,
                    l->m5_ffn_write->abs_offset, l->m5_ffn_retain->abs_offset, T, E, WR, max_forget);
        } else if (is_moe) {
            /* Shared expert runs before routed experts so that in --ssd-streaming
             * mode the GPU executes Mixer + Shared Expert asynchronously while
             * the CPU runs parallel NVMe pread for any missed routed experts. */
            ok = ok && ds4_gpu_m5_wr_read_rms_tensor(g->normed, g->R, m->map, m->size,
                    l->m5_ffn_read->abs_offset, l->ffn_norm->abs_offset, T, E, WR, DS4_RMS_EPS);
            ok = ok && m5_graph_dense_mm(g->ffn_h, m, l->ffn_up_shexp, g->normed, T);
            ok = ok && ds4_gpu_m5_sqrelu_tensor(g->ffn_h, T * FE, g_ds4_m5.sqrelu_clamp);
            ok = ok && m5_graph_dense_mm(g->u_sh, m, l->ffn_down_shexp, g->ffn_h, T);
            if (g->ssd_streaming) {
#ifdef __APPLE__
                /* Commit Mixer + Shared Expert command buffer asynchronously so the GPU
                 * executes them concurrently with CPU parallel NVMe expert pread! */
                ok = ok && ds4_gpu_flush_commands() != 0;
#endif
                ok = ok && m5_ssd_prepare_layer_from_host(g, l, il, T);
                ok = ok && ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(g->moe_h, g->latent,
                        g->ssd_slots_gpu, g->ssd_up_pool, l->ffn_up_exps->type,
                        T, g->ssd_n_slots, K, LD, FE, g_ds4_m5.sqrelu_clamp);
                ok = ok && ds4_gpu_m5_moe_experts_down_accum_buf_tensor(g->routed_acc, g->moe_h,
                        g->ssd_slots_gpu, g->top_w, g->ssd_dn_pool, l->ffn_down_exps->type,
                        T, g->ssd_n_slots, K, FE, LD);
            } else if (g->tp_world == 2u) {
                const uint32_t low = NE / 2u;
                const uint32_t exp_first = g->tp_rank == 1u ? low : 0u;
                const uint32_t exp_count = g->tp_rank == 1u ? (NE - low) : low;
                const uint64_t up_exp_bytes = l->ffn_up_exps->bytes / NE;
                const uint64_t dn_exp_bytes = l->ffn_down_exps->bytes / NE;
                ok = ok && ds4_gpu_m5_tp_filter_experts_tensor(g->tp_idx, g->tp_w,
                        g->top_idx, g->top_w, T * K, exp_first, exp_count);
                ok = ok && ds4_gpu_m5_moe_experts_up_sqrelu_tensor(g->moe_h, g->latent, g->tp_idx,
                        m->map, m->size, l->ffn_up_exps->abs_offset + (uint64_t)exp_first * up_exp_bytes,
                        l->ffn_up_exps->type, T, exp_count, K, LD, FE, g_ds4_m5.sqrelu_clamp);
                ok = ok && ds4_gpu_m5_moe_experts_down_accum_tensor(g->routed_acc, g->moe_h, g->tp_idx, g->tp_w,
                        m->map, m->size, l->ffn_down_exps->abs_offset + (uint64_t)exp_first * dn_exp_bytes,
                        l->ffn_down_exps->type, T, exp_count, K, FE, LD);
            } else {
                ok = ok && ds4_gpu_m5_moe_experts_up_sqrelu_tensor(g->moe_h, g->latent, g->top_idx,
                        m->map, m->size, l->ffn_up_exps->abs_offset, l->ffn_up_exps->type,
                        T, NE, K, LD, FE, g_ds4_m5.sqrelu_clamp);
                ok = ok && ds4_gpu_m5_moe_experts_down_accum_tensor(g->routed_acc, g->moe_h, g->top_idx, g->top_w,
                        m->map, m->size, l->ffn_down_exps->abs_offset, l->ffn_down_exps->type,
                        T, NE, K, FE, LD);
            }
            if (g->tp_world == 2u) {
                ok = ok && m5_tp_sum_partial(g, g->routed_acc, il, T, LD);
            }
            ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->routed_norm, g->routed_acc, m->map, m->size,
                    l->m5_moe_up_norm->abs_offset, T, LD, 0, DS4_RMS_EPS);
            ok = ok && m5_graph_dense_mm(g->u, m, l->m5_moe_up_proj, g->routed_norm, T);
            ok = ok && ds4_gpu_m5_wr_write_tensor(g->R, g->u, g->u_sh, m->map, m->size,
                    l->m5_ffn_write->abs_offset, l->m5_ffn_retain->abs_offset, T, E, WR, max_forget);
        }
    }

    if (ok && want_head) {
        const uint32_t head_rows = all_logits ? T : 1u;
        if (all_logits) {
            ok = ok && ds4_gpu_m5_wr_read_rms_tensor(g->normed, g->R, m->map, m->size,
                    w->output_wide_read->abs_offset, w->output_norm->abs_offset, T, E, WR, DS4_RMS_EPS);
            if (ok && g->mtp_h) {
                const uint32_t save_rows = T >= 2u ? 2u : 1u;
                const uint64_t src_off = (uint64_t)(T - save_rows) * E * sizeof(float);
                ok = ds4_gpu_tensor_copy(g->mtp_h, 0, g->normed, src_off, (uint64_t)save_rows * E * sizeof(float)) != 0;
                g->mtp_h_rows = save_rows;
            }
            ok = ok && m5_graph_dense_mm(g->logits, m, w->output, g->normed, T);
        } else {
            const uint64_t row_bytes = (uint64_t)WR * E * sizeof(float);
            ds4_gpu_tensor *R_last_view = (T == 1u) ? NULL : ds4_gpu_tensor_view(g->R, (uint64_t)(T - 1u) * row_bytes, row_bytes);
            ds4_gpu_tensor *R_last = (T == 1u) ? g->R : R_last_view;
            ok = ok && R_last != NULL;
            if (ok) {
                ok = ok && ds4_gpu_m5_wr_read_rms_tensor(g->normed, R_last, m->map, m->size,
                        w->output_wide_read->abs_offset, w->output_norm->abs_offset, 1, E, WR, DS4_RMS_EPS);
                if (ok && g->mtp_h) {
                    ok = ds4_gpu_tensor_copy(g->mtp_h, 0, g->normed, 0, (uint64_t)E * sizeof(float)) != 0;
                    g->mtp_h_rows = 1u;
                }
                ok = ok && m5_graph_dense_mm(g->logits, m, w->output, g->normed, 1);
            }
            if (R_last_view) ds4_gpu_tensor_free(R_last_view);
        }
        if (ok && argmax_out) {
            /* Deviation: local ds4_gpu_indexer_topk_tensor takes trailing
             * (n_comp_max, il_for_decode1); eager path passes (0, UINT32_MAX)
             * per ds4_gpu.h:830-844. */
            ok = ds4_gpu_indexer_topk_tensor(g->argmax_id, g->logits, V, head_rows, 1u,
                                             0u, UINT32_MAX) != 0;
        }
    }

    if (in_cmd && !ds4_gpu_end_commands()) ok = false;
    if (!ok) return false;
    g->pos += T;

    const uint64_t rows = all_logits ? T : 1u;
    if (logits_out && !ds4_gpu_tensor_read(g->logits, 0, logits_out, rows * V * sizeof(float))) return false;
    if (argmax_out && !ds4_gpu_tensor_read(g->argmax_id, 0, argmax_out, rows * sizeof(int32_t))) return false;
    return true;
}

static bool m5_graph_forward_tokens(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                    const int *tokens, uint32_t n_tokens, bool all_logits, float *logits_out) {
    return m5_graph_forward_tokens_ex(g, m, w, tokens, n_tokens, all_logits, logits_out, NULL);
}

static bool m5_graph_snap_copy(ds4_m5_gpu_graph *g, bool restore) {
    if (!g) return false;
    const uint64_t qk_dim = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t v_dim = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t nh = g_ds4_m5.gdp_num_householder;
    const uint64_t ht = g_ds4_m5.gdp_conv_kernel > 1u ? (uint64_t)(g_ds4_m5.gdp_conv_kernel - 1u) : 0u;
    const uint64_t s_bytes = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_qk_head_dim *
                             g_ds4_m5.gdp_v_head_dim * sizeof(float);

    /* Deviation: eager copy only (no decode-graph capture path locally). */
    if (!ds4_gpu_begin_commands()) return false;
    bool ok = true;
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks && ok; il++) {
        if (!ds4_m5_is_gdp(il)) continue;
        ds4_gpu_tensor *dst_s = restore ? g->gdp_state[il] : g->mtp_snap_gdp_state[il];
        const ds4_gpu_tensor *src_s = restore ? g->mtp_snap_gdp_state[il] : g->gdp_state[il];
        ok = ok && ds4_gpu_tensor_copy(dst_s, 0, src_s, 0, s_bytes);
        if (ht > 0) {
            ds4_gpu_tensor *dst_q = restore ? g->gdp_q_hist[il] : g->mtp_snap_gdp_q_hist[il];
            const ds4_gpu_tensor *src_q = restore ? g->mtp_snap_gdp_q_hist[il] : g->gdp_q_hist[il];
            ds4_gpu_tensor *dst_k = restore ? g->gdp_k_hist[il] : g->mtp_snap_gdp_k_hist[il];
            const ds4_gpu_tensor *src_k = restore ? g->mtp_snap_gdp_k_hist[il] : g->gdp_k_hist[il];
            ds4_gpu_tensor *dst_v = restore ? g->gdp_v_hist[il] : g->mtp_snap_gdp_v_hist[il];
            const ds4_gpu_tensor *src_v = restore ? g->mtp_snap_gdp_v_hist[il] : g->gdp_v_hist[il];
            ok = ok && ds4_gpu_tensor_copy(dst_q, 0, src_q, 0, ht * qk_dim * sizeof(float));
            ok = ok && ds4_gpu_tensor_copy(dst_k, 0, src_k, 0, ht * nh * qk_dim * sizeof(float));
            ok = ok && ds4_gpu_tensor_copy(dst_v, 0, src_v, 0, ht * nh * v_dim * sizeof(float));
        }
    }
    if (!ds4_gpu_end_commands()) ok = false;
    return ok;
}

static bool m5_graph_snap_restore(ds4_m5_gpu_graph *g) {
    return m5_graph_snap_copy(g, true);
}

static bool m5_graph_mtp_predict_ex(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                    uint32_t h_row, int tok, float *logits_out, int32_t *argmax_out) {
    if (!g || !g->mtp_h || h_row >= g->mtp_h_rows || !w->m5_mtp_eh_proj) return false;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, FD = DS4_N_FF_DENSE;
    const uint32_t NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    const uint32_t LD = g_ds4_m5.expert_latent_dim, FE = DS4_N_FF_EXP;
    const bool want_head = (logits_out != NULL || argmax_out != NULL);
    const int32_t tid = (int32_t)tok;
    if (!ds4_gpu_tensor_write(g->token_ids, 0, &tid, sizeof(int32_t))) return false;

    const bool has_mtp_attn = (w->m5_mtp_attn_q && g->mtp_kv_k && g->mtp_kv_v && g->mtp_pos < g->ctx_cap);

    ds4_gpu_tensor *h_view = ds4_gpu_tensor_view(g->mtp_h, (uint64_t)h_row * E * sizeof(float), (uint64_t)E * sizeof(float));
    if (!h_view) return false;

    /* Deviation: eager path only, no decode-graph capture locally. */
    if (!ds4_gpu_begin_commands()) { ds4_gpu_tensor_free(h_view); return false; }
    bool in_cmd = true;

    bool ok = ds4_gpu_m5_embed_replicate_tensor(g->mtp_e_raw, g->token_ids, m->map, m->size,
                  w->token_embd->abs_offset, w->token_embd->type, 1, E, V, 1) != 0;
    ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->mtp_cat, g->mtp_e_raw, m->map, m->size,
                  w->m5_mtp_enorm->abs_offset, 1, E, 0, DS4_RMS_EPS);
    ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->mtp_cat, h_view, m->map, m->size,
                  w->m5_mtp_hnorm->abs_offset, 1, E, 1, DS4_RMS_EPS);
    ok = ok && m5_graph_dense_mm(g->mtp_x, m, w->m5_mtp_eh_proj, g->mtp_cat, 1);
    if (ok && w->m5_mtp_moe_sc_norm) {
        ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->rx, g->mtp_x, m->map, m->size,
                      w->m5_mtp_moe_sc_norm->abs_offset, 1, E, 0, DS4_RMS_EPS);
    }

    /* Optional MTP Layer 0 NoPE MQA attention (+ optional DSA sparse indexer).
     * When logits_out == NULL we only need to populate mtp_kv_k/v (and mtp_idx_k)
     * for the intermediate accepted token, so skip Q, attention readout, and FFN/MoE! */
    if (ok && has_mtp_attn) {
        const uint32_t mpos = g->mtp_pos;
        const bool has_mtp_dsa = (g_ds4_m5.dsa_n_head > 0 && w->m5_mtp_idx_wq_b && g->mtp_idx_k);
        ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->normed, g->mtp_x, m->map, m->size,
                      w->m5_mtp_attn_norm->abs_offset, 1, E, 0, DS4_RMS_EPS);
        ok = ok && m5_graph_dense_mm(g->k_buf, m, w->m5_mtp_attn_k, g->normed, 1);
        ok = ok && m5_graph_dense_mm(g->v_buf, m, w->m5_mtp_attn_v, g->normed, 1);
        ok = ok && (g->kv_nvfp4
                ? ds4_gpu_m5_kv_store_nvfp4_tensor(g->mtp_kv_k, g->mtp_kv_v, g->k_buf, g->v_buf,
                        1, DS4_N_HEAD_KV * DS4_N_HEAD_DIM, mpos)
                : ds4_gpu_m5_kv_store_tensor(g->mtp_kv_k, g->mtp_kv_v, g->k_buf, g->v_buf,
                        1, DS4_N_HEAD_KV * DS4_N_HEAD_DIM, mpos));
        if (ok && has_mtp_dsa) {
            const uint32_t id = g_ds4_m5.dsa_head_dim;
            ok = ok && m5_graph_dense_mm(g->idx_ki_raw, m, w->m5_mtp_idx_wk, g->normed, 1);
            ok = ok && ds4_gpu_m5_layernorm_tensor(
                          g->kv_nvfp4 ? g->idx_k_norm : g->mtp_idx_k, g->idx_ki_raw,
                          m->map, m->size,
                          w->m5_mtp_idx_k_norm->abs_offset, w->m5_mtp_idx_k_norm_bias->abs_offset,
                          1, id, g->kv_nvfp4 ? 0u : mpos, 1e-6f);
            if (ok && g->kv_nvfp4) {
                ok = ds4_gpu_m5_idx_store_nvfp4_tensor(g->mtp_idx_k, g->idx_k_norm,
                        1, id, mpos) != 0;
            }
        }
        if (ok && want_head) {
            if (has_mtp_dsa) {
                const uint32_t ih = g_ds4_m5.dsa_n_head, id = g_ds4_m5.dsa_head_dim;
                ok = ok && ds4_gpu_m5_layernorm_tensor(g->idx_qin, g->normed, m->map, m->size,
                              w->m5_mtp_idx_q_norm->abs_offset, w->m5_mtp_idx_q_norm_bias->abs_offset,
                              1, E, 0, 1e-6f);
                ok = ok && m5_graph_dense_mm(g->idx_qi, m, w->m5_mtp_idx_wq_b, g->idx_qin, 1);
                ok = ok && m5_graph_dense_mm(g->idx_wi, m, w->m5_mtp_idx_weights, g->normed, 1);
                ok = ok && (g->kv_nvfp4
                        ? ds4_gpu_m5_dsa_select_nvfp4_tensor(g->idx_sel, g->idx_scores,
                                g->idx_qi, g->idx_wi, g->mtp_idx_k, 1, mpos, ih, id, g_ds4_m5.dsa_top_k)
                        : ds4_gpu_m5_dsa_select_tensor(g->idx_sel, g->idx_scores,
                                g->idx_qi, g->idx_wi, g->mtp_idx_k, 1, mpos, ih, id, g_ds4_m5.dsa_top_k));
            }
            ok = ok && m5_graph_dense_mm(g->q_buf, m, w->m5_mtp_attn_q, g->normed, 1);
            ok = ok && (g->kv_nvfp4
                    ? ds4_gpu_m5_attn_nope_mqa_nvfp4_tensor(g->o_buf, g->q_buf, g->mtp_kv_k, g->mtp_kv_v,
                            has_mtp_dsa ? g->idx_sel : NULL, 1, mpos,
                            DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM,
                            has_mtp_dsa ? g_ds4_m5.dsa_top_k : 0)
                    : ds4_gpu_m5_attn_nope_mqa_tensor(g->o_buf, g->q_buf, g->mtp_kv_k, g->mtp_kv_v,
                            has_mtp_dsa ? g->idx_sel : NULL, 1, mpos,
                            DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM,
                            has_mtp_dsa ? g_ds4_m5.dsa_top_k : 0));
            ok = ok && m5_graph_dense_mm(g->u, m, w->m5_mtp_attn_output, g->o_buf, 1);
            ok = ok && ds4_gpu_add_tensor(g->mtp_x, g->mtp_x, g->u, E);
        }
    }

    if (ok && want_head) {
        ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->mtp_xn, g->mtp_x, m->map, m->size,
                      w->m5_mtp_ffn_norm->abs_offset, 1, E, 0, DS4_RMS_EPS);
        if (ok && w->m5_mtp_gate_inp) {
            const ds4_gpu_tensor *r_in = w->m5_mtp_moe_sc_norm ? g->rx : g->mtp_xn;
            ok = ok && m5_graph_dense_mm(g->router_logits, m, w->m5_mtp_gate_inp, r_in, 1);
            ok = ok && ds4_gpu_m5_moe_router_tensor(g->top_idx, g->top_w, g->router_logits,
                          m->map, m->size, w->m5_mtp_exp_probs_b->abs_offset, 1, NE, K,
                          g_ds4_m5.router_bias_logit, g_ds4_m5.routed_scale);
            ok = ok && m5_graph_dense_mm(g->latent, m, w->m5_mtp_moe_down_proj, r_in, 1);
            if (g->ssd_streaming && ok) {
                const double tw0 = m5_now_ms();
                ok = ds4_gpu_end_commands() != 0;
                in_cmd = false;
                g->ssd_wait_ms += (m5_now_ms() - tw0);
                if (ok) {
                    const size_t idx_bytes = (size_t)K * sizeof(int32_t);
                    if (g->ssd_direct_ptr) {
                        const void *src = ds4_gpu_tensor_contents(g->top_idx);
                        if (!src) ok = false;
                        else memcpy(g->ssd_top_idx_host, src, idx_bytes);
                    } else {
                        ok = ds4_gpu_tensor_read(g->top_idx, 0, g->ssd_top_idx_host, (uint64_t)idx_bytes) != 0;
                    }
                }
                if (ok) {
                    ok = ds4_gpu_begin_commands() != 0;
                    in_cmd = ok;
                }
            }
            /* Shared expert runs while CPU prepares SSD slots for MTP MoE */
            ok = ok && m5_graph_dense_mm(g->ffn_h, m, w->m5_mtp_up_shexp, g->mtp_xn, 1);
            ok = ok && ds4_gpu_m5_sqrelu_tensor(g->ffn_h, FE, g_ds4_m5.sqrelu_clamp);
            ok = ok && m5_graph_dense_mm(g->u_sh, m, w->m5_mtp_down_shexp, g->ffn_h, 1);
            if (g->ssd_streaming) {
#ifdef __APPLE__
                ok = ok && ds4_gpu_flush_commands() != 0;
#endif
                ds4_layer_weights mtp_l;
                memset(&mtp_l, 0, sizeof(mtp_l));
                mtp_l.ffn_up_exps = w->m5_mtp_up_exps;
                mtp_l.ffn_down_exps = w->m5_mtp_down_exps;
                ok = ok && m5_ssd_prepare_layer_from_host(g, &mtp_l, g_ds4_m5.n_blocks, 1);
                ok = ok && ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(g->moe_h, g->latent,
                              g->ssd_slots_gpu, g->ssd_up_pool, w->m5_mtp_up_exps->type,
                              1, g->ssd_n_slots, K, LD, FE, g_ds4_m5.sqrelu_clamp);
                ok = ok && ds4_gpu_m5_moe_experts_down_accum_buf_tensor(g->routed_acc, g->moe_h,
                              g->ssd_slots_gpu, g->top_w, g->ssd_dn_pool, w->m5_mtp_down_exps->type,
                              1, g->ssd_n_slots, K, FE, LD);
            } else {
                ok = ok && ds4_gpu_m5_moe_experts_up_sqrelu_tensor(g->moe_h, g->latent, g->top_idx,
                              m->map, m->size, w->m5_mtp_up_exps->abs_offset, w->m5_mtp_up_exps->type,
                              1, NE, K, LD, FE, g_ds4_m5.sqrelu_clamp);
                ok = ok && ds4_gpu_m5_moe_experts_down_accum_tensor(g->routed_acc, g->moe_h, g->top_idx, g->top_w,
                              m->map, m->size, w->m5_mtp_down_exps->abs_offset, w->m5_mtp_down_exps->type,
                              1, NE, K, FE, LD);
            }
            ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->routed_norm, g->routed_acc, m->map, m->size,
                          w->m5_mtp_moe_up_norm->abs_offset, 1, LD, 0, DS4_RMS_EPS);
            ok = ok && m5_graph_dense_mm(g->u, m, w->m5_mtp_moe_up_proj, g->routed_norm, 1);
            ok = ok && ds4_gpu_add_tensor(g->mtp_x, g->mtp_x, g->u, E);
            ok = ok && ds4_gpu_add_tensor(g->mtp_x, g->mtp_x, g->u_sh, E);
        } else if (ok) {
            ok = ok && m5_graph_dense_mm(g->mtp_ffh, m, w->m5_mtp_ffn_up, g->mtp_xn, 1);
            ok = ok && ds4_gpu_m5_sqrelu_tensor(g->mtp_ffh, FD, g_ds4_m5.sqrelu_clamp);
            ok = ok && m5_graph_dense_mm(g->mtp_y, m, w->m5_mtp_ffn_down, g->mtp_ffh, 1);
            ok = ok && ds4_gpu_add_tensor(g->mtp_x, g->mtp_x, g->mtp_y, E);
        }

        if (ok) {
            ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->mtp_xn, g->mtp_x, m->map, m->size,
                          w->m5_mtp_shared_head_norm->abs_offset, 1, E, 0, DS4_RMS_EPS);
            ok = ok && m5_graph_dense_mm(g->mtp_logits, m, w->output, g->mtp_xn, 1);
            if (ok && argmax_out) {
                ok = ds4_gpu_argmax_tensor(g->argmax_id, g->mtp_logits, V) != 0;
            }
        }
    }

    if (in_cmd && !ds4_gpu_end_commands()) ok = false;
    ds4_gpu_tensor_free(h_view);
    if (!ok) return false;
    if (has_mtp_attn) g->mtp_pos++;
    if (logits_out && !ds4_gpu_tensor_read(g->mtp_logits, 0, logits_out, (uint64_t)V * sizeof(float))) return false;
    if (argmax_out && !ds4_gpu_tensor_read(g->argmax_id, 0, argmax_out, sizeof(int32_t))) return false;
    return true;
}

static bool m5_graph_mtp_predict(ds4_m5_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t h_row, int tok, float *logits_out) {
    return m5_graph_mtp_predict_ex(g, m, w, h_row, tok, logits_out, NULL);
}
