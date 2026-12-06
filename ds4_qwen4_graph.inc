/* ds4_qwen4_graph.inc -- decode-step CUDA graph orchestration for Qwen4.
 * Port of ds4_ds41_graph.inc; ds41's file stays untouched.
 *
 * Compiled into ds4.c (plain C), so it drives the extern "C" primitives
 * declared in ds4_gpu.h and never includes cuda/qwen4_graph.cuh.
 *
 * Capture is gated off: the Qwen4 forward still passes pos0 BY VALUE into its
 * GPU entries (ds4.c:26558, 26563, 26548, 26550, 26573, 26590, 26595, 26657,
 * 26038, 26095), which a capture would bake and replay stale.  The project's
 * existing live-scalar substrate (struct ds4_decode_scalars,
 * ds4_cuda.cu:731-760; struct ds4_layer_scalars, ds4_cuda.cu:771-782) is the
 * mechanism to lift those sites onto, and qwen4_graph_capture_capable() is the
 * last switch flipped, never the first.  Until then every entry declines and
 * the eager path is unchanged.
 *
 * Qwen4 vs ds41, open for that lift: GDN recurrent state mutates in place per
 * row (ds4.c:25805-25815); QSA pooling is a host branch (ds4.c:26571); the
 * checkpoint slab is demand-mapped (ds4.c:47903-47904, 48096-48109); PLE reads
 * the probe store on the host inside the step (ds4.c:28942); the expert cache
 * reads routing ids back every step (ds4_qwen4_cache.inc).
 */
#ifndef DS4_QWEN4_GRAPH_INC
#define DS4_QWEN4_GRAPH_INC

/* Position bucket, ds41's choice kept (ds4_ds41_graph.inc:49). */
#define QWEN4_DGRAPH_BUCKET 1024u
/* Graphs indexed by rows: [1] decode, [2..verify] MTP batches. */
#define QWEN4_DGRAPH_NMAX (DS4_QWEN4_MTP_VERIFY_ROWS + 1u)
#define QWEN4_DGRAPH_BANKS 2u

typedef struct {
    void *exec;
    uint32_t lo, cap;
    uint64_t gen;
} qwen4_dg_inst;

typedef struct {
    qwen4_dg_inst g[QWEN4_DGRAPH_NMAX];
    int32_t *tokv, *posv, *next;   /* pinned: zero-copy upload sources / readback landing */
    ds4_gpu_tensor *am;            /* device row ids [NMAX] int32 */
    uint32_t captures, regrow;
    int n1_off, batch_off;
    int direct_pending; int32_t pending_tok;
    uint32_t cur_n;
} qwen4_decode_graph;

/* One owner per bank, keyed by the graph it belongs to. */
static struct {
    const ds4_qwen_gpu_graph *graph;
    qwen4_decode_graph dg;
} g_qwen4_dg[QWEN4_DGRAPH_BANKS];
static uint32_t g_qwen4_dg_n = 0u;

static qwen4_decode_graph *qwen4_dg_for(const ds4_qwen_gpu_graph *graph, int create) {
    for (uint32_t i = 0; i < g_qwen4_dg_n; i++) {
        if (g_qwen4_dg[i].graph == graph) return &g_qwen4_dg[i].dg;
    }
    if (!create || g_qwen4_dg_n >= QWEN4_DGRAPH_BANKS) return NULL;
    memset(&g_qwen4_dg[g_qwen4_dg_n].dg, 0, sizeof g_qwen4_dg[g_qwen4_dg_n].dg);
    g_qwen4_dg[g_qwen4_dg_n].graph = graph;
    return &g_qwen4_dg[g_qwen4_dg_n++].dg;
}

/* Family-scoped switch, ds41's shape (ds4_ds41_graph.inc:87-91). */
static int g_qwen4_graph_on = -1;
static int qwen4_graph_enabled(void) {
    if (g_qwen4_graph_on < 0) g_qwen4_graph_on = getenv("DS4_QWEN4_NO_GRAPH") ? 0 : 1;
    return g_qwen4_graph_on;
}

/* Readback diagnostics stay direct: they sync inside the forward. */
static int qwen4_graph_diag(void) {
    static int on = -1;
    if (on < 0) on = (getenv("DS4_QWEN4_CACHE_PROBE") || getenv("DS4_QWEN4_FWD_TRACE")) ? 1 : 0;
    return on;
}

/* Flip after the by-value lift; a capture recorded before it replays stale. */
static int qwen4_graph_capture_capable(void) {
    return 0;
}

static bool qwen4_graph_ready(const ds4_qwen_gpu_graph *graph, uint32_t rows) {
    const qwen4_decode_graph *dg = qwen4_dg_for(graph, 0);
    return qwen4_graph_enabled() && qwen4_graph_capture_capable() && graph->length > 0u &&
           rows == 1u && !graph->mrope_active && !graph->image_features &&
           !qwen4_graph_diag() && !(dg && dg->n1_off);
}

static bool qwen4_graph_batch_ready(const ds4_qwen_gpu_graph *graph, uint32_t rows) {
    const qwen4_decode_graph *dg = qwen4_dg_for(graph, 0);
    return qwen4_graph_enabled() && qwen4_graph_capture_capable() &&
           rows >= 2u && rows < QWEN4_DGRAPH_NMAX && !graph->mrope_active &&
           !graph->image_features && !qwen4_graph_diag() &&
           graph->verify_frontier_valid && !(dg && dg->batch_off);
}

/* Allocate before any capture: every pointer here is baked into the nodes. */
static bool qwen4_graph_alloc_for(const ds4_qwen_gpu_graph *graph) {
    qwen4_decode_graph *dg = qwen4_dg_for(graph, 1);
    if (!dg) return false;
    if (dg->tokv) return true;
    dg->tokv = ds4_gpu_host_alloc((uint64_t)QWEN4_DGRAPH_NMAX * sizeof(int32_t));
    dg->posv = ds4_gpu_host_alloc((uint64_t)QWEN4_DGRAPH_NMAX * sizeof(int32_t));
    dg->next = ds4_gpu_host_alloc((uint64_t)QWEN4_DGRAPH_NMAX * sizeof(int32_t));
    dg->am   = ds4_gpu_tensor_alloc((uint64_t)QWEN4_DGRAPH_NMAX * sizeof(int32_t));
    return dg->tokv && dg->posv && dg->next && dg->am;
}

static void qwen4_graph_free_for(const ds4_qwen_gpu_graph *graph) {
    qwen4_decode_graph *dg = qwen4_dg_for(graph, 0);
    if (!dg) return;
    for (uint32_t n = 0; n < QWEN4_DGRAPH_NMAX; n++) {
        if (dg->g[n].exec) ds4_gpu_qwen4_graph_free(dg->g[n].exec);
        dg->g[n].exec = NULL;
    }
    ds4_gpu_host_free(dg->tokv);
    ds4_gpu_host_free(dg->posv);
    ds4_gpu_host_free(dg->next);
    if (dg->am) ds4_gpu_tensor_free(dg->am);
    memset(dg, 0, sizeof *dg);
}

/* A moved scratch pointer invalidates every capture (ds4_ds41_graph.inc:271-276). */
static void qwen4_graph_invalidate(qwen4_decode_graph *dg, const char *why) {
    int any = 0;
    for (uint32_t n = 0; n < QWEN4_DGRAPH_NMAX; n++) {
        if (dg->g[n].exec) {
            ds4_gpu_qwen4_graph_free(dg->g[n].exec);
            dg->g[n].exec = NULL;
            any = 1;
        }
    }
    if (any) {
        fprintf(stderr, "ds4: [qwen4 graph] %s: graphs invalidated, re-capturing\n", why);
        dg->regrow++;
    }
}

/* Launch one step.  Declines (returns false, nothing sent) while capture is
 * gated off, so the caller keeps its eager route. */
static bool qwen4_graph_launch(ds4_qwen_gpu_graph *graph, const int32_t *ids, uint32_t rows) {
    if (rows == 1u ? !qwen4_graph_ready(graph, rows) : !qwen4_graph_batch_ready(graph, rows)) {
        return false;
    }
    if (!qwen4_graph_alloc_for(graph)) return false;
    qwen4_decode_graph *dg = qwen4_dg_for(graph, 0);
    qwen4_dg_inst *in = &dg->g[rows];
    if (graph->length + rows > graph->context_cap) {
        fprintf(stderr, "ds4: [qwen4 graph] context full (%u+%u > %u)\n",
                graph->length, rows, graph->context_cap);
        return false;
    }
    for (uint32_t i = 0; i < rows; i++) {
        dg->tokv[i] = ids[i];
        dg->posv[i] = (int32_t)(graph->length + i);
    }
    __sync_synchronize();

    if (in->exec && in->gen != ds4_gpu_v41_scratch_generation()) {
        qwen4_graph_invalidate(dg, "backend scratch moved");
    }
    if (!in->exec || graph->length < in->lo || graph->length + rows - 1u > in->cap) {
        return false;   /* no capture path until the lift lands */
    }
    if (!ds4_gpu_qwen4_graph_launch(in->exec)) return false;
    dg->cur_n = rows;
    return true;
}

static bool qwen4_graph_wait(ds4_qwen_gpu_graph *graph, int32_t *next) {
    qwen4_decode_graph *dg = qwen4_dg_for(graph, 0);
    if (!dg || !dg->cur_n) return false;
    if (!ds4_gpu_synchronize()) return false;
    const uint32_t n = dg->cur_n;
    if (!ds4_gpu_tensor_read_zerocopy(dg->next, dg->am, 0u, (uint64_t)n * sizeof(int32_t))) return false;
    if (next) *next = dg->next[0];
    return true;
}

#endif /* DS4_QWEN4_GRAPH_INC */
