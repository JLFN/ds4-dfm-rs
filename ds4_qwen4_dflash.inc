/* Qwen4-35B-A3B DFlash2 block drafter, ported from the llama.cpp reference
 * (JLFN/llama.cpp branch qwen4-spark-dflash2, src/models/dflash2.cpp
 * load_tensors_dflash2 / build_dflash2_conv / build_dflash2_selector, and
 * src/models/dflash.cpp build_inject / build_layers).
 *
 * Geometry from the RadixArk checkpoint config.json: five causal draft
 * layers, hidden 2048, 16 query and 2 KV heads at 128, sliding window 2048,
 * conv kernel 2 over groups of 16, selector rank 256 with top-16 candidates,
 * block 8, mask token 248077. Taps at target layers 19/23/27/31/35.
 *
 * The draft has no token embedding and no output head: both come from the
 * target, exactly as get_tok_embd / get_lm_head do in the reference.
 *
 *   target attn_mix (5 taps) ─▶ sum fc_k ─▶ hidden_norm ─▶ per-layer k/v
 *                             ─▶ k_norm + RoPE ─▶ draft ring at target pos
 *   block [anchor, MASK...] ─▶ 5 x [ rms ─▶ conv ─▶ q/k/v ─▶ ring + causal
 *                              attn ─▶ o ─▶ conv ─▶ +h ; rms ─▶ conv ─▶
 *                              SwiGLU ─▶ conv ─▶ +h ] ─▶ norm ─▶ target head
 *                             ─▶ selector walk from the anchor
 */
#ifndef DS4_QWEN4_DFLASH_INC
#define DS4_QWEN4_DFLASH_INC

typedef struct {
    const ds4_tensor *attn_norm, *post_attn_norm;
    const ds4_tensor *q, *k, *v, *o, *q_norm, *k_norm;
    const ds4_tensor *gate, *up, *down;
    const ds4_tensor *attn_kp, *attn_base, *mlp_kp, *mlp_base;
} ds4_q4_draft_layer;

struct ds4_q4_draft {
    const ds4_model *m;
    const ds4_tensor *fc[5];
    const ds4_tensor *hidden_norm, *norm, *project, *pred, *succ;
    ds4_q4_draft_layer layer[5];
    /* runtime */
    ds4_gpu_tensor *ring[5];
    ds4_gpu_tensor *acc, *tmp, *ck, *cv;
    ds4_gpu_tensor *h, *x, *xc, *dyn, *q, *k, *v, *heads, *o, *gate, *up;
    ds4_gpu_tensor *logits, *proj, *tokens, *ids, *emb;
    float *host_logits, *host_proj;
    bool ready;
};

static const uint32_t DS4_Q4_DF_TAPS[5] = {19u, 23u, 27u, 31u, 35u};
enum {
    DS4_Q4_DF_LAYERS = 5, DS4_Q4_DF_HIDDEN = 2048, DS4_Q4_DF_HEADS = 16,
    DS4_Q4_DF_KV_HEADS = 2, DS4_Q4_DF_HEAD = 128, DS4_Q4_DF_KV = 256,
    DS4_Q4_DF_FF = 6144, DS4_Q4_DF_DYN = 512, DS4_Q4_DF_RANK = 256,
    DS4_Q4_DF_TOP = 16, DS4_Q4_DF_BLOCK = 8, DS4_Q4_DF_VOCAB = 248320,
    DS4_Q4_DF_MASK = 248077,
};
static const float DS4_Q4_DF_EPS = 1e-6f, DS4_Q4_DF_THETA = 10000000.0f;

static struct ds4_q4_draft *g_qwen_draft;

static const ds4_tensor *qwen4_draft_tensor(const ds4_model *m,
                                            const char *name) {
    return model_find_tensor(m, name);
}

static bool qwen4_draft_bind(struct ds4_q4_draft *d, const ds4_model *m) {
    if (!d || !m) return false;
    memset(d, 0, sizeof(*d));
    d->m = m;
    char name[96];
    for (uint32_t i = 0; i < 5u; i++) {
        snprintf(name, sizeof name, "fc.%u.weight", i);
        d->fc[i] = qwen4_draft_tensor(m, name);
        if (!d->fc[i]) return false;
    }
    d->hidden_norm = qwen4_draft_tensor(m, "hidden_norm.weight");
    d->norm = qwen4_draft_tensor(m, "norm.weight");
    d->project = qwen4_draft_tensor(m,
        "candidate_selector.hidden_projection.weight");
    d->pred = qwen4_draft_tensor(m, "candidate_selector.predecessor_codebook");
    d->succ = qwen4_draft_tensor(m, "candidate_selector.successor_codebook");
    if (!d->hidden_norm || !d->norm || !d->project || !d->pred || !d->succ)
        return false;
    for (uint32_t il = 0; il < DS4_Q4_DF_LAYERS; il++) {
        ds4_q4_draft_layer *l = &d->layer[il];
        snprintf(name, sizeof name, "layers.%u.input_layernorm.weight", il);
        l->attn_norm = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.post_attention_layernorm.weight", il);
        l->post_attn_norm = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.self_attn.q_proj.weight", il);
        l->q = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.self_attn.k_proj.weight", il);
        l->k = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.self_attn.v_proj.weight", il);
        l->v = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.self_attn.o_proj.weight", il);
        l->o = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.self_attn.q_norm.weight", il);
        l->q_norm = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.self_attn.k_norm.weight", il);
        l->k_norm = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.mlp.gate_proj.weight", il);
        l->gate = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.mlp.up_proj.weight", il);
        l->up = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.mlp.down_proj.weight", il);
        l->down = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.attention_conv.kernel_projection.weight", il);
        l->attn_kp = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.attention_conv.base_kernel", il);
        l->attn_base = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.mlp_conv.kernel_projection.weight", il);
        l->mlp_kp = qwen4_draft_tensor(m, name);
        snprintf(name, sizeof name, "layers.%u.mlp_conv.base_kernel", il);
        l->mlp_base = qwen4_draft_tensor(m, name);
        if (!l->attn_norm || !l->post_attn_norm || !l->q || !l->k || !l->v ||
            !l->o || !l->q_norm || !l->k_norm || !l->gate || !l->up ||
            !l->down || !l->attn_kp || !l->attn_base || !l->mlp_kp ||
            !l->mlp_base)
            return false;
    }
    return true;
}

static void qwen4_draft_free(struct ds4_q4_draft *d) {
    if (!d) return;
    for (uint32_t i = 0; i < 5u; i++) ds4_gpu_tensor_free(d->ring[i]);
    ds4_gpu_tensor **all[] = {
        &d->acc, &d->tmp, &d->ck, &d->cv, &d->h, &d->x, &d->xc, &d->dyn,
        &d->q, &d->k, &d->v, &d->heads, &d->o, &d->gate, &d->up, &d->logits,
        &d->proj, &d->tokens, &d->ids, &d->emb,
    };
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        ds4_gpu_tensor_free(*all[i]);
    free(d->host_logits);
    free(d->host_proj);
    memset(d, 0, sizeof(*d));
}

/* Ring capacity follows the reference: sliding window plus one block. */
static const uint32_t DS4_Q4_DF_CAP =
    (uint32_t)(2048 + DS4_Q4_DF_BLOCK);

static bool qwen4_draft_alloc(struct ds4_q4_draft *d) {
    if (!d || !d->m) return false;
    const uint64_t f = sizeof(float);
    const uint64_t ring_bytes =
        (uint64_t)DS4_Q4_DF_CAP * 2u * DS4_Q4_DF_KV * sizeof(uint16_t);
    for (uint32_t i = 0; i < 5u; i++) {
        d->ring[i] = ds4_gpu_tensor_alloc(ring_bytes);
        if (!d->ring[i]) { qwen4_draft_free(d); return false; }
    }
    const uint64_t rows = 1024;   /* tap rows of one prefill chunk */
    const uint64_t block = DS4_Q4_DF_BLOCK;
#define Q4_DF_ALLOC(field, count) do { \
        d->field = ds4_gpu_tensor_alloc((uint64_t)(count)); \
        if (!d->field) { qwen4_draft_free(d); return false; } \
    } while (0)
    Q4_DF_ALLOC(acc, rows * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(tmp, rows * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(ck, rows * DS4_Q4_DF_KV * f);
    Q4_DF_ALLOC(cv, rows * DS4_Q4_DF_KV * f);
    Q4_DF_ALLOC(h, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(emb, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(x, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(xc, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(dyn, block * DS4_Q4_DF_DYN * f);
    Q4_DF_ALLOC(q, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(k, block * DS4_Q4_DF_KV * f);
    Q4_DF_ALLOC(v, block * DS4_Q4_DF_KV * f);
    Q4_DF_ALLOC(heads, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(o, block * DS4_Q4_DF_HIDDEN * f);
    Q4_DF_ALLOC(gate, block * DS4_Q4_DF_FF * f);
    Q4_DF_ALLOC(up, block * DS4_Q4_DF_FF * f);
    Q4_DF_ALLOC(logits, block * DS4_Q4_DF_VOCAB * f);
    Q4_DF_ALLOC(proj, block * DS4_Q4_DF_RANK * f);
    Q4_DF_ALLOC(tokens, block * sizeof(int32_t));
    Q4_DF_ALLOC(ids, block * sizeof(int32_t));
#undef Q4_DF_ALLOC
    d->host_logits = malloc((size_t)block * DS4_Q4_DF_VOCAB * f);
    d->host_proj = malloc((size_t)block * DS4_Q4_DF_RANK * f);
    if (!d->host_logits || !d->host_proj) { qwen4_draft_free(d); return false; }
    d->ready = true;
    return true;
}

/* After target layer `il`: fc_k of the attention mix into acc; after the last
 * tap, hidden_norm of the sum and every draft layer's k/v at their positions
 * (reference dflash2.cpp build_inject). */
static bool qwen4_draft_tap(const ds4_qwen_hc_ws *ws, const ds4_model *m,
                            uint32_t il, uint32_t rows, uint32_t pos) {
    struct ds4_q4_draft *d = g_qwen_draft;
    (void)m;
    if (!d || !d->ready || !ws || !ws->mixed || !d->m) return true;
    const ds4_model *wm = d->m;   /* every draft tensor lives in the sidecar */
    uint32_t k = 0;
    while (k < 5u && DS4_Q4_DF_TAPS[k] != il) k++;
    if (k == 5u) return true;
    if (!plain_graph_matmul_tensor(k ? d->tmp : d->acc, wm, d->fc[k],
                                   DS4_Q4_DF_HIDDEN, DS4_Q4_DF_HIDDEN,
                                   ws->mixed, rows))
        return false;
    if (k && !ds4_gpu_exaone_add_tensor(d->acc, d->tmp,
                                        (uint64_t)rows * DS4_Q4_DF_HIDDEN))
        return false;
    if (k + 1u < 5u) return true;
    if (!ds4_gpu_exaone_rms_norm_tensor(d->acc, d->acc, wm->map, wm->size,
                                        d->hidden_norm->abs_offset,
                                        DS4_Q4_DF_HIDDEN, rows,
                                        DS4_Q4_DF_EPS))
        return false;
    for (uint32_t l = 0; l < DS4_Q4_DF_LAYERS; l++) {
        const ds4_q4_draft_layer *L = &d->layer[l];
        if (!plain_graph_matmul_tensor(d->ck, wm, L->k, DS4_Q4_DF_HIDDEN,
                                       DS4_Q4_DF_KV, d->acc, rows) ||
            !plain_graph_matmul_tensor(d->cv, wm, L->v, DS4_Q4_DF_HIDDEN,
                                       DS4_Q4_DF_KV, d->acc, rows) ||
            !ds4_gpu_exaone_qk_norm_rope_tensor(
                d->ck, wm->map, wm->size, L->k_norm->abs_offset,
                DS4_Q4_DF_KV_HEADS, DS4_Q4_DF_HEAD, DS4_Q4_DF_HEAD, pos, rows,
                DS4_Q4_DF_THETA, DS4_Q4_DF_EPS, 1) ||
            !ds4_gpu_exaone_kv_store_tensor(d->ring[l], d->ck, d->cv,
                                            DS4_Q4_DF_KV, rows, pos,
                                            DS4_Q4_DF_CAP))
            return false;
    }
    return true;
}

/* The five draft layers over rows at start..start+n-1; x ends as norm(h). */
static bool qwen4_draft_layers(struct ds4_q4_draft *d, uint32_t start,
                               uint32_t n) {
    const ds4_model *m = d->m;
    const uint64_t hidden = (uint64_t)n * DS4_Q4_DF_HIDDEN;
#define Q4DF_STEP(expr, tag) do { \
        if (!(expr)) { \
            fprintf(stderr, "ds4: DFlash2 %s failed (layer %u rows %u start %u)\n", \
                    (tag), il, n, start); \
            return false; \
        } \
    } while (0)
    for (uint32_t il = 0; il < DS4_Q4_DF_LAYERS; il++) {
        const ds4_q4_draft_layer *l = &d->layer[il];
        Q4DF_STEP(ds4_gpu_exaone_rms_norm_tensor(
            d->x, d->h, m->map, m->size, l->attn_norm->abs_offset,
            DS4_Q4_DF_HIDDEN, n, DS4_Q4_DF_EPS), "attn-norm");
        Q4DF_STEP(plain_graph_matmul_tensor(d->dyn, m, l->attn_kp,
            DS4_Q4_DF_HIDDEN, DS4_Q4_DF_DYN, d->x, n), "attn-conv-proj");
        Q4DF_STEP(ds4_gpu_qwen4_df_conv(d->xc, d->x, d->dyn, m->map, m->size,
            l->attn_base->abs_offset, 0u, n), "attn-conv-in");
        Q4DF_STEP(plain_graph_matmul_tensor(d->q, m, l->q, DS4_Q4_DF_HIDDEN,
            DS4_Q4_DF_HIDDEN, d->xc, n), "q-proj");
        Q4DF_STEP(plain_graph_matmul_tensor(d->k, m, l->k, DS4_Q4_DF_HIDDEN,
            DS4_Q4_DF_KV, d->xc, n), "k-proj");
        Q4DF_STEP(plain_graph_matmul_tensor(d->v, m, l->v, DS4_Q4_DF_HIDDEN,
            DS4_Q4_DF_KV, d->xc, n), "v-proj");
        Q4DF_STEP(ds4_gpu_exaone_qk_norm_rope_tensor(
            d->q, m->map, m->size, l->q_norm->abs_offset, DS4_Q4_DF_HEADS,
            DS4_Q4_DF_HEAD, DS4_Q4_DF_HEAD, start, n, DS4_Q4_DF_THETA,
            DS4_Q4_DF_EPS, 1), "q-norm-rope");
        Q4DF_STEP(ds4_gpu_exaone_qk_norm_rope_tensor(
            d->k, m->map, m->size, l->k_norm->abs_offset, DS4_Q4_DF_KV_HEADS,
            DS4_Q4_DF_HEAD, DS4_Q4_DF_HEAD, start, n, DS4_Q4_DF_THETA,
            DS4_Q4_DF_EPS, 1), "k-norm-rope");
        Q4DF_STEP(ds4_gpu_exaone_kv_store_tensor(d->ring[il], d->k, d->v,
            DS4_Q4_DF_KV, n, start, DS4_Q4_DF_CAP), "kv-store");
        Q4DF_STEP(ds4_gpu_qwen4_df_attn(d->heads, d->q, d->ring[il], 0u, start,
            n), "block-attn");
        Q4DF_STEP(plain_graph_matmul_tensor(d->o, m, l->o, DS4_Q4_DF_HIDDEN,
            DS4_Q4_DF_HIDDEN, d->heads, n), "o-proj");
        Q4DF_STEP(ds4_gpu_qwen4_df_conv(d->xc, d->o, d->dyn, m->map, m->size,
            l->attn_base->abs_offset, 1u, n), "attn-conv-out");
        Q4DF_STEP(ds4_gpu_exaone_add_tensor(d->h, d->xc, hidden), "attn-residual");
        Q4DF_STEP(ds4_gpu_exaone_rms_norm_tensor(
            d->x, d->h, m->map, m->size, l->post_attn_norm->abs_offset,
            DS4_Q4_DF_HIDDEN, n, DS4_Q4_DF_EPS), "ffn-norm");
        Q4DF_STEP(plain_graph_matmul_tensor(d->dyn, m, l->mlp_kp,
            DS4_Q4_DF_HIDDEN, DS4_Q4_DF_DYN, d->x, n), "ffn-conv-proj");
        Q4DF_STEP(ds4_gpu_qwen4_df_conv(d->xc, d->x, d->dyn, m->map, m->size,
            l->mlp_base->abs_offset, 0u, n), "ffn-conv-in");
        Q4DF_STEP(plain_graph_matmul_tensor(d->gate, m, l->gate,
            DS4_Q4_DF_HIDDEN, DS4_Q4_DF_FF, d->xc, n), "gate-proj");
        Q4DF_STEP(plain_graph_matmul_tensor(d->up, m, l->up,
            DS4_Q4_DF_HIDDEN, DS4_Q4_DF_FF, d->xc, n), "up-proj");
        Q4DF_STEP(ds4_gpu_step37_swiglu(d->gate, d->gate, d->up, NULL,
            DS4_Q4_DF_FF, n, 0.0f), "swiglu");
        Q4DF_STEP(plain_graph_matmul_tensor(d->o, m, l->down, DS4_Q4_DF_FF,
            DS4_Q4_DF_HIDDEN, d->gate, n), "down-proj");
        Q4DF_STEP(ds4_gpu_qwen4_df_conv(d->xc, d->o, d->dyn, m->map, m->size,
            l->mlp_base->abs_offset, 1u, n), "ffn-conv-out");
        Q4DF_STEP(ds4_gpu_exaone_add_tensor(d->h, d->xc, hidden), "ffn-residual");
    }
#undef Q4DF_STEP
    return ds4_gpu_exaone_rms_norm_tensor(d->x, d->h, m->map, m->size,
                                          d->norm->abs_offset,
                                          DS4_Q4_DF_HIDDEN, n,
                                          DS4_Q4_DF_EPS);
}

/* CandidateSelector at temperature 0 (reference build_dflash2_selector): the
 * row's top-16 unary logits, then score = unary + (pred[prev] * gate) .
 * succ[candidate]; the pick is the best score. */
static int qwen4_draft_pick(const struct ds4_q4_draft *d,
                            const ds4_model *m, const float *logits,
                            const float *gate, int prev, float *margin) {
    uint32_t id[DS4_Q4_DF_TOP];
    float unary[DS4_Q4_DF_TOP];
    uint32_t n = 0;
    for (uint32_t i = 0; i < DS4_Q4_DF_VOCAB; i++) {
        const float v = logits[i];
        if (!isfinite(v)) {
            if (getenv("DS4_QWEN4_DFLASH2_LOG"))
                fprintf(stderr, "ds4: DFlash2 non-finite logit %u = %f\n", i, v);
            return -1;
        }
        if (n == DS4_Q4_DF_TOP && v <= unary[n - 1u]) continue;
        uint32_t at = n < DS4_Q4_DF_TOP ? n++ : n - 1u;
        for (; at && unary[at - 1u] < v; at--) {
            unary[at] = unary[at - 1u];
            id[at] = id[at - 1u];
        }
        unary[at] = v;
        id[at] = i;
    }
    float pred[DS4_Q4_DF_RANK], succ[DS4_Q4_DF_RANK];
    ds4_ref_row(m, d->pred, (uint64_t)prev, pred);
    for (uint32_t r = 0; r < DS4_Q4_DF_RANK; r++) pred[r] *= gate[r];
    if (getenv("DS4_QWEN4_DFLASH2_LOG"))
        fprintf(stderr, "ds4: DFlash2 pick prev=%d top=%u gate0=%.4f pred0=%.4f succ0=%.4f\n",
                prev, n, gate[0], pred[0], d->succ ? 0.0f : 0.0f);
    int best = -1;
    float top = -INFINITY, second = -INFINITY;
    for (uint32_t k = 0; k < n; k++) {
        ds4_ref_row(m, d->succ, id[k], succ);
        if (k == 0 && getenv("DS4_QWEN4_DFLASH2_LOG"))
            fprintf(stderr, "ds4: DFlash2 succ row=%u s0=%.5f s1=%.5f type=%d dim=%llu\n",
                    id[k], succ[0], succ[1], (int)d->succ->type,
                    (unsigned long long)d->succ->dim[0]);
        float score = unary[k];
        for (uint32_t r = 0; r < DS4_Q4_DF_RANK; r++)
            score = fmaf(pred[r], succ[r], score);
        if (score > top) {
            second = top;
            top = score;
            best = (int)id[k];
        } else if (score > second) {
            second = score;
        }
    }
    *margin = top - second;
    if (getenv("DS4_QWEN4_DFLASH2_LOG"))
        fprintf(stderr, "ds4: DFlash2 pick best=%d top=%f second=%f\n",
                best, top, second);
    return best;
}

/* Proposals for tokens[1..n): embed the anchor and masks with the target's
 * table, run the trunk, then the target's head and the selector walk. */
static bool qwen4_draft_propose(struct ds4_q4_draft *d,
                                const ds4_model *m, const ds4_weights *w,
                                uint32_t n, uint32_t start, int *tokens) {
    if (!d || !d->ready || !m || !w || !tokens || n < 2u ||
        n > DS4_Q4_DF_BLOCK)
        return false;
    int ids[DS4_Q4_DF_BLOCK];
    ids[0] = tokens[0];
    for (uint32_t i = 1; i < n; i++) ids[i] = DS4_Q4_DF_MASK;
    if (!ds4_gpu_tensor_write(d->tokens, 0, ids,
                              (uint64_t)n * sizeof(int32_t)) ||
        !ds4_gpu_embed_tokens_quant_tensor(
            d->emb, d->tokens, m->map, m->size,
            w->token_embd->abs_offset, w->token_embd->type, DS4_Q4_DF_VOCAB,
            n, DS4_Q4_DF_HIDDEN))
        return false;
    if (!ds4_gpu_tensor_copy(d->h, 0, d->emb, 0,
                             (uint64_t)n * DS4_Q4_DF_HIDDEN * sizeof(float)) ||
        !qwen4_draft_layers(d, start, n))
        return false;
    if (getenv("DS4_QWEN4_DFLASH2_LOG")) {
        float probe[DS4_Q4_DF_HIDDEN];
        if (ds4_gpu_tensor_read(d->x, 0, probe, sizeof probe) != 0) {
            float mx = 0.0f; uint32_t bad = 0;
            for (uint32_t i = 0; i < DS4_Q4_DF_HIDDEN; i++) {
                if (!isfinite(probe[i])) bad++;
                else if (fabsf(probe[i]) > mx) mx = fabsf(probe[i]);
            }
            fprintf(stderr, "ds4: DFlash2 trunk start=%u max=%.4f bad=%u\n",
                    start, mx, bad);
        }
    }
    const uint64_t row = (uint64_t)DS4_Q4_DF_HIDDEN * sizeof(float);
    ds4_gpu_tensor *tail = ds4_gpu_tensor_view(d->x, row,
                                               (uint64_t)(n - 1u) * row);
    if (!tail) return false;
    const uint32_t rows = n - 1u;
    const bool ok_head = plain_graph_matmul_tensor(d->logits, m, w->output,
        DS4_Q4_DF_HIDDEN, DS4_Q4_DF_VOCAB, tail, rows);
    const bool ok_proj = ok_head && plain_graph_matmul_tensor(d->proj, d->m,
        d->project, DS4_Q4_DF_HIDDEN, DS4_Q4_DF_RANK, tail, rows);
    const bool ok_lg = ok_proj && ds4_gpu_tensor_read(d->logits, 0,
        d->host_logits, (uint64_t)rows * DS4_Q4_DF_VOCAB * sizeof(float));
    const bool ok_pj = ok_lg && ds4_gpu_tensor_read(d->proj, 0, d->host_proj,
        (uint64_t)rows * DS4_Q4_DF_RANK * sizeof(float));
    ds4_gpu_tensor_free(tail);
    if (!ok_head || !ok_proj || !ok_lg || !ok_pj) {
        fprintf(stderr, "ds4: DFlash2 head=%d proj=%d read_logits=%d read_proj=%d (rows %u start %u)\n",
                (int)ok_head, (int)ok_proj, (int)ok_lg, (int)ok_pj, rows, start);
        return false;
    }
    for (uint32_t i = 1; i < n; i++) {
        float margin = 0.0f;
        tokens[i] = qwen4_draft_pick(
            d, d->m, d->host_logits + (size_t)(i - 1u) * DS4_Q4_DF_VOCAB,
            d->host_proj + (size_t)(i - 1u) * DS4_Q4_DF_RANK, tokens[i - 1u],
            &margin);
        if (tokens[i] < 0 || tokens[i] >= DS4_Q4_DF_VOCAB) {
            fprintf(stderr, "ds4: DFlash2 selector row %u pick=%d (start %u)\n",
                    i, tokens[i], start);
            return false;
        }
    }
    return true;
}

#endif
