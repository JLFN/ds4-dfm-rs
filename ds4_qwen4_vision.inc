/* Qwen4-35B vision tower sidecar.
 *
 * The released text GGUF carries no vision tensors.  The tower ships as the
 * llama.cpp-style mmproj export named v.patch_embd*, v.blk.N.*, v.post_ln,
 * mm.0 and mm.2, in F16 with F32 norms and biases.  This file binds that
 * layout into ds4_qwen_vision_weights and validates it.  It is deliberately
 * separate from the engine's generic --vision encoder slot (V4.1, GLM-5.3,
 * Step, Ling, MiMo, MiniMax, Inkling-2): the Qwen tower reads its weights
 * through the sidecar model map, not the text model's.
 *
 * Source of truth for the graph shape: ds4-upstream qwen38-image-input-spec
 * and ds4.c's qwen4exp vision kernels (27 blocks, 16 heads x 72, FFN 4304,
 * merger 4608 -> hidden). */

/* The mmproj exporter writes the two temporal patch halves separately but
 * back to back; a still frame duplicates its only frame, so the Conv3D
 * reduces to one 1536-row matrix over the concatenated halves.  Bind a view
 * over both when they are physically adjacent. */
static ds4_tensor *qwen4v_patch_view(
        ds4_weights *w, const ds4_tensor *first, const ds4_tensor *second) {
    if (!w || !first || !second) return NULL;
    const bool matrix = first->type == DS4_TENSOR_F16 ||
                        first->type == DS4_TENSOR_BF16;
    if (!matrix || second->type != first->type ||
        first->bytes != second->bytes ||
        second->abs_offset != first->abs_offset + first->bytes) {
        return NULL;
    }
    ds4_tensor *t = xmalloc(sizeof(*t));
    *t = *first;
    t->ndim = 5u;
    memset(t->dim, 0, sizeof(t->dim));
    t->dim[0] = 16u;
    t->dim[1] = 16u;
    t->dim[2] = 2u;  /* temporal patch */
    t->dim[3] = 3u;  /* RGB */
    t->dim[4] = DS4_QWEN_VISION_HIDDEN;
    t->elements *= 2u;
    t->bytes *= 2u;
    if (w->n_qwen_views == w->cap_qwen_views) {
        w->cap_qwen_views = w->cap_qwen_views ? w->cap_qwen_views * 2u : 64u;
        w->qwen_views = xrealloc(w->qwen_views,
                                 (size_t)w->cap_qwen_views *
                                     sizeof(w->qwen_views[0]));
    }
    w->qwen_views[w->n_qwen_views++] = t;
    return t;
}

static void qwen4v_bind(ds4_weights *w, const ds4_model *m) {
    ds4_qwen_vision_weights *v = &w->qwen_vision;

    v->patch_weight = qwen4v_patch_view(
        w, required_tensor(m, "v.patch_embd.weight"),
        required_tensor(m, "v.patch_embd.weight.1"));
    if (!v->patch_weight) {
        ds4_die("Qwen vision: temporal patch halves are not adjacent F16");
    }
    v->patch_bias = required_tensor(m, "v.patch_embd.bias");
    v->position_weight = required_tensor(m, "v.position_embd.weight");
    /* The mmproj keeps the learned 48x48 table in F32; the ported kernel
     * decodes Q8_0, so the forward takes the dedicated F32 entry. */
    v->position_f32 = v->position_weight->type == DS4_TENSOR_F32;

    for (uint32_t il = 0; il < DS4_QWEN_VISION_LAYER_COUNT; il++) {
        ds4_qwen_vision_layer_weights *l = &v->layer[il];
        l->norm1_weight = tensor_by_namef(m, "v.blk.%u.ln1.weight", il);
        l->norm1_bias = tensor_by_namef(m, "v.blk.%u.ln1.bias", il);
        l->qkv_weight = tensor_by_namef(m, "v.blk.%u.attn_qkv.weight", il);
        l->qkv_bias = tensor_by_namef(m, "v.blk.%u.attn_qkv.bias", il);
        l->output_weight = tensor_by_namef(m, "v.blk.%u.attn_out.weight", il);
        l->output_bias = tensor_by_namef(m, "v.blk.%u.attn_out.bias", il);
        l->norm2_weight = tensor_by_namef(m, "v.blk.%u.ln2.weight", il);
        l->norm2_bias = tensor_by_namef(m, "v.blk.%u.ln2.bias", il);
        l->ffn_up_weight = tensor_by_namef(m, "v.blk.%u.ffn_up.weight", il);
        l->ffn_up_bias = tensor_by_namef(m, "v.blk.%u.ffn_up.bias", il);
        l->ffn_down_weight = tensor_by_namef(m, "v.blk.%u.ffn_down.weight", il);
        l->ffn_down_bias = tensor_by_namef(m, "v.blk.%u.ffn_down.bias", il);
        if (!l->norm1_weight || !l->norm1_bias || !l->qkv_weight ||
            !l->qkv_bias || !l->output_weight || !l->output_bias ||
            !l->norm2_weight || !l->norm2_bias || !l->ffn_up_weight ||
            !l->ffn_up_bias || !l->ffn_down_weight || !l->ffn_down_bias) {
            ds4_die("Qwen vision: block tensors are incomplete");
        }
    }

    v->merger_norm_weight = required_tensor(m, "v.post_ln.weight");
    v->merger_norm_bias = required_tensor(m, "v.post_ln.bias");
    v->merger_up_weight = required_tensor(m, "mm.0.weight");
    v->merger_up_bias = required_tensor(m, "mm.0.bias");
    v->merger_down_weight = required_tensor(m, "mm.2.weight");
    v->merger_down_bias = required_tensor(m, "mm.2.bias");
}

static void qwen4v_validate(const ds4_qwen_vision_weights *v) {
    if (!v || !v->patch_weight) {
        ds4_die("Qwen vision: sidecar weights are not bound");
    }
    /* A BF16 extraction (official checkpoint) and an F16 export (mmproj)
     * are both admitted; every matrix must use the same type. */
    const uint32_t mt = v->patch_weight->type;
    if (mt != DS4_TENSOR_F16 && mt != DS4_TENSOR_BF16) {
        ds4_die("Qwen vision: patch weight must be F16 or BF16");
    }
    tensor_expect_layout5(v->patch_weight, mt,
                          16u, 16u, 2u, 3u, DS4_QWEN_VISION_HIDDEN);
    tensor_expect_layout(v->patch_bias, DS4_TENSOR_F32, 1,
                         DS4_QWEN_VISION_HIDDEN, 0u, 0u);
    tensor_expect_layout(v->position_weight, DS4_TENSOR_F32, 2,
                         DS4_QWEN_VISION_HIDDEN, 2304u, 0u);
    for (uint32_t il = 0; il < DS4_QWEN_VISION_LAYER_COUNT; il++) {
        const ds4_qwen_vision_layer_weights *l = &v->layer[il];
        tensor_expect_layout(l->norm1_weight, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_HIDDEN, 0u, 0u);
        tensor_expect_layout(l->norm1_bias, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_HIDDEN, 0u, 0u);
        tensor_expect_layout(l->qkv_weight, mt, 2,
                             DS4_QWEN_VISION_HIDDEN,
                             3u * DS4_QWEN_VISION_HIDDEN, 0u);
        tensor_expect_layout(l->qkv_bias, DS4_TENSOR_F32, 1,
                             3u * DS4_QWEN_VISION_HIDDEN, 0u, 0u);
        tensor_expect_layout(l->output_weight, mt, 2,
                             DS4_QWEN_VISION_HIDDEN,
                             DS4_QWEN_VISION_HIDDEN, 0u);
        tensor_expect_layout(l->output_bias, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_HIDDEN, 0u, 0u);
        tensor_expect_layout(l->norm2_weight, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_HIDDEN, 0u, 0u);
        tensor_expect_layout(l->norm2_bias, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_HIDDEN, 0u, 0u);
        tensor_expect_layout(l->ffn_up_weight, mt, 2,
                             DS4_QWEN_VISION_HIDDEN,
                             DS4_QWEN_VISION_FF, 0u);
        tensor_expect_layout(l->ffn_up_bias, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_FF, 0u, 0u);
        tensor_expect_layout(l->ffn_down_weight, mt, 2,
                             DS4_QWEN_VISION_FF,
                             DS4_QWEN_VISION_HIDDEN, 0u);
        tensor_expect_layout(l->ffn_down_bias, DS4_TENSOR_F32, 1,
                             DS4_QWEN_VISION_HIDDEN, 0u, 0u);
    }
    tensor_expect_layout(v->merger_norm_weight, DS4_TENSOR_F32, 1,
                         DS4_QWEN_VISION_HIDDEN, 0u, 0u);
    tensor_expect_layout(v->merger_norm_bias, DS4_TENSOR_F32, 1,
                         DS4_QWEN_VISION_HIDDEN, 0u, 0u);
    tensor_expect_layout(v->merger_up_weight, mt, 2,
                         DS4_QWEN_VISION_MERGED,
                         DS4_QWEN_VISION_MERGED, 0u);
    tensor_expect_layout(v->merger_up_bias, DS4_TENSOR_F32, 1,
                         DS4_QWEN_VISION_MERGED, 0u, 0u);
    tensor_expect_layout(v->merger_down_weight, mt, 2,
                         DS4_QWEN_VISION_MERGED, DS4_N_EMBD, 0u);
    tensor_expect_layout(v->merger_down_bias, DS4_TENSOR_F32, 1,
                         DS4_N_EMBD, 0u, 0u);
}

/* Vision GEMMs that keep the sidecar's F16 weights; the text path's plain
 * matmul only dispatches Q8_0/Q4_K/BF16. */
static bool qwen4v_matmul(
        ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
        uint64_t n_tokens) {
    if (w->type == DS4_TENSOR_F16) {
        return ds4_gpu_matmul_f16_tensor(
                   out, m->map, m->size, w->abs_offset,
                   in_dim, out_dim, x, n_tokens) != 0;
    }
    return plain_graph_matmul_tensor(out, m, w, in_dim, out_dim, x, n_tokens);
}
