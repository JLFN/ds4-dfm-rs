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

static void qwen4v_bind(ds4_weights *w, const ds4_model *m) {
    ds4_qwen_vision_weights *v = &w->qwen_vision;

    /* A still image reaches the tower as two temporal patch halves, each a
     * 768-input convolution over the same frame (a video supplies two frames).
     * llama.cpp sums the two projections (mtmd-graph.cpp:371-375), and the
     * exporter stores them as two separate contiguous matrices, so they stay
     * two weights here: folding them into one 1536-input matrix would pair
     * inputs with the wrong filters. */
    v->patch_weight = required_tensor(m, "v.patch_embd.weight");
    v->patch_weight_2 = required_tensor(m, "v.patch_embd.weight.1");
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
    if (v->patch_weight_2) {
        /* Sidecar export: two separate [16,16,3] convolutions. */
        tensor_expect_layout4(v->patch_weight, mt, 4,
                              16u, 16u, 3u, DS4_QWEN_VISION_HIDDEN);
        tensor_expect_layout4(v->patch_weight_2, mt, 4,
                              16u, 16u, 3u, DS4_QWEN_VISION_HIDDEN);
    } else {
        /* Embedded tower: one 5D conv over both temporal frames. */
        tensor_expect_layout5(v->patch_weight, mt,
                              16u, 16u, 2u, 3u, DS4_QWEN_VISION_HIDDEN);
    }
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

/* Sidecar patch projection: the two temporal halves are separate 768-input
 * convolutions summed in the reference, so the device entry splits the packed
 * frame rows and adds both GEMMs. */
static bool qwen4v_patch_project(
        ds4_gpu_tensor *out, const ds4_model *m,
        const ds4_tensor *w0, const ds4_tensor *w1,
        const ds4_gpu_tensor *patches, uint64_t n_tokens) {
    return ds4_gpu_qwen4exp_vision_patch_project_tensor(
               out, m->map, m->size, w0->abs_offset, w1->abs_offset,
               patches, (uint32_t)n_tokens,
               DS4_QWEN_VISION_PATCH_DIM / 2u, DS4_QWEN_VISION_HIDDEN,
               w0->type == DS4_TENSOR_BF16 ? 1 : 0) != 0;
}
