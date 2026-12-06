/* cuda/qwen4_vision.cuh — Qwen4-35B vision tower sidecar primitives.
 *
 * The released text GGUF has no tower; the mmproj sidecar keeps the learned
 * 48x48 position table in F32, while the embedded-tower kernel in ds4_cuda.cu
 * decodes Q8_0 blocks.  This is the F32 twin, used only when the sidecar
 * binder reports position_f32.  Arithmetic order matches the Q8_0 kernel:
 * four bilinear taps accumulated into the patch row, then bias. */

__global__ static void qwen4v_patch_position_f32_kernel(
        float *hidden, const float *bias, const float *position,
        const int32_t *indices, const float *weights,
        uint32_t rows, uint32_t dim) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t count = (uint64_t)rows * dim;
    if (i >= count) return;
    const uint32_t row = (uint32_t)(i / dim);
    const uint32_t d = (uint32_t)(i - (uint64_t)row * dim);
    float p = 0.0f;
    for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t index = (uint32_t)indices[4u * row + k];
        p += weights[4u * row + k] * position[(uint64_t)index * dim + d];
    }
    hidden[i] += bias[d] + p;
}

extern "C" int ds4_gpu_qwen4exp_vision_patch_position_f32_tensor(
        ds4_gpu_tensor *hidden, const void *model_map, uint64_t model_size,
        uint64_t patch_bias_offset, uint64_t position_weight_offset,
        const ds4_gpu_tensor *position_indices,
        const ds4_gpu_tensor *position_weights,
        uint32_t rows, uint32_t hidden_dim) {
    const uint64_t values = (uint64_t)rows * hidden_dim;
    const uint64_t bias_bytes = (uint64_t)hidden_dim * sizeof(float);
    const uint64_t pos_bytes =
        (uint64_t)2304u * hidden_dim * sizeof(float);
    if (!hidden || !model_map || !position_indices || !position_weights ||
        rows == 0u || hidden_dim == 0u ||
        values > UINT64_MAX / sizeof(float) ||
        hidden->bytes < values * sizeof(float) ||
        position_indices->bytes < (uint64_t)rows * 4u * sizeof(int32_t) ||
        position_weights->bytes < (uint64_t)rows * 4u * sizeof(float) ||
        patch_bias_offset > model_size ||
        bias_bytes > model_size - patch_bias_offset ||
        position_weight_offset > model_size ||
        pos_bytes > model_size - position_weight_offset)
        return 0;
    const float *bias = (const float *)cuda_model_range_ptr(
        model_map, patch_bias_offset, bias_bytes, "Qwen vision patch bias");
    const float *position = (const float *)cuda_model_range_ptr(
        model_map, position_weight_offset, pos_bytes,
        "Qwen vision position embedding");
    if (!bias || !position) return 0;
    qwen4v_patch_position_f32_kernel<<<
        (values + 255u) / 256u, 256u, 0, ds4_current_stream()>>>(
        (float *)hidden->ptr, bias, position,
        (const int32_t *)position_indices->ptr,
        (const float *)position_weights->ptr, rows, hidden_dim);
    return cuda_ok(cudaGetLastError(), "Qwen vision F32 patch/position launch");
}
