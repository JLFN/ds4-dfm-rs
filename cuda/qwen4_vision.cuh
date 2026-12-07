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

/* The packed patch row interleaves the two temporal halves per channel
 * ([c][f][plane]); each half feeds its own 768-input convolution, and the
 * reference sums both projections (mtmd-graph.cpp:371-375).  Split the row
 * into two contiguous frame rows so each can run a plain matrix multiply. */
__global__ static void qwen4v_patch_split_kernel(
        float *x0, float *x1, const float *in, uint32_t rows, uint32_t dim) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t count = (uint64_t)rows * dim;
    if (i >= count) return;
    const uint32_t row = (uint32_t)(i / dim);
    const uint32_t k = (uint32_t)(i - (uint64_t)row * dim);
    const uint32_t plane = dim / 3u;
    const uint64_t src = (uint64_t)row * 2u * dim +
                         (uint64_t)(k / plane) * 2u * plane + k % plane;
    x0[i] = in[src];
    x1[i] = in[src + plane];
}

__global__ static void qwen4v_add_inplace_kernel(
        float *acc, const float *x, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) acc[i] += x[i];
}

extern "C" int ds4_gpu_qwen4exp_vision_patch_project_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight0_offset, uint64_t weight1_offset,
        const ds4_gpu_tensor *patches, uint32_t rows, uint32_t in_dim,
        uint32_t out_dim, int bf16) {
    if (!out || !patches || !model_map || rows == 0u || in_dim == 0u ||
        in_dim % 3u != 0u || out_dim == 0u) return 0;
    const uint64_t in_values = (uint64_t)rows * in_dim;
    const uint64_t out_values = (uint64_t)rows * out_dim;
    if (in_values > UINT64_MAX / (2u * sizeof(float)) ||
        patches->bytes < 2u * in_values * sizeof(float) ||
        out_values > UINT64_MAX / sizeof(float) ||
        out->bytes < out_values * sizeof(float)) return 0;
    /* One block: cuda_tmp_alloc aliases every caller, and both halves must
     * stay live until both GEMMs drain.  The block is larger than the
     * activation scratch each GEMM requests, so neither call can resize it. */
    const uint64_t x_bytes = 2u * in_values * sizeof(float);
    const uint64_t acc_bytes = out_values * sizeof(float);
    if (x_bytes > UINT64_MAX - acc_bytes) return 0;
    float *x0 = (float *)cuda_tmp_alloc(x_bytes + acc_bytes,
                                        "qwen vision patch halves");
    if (!x0) return 0;
    float *x1 = x0 + in_values;
    float *acc = x1 + in_values;
    ds4_gpu_tensor frame0 = {0}, frame1 = {0}, sum = {0};
    frame0.ptr = x0;
    frame0.bytes = in_values * sizeof(float);
    frame1.ptr = x1;
    frame1.bytes = in_values * sizeof(float);
    sum.ptr = acc;
    sum.bytes = acc_bytes;
    qwen4v_patch_split_kernel<<<
        (in_values + 255u) / 256u, 256u, 0, ds4_current_stream()>>>(
        x0, x1, (const float *)patches->ptr, rows, in_dim);
    if (!cuda_ok(cudaGetLastError(), "Qwen vision patch split launch")) return 0;
    const int first = bf16
        ? ds4_gpu_matmul_bf16_tensor(out, model_map, model_size,
              weight0_offset, in_dim, out_dim, &frame0, rows)
        : ds4_gpu_matmul_f16_tensor(out, model_map, model_size,
              weight0_offset, in_dim, out_dim, &frame0, rows);
    const int second = bf16
        ? ds4_gpu_matmul_bf16_tensor(&sum, model_map, model_size,
              weight1_offset, in_dim, out_dim, &frame1, rows)
        : ds4_gpu_matmul_f16_tensor(&sum, model_map, model_size,
              weight1_offset, in_dim, out_dim, &frame1, rows);
    if (!first || !second) return 0;
    qwen4v_add_inplace_kernel<<<
        (out_values + 255u) / 256u, 256u, 0, ds4_current_stream()>>>(
        (float *)out->ptr, acc, out_values);
    return cuda_ok(cudaGetLastError(), "Qwen vision patch add launch");
}
