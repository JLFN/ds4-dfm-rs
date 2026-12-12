/* Qwen4 DFlash2 draft primitives.
 *
 * Mirrors the reference draft graph in llama.cpp (src/models/dflash2.cpp
 * build_dflash2_conv, and the causal cache-aware attention in
 * src/models/dflash.cpp build_layers). Qwen4 numbers come from the RadixArk
 * checkpoint config.json: hidden 2048, 16 query and 2 KV heads at 128,
 * sliding window 2048, conv kernel 2 over groups of 16, block 8.
 *
 * The conv is the depthwise short convolution the drafter applies to each
 * sub-layer's input and output: for token t and channel c,
 *   out[t,c] = sum_{tap < min(kernel, block)} weight[tap,c] * x[t-tap,c]
 * with weight[tap,c] = base[side,tap,c] + dynamic[t][side,tap][c/group_size]
 * and x[-1] taken as zero (left padding). Layout of `dynamic` is
 * [row][side][tap][group].
 */
#ifndef DS4_QWEN4_DFLASH_CUH
#define DS4_QWEN4_DFLASH_CUH

#define QWEN4_DF_HEADS      16u
#define QWEN4_DF_KV_HEADS    2u
#define QWEN4_DF_HEAD       128u
#define QWEN4_DF_HIDDEN    2048u
#define QWEN4_DF_GROUP       16u
#define QWEN4_DF_BLOCK        8u
#define QWEN4_DF_WINDOW    2048u
#define QWEN4_DF_CAP       (QWEN4_DF_WINDOW + QWEN4_DF_BLOCK)
#define QWEN4_DF_KV        (QWEN4_DF_KV_HEADS * QWEN4_DF_HEAD)

__global__ void qwen4_df_conv_kernel(float *out, const float *x,
        const float *dyn, const float *base, uint32_t hidden, uint32_t groups,
        uint32_t group_size, uint32_t kernel, uint32_t stage, uint32_t rows) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t l = blockIdx.y;
    if (c >= hidden || l >= rows) { return; }
    const uint32_t g = c / group_size;
    const float *d = dyn + (uint64_t)l * 2u * kernel * groups +
                     (uint64_t)stage * kernel * groups;
    const float *b = base + (uint64_t)stage * kernel * hidden;
    float sum = 0.0f;
    for (uint32_t tap = 0; tap < kernel; tap++) {
        if (l < tap) { continue; }
        sum = fmaf(b[(uint64_t)tap * hidden + c] + d[(uint64_t)tap * groups + g],
                   x[(uint64_t)(l - tap) * hidden + c], sum);
    }
    out[(uint64_t)l * hidden + c] = sum;
}

extern "C" int ds4_gpu_qwen4_df_conv(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *dyn, const void *map,
        uint64_t size, uint64_t base, uint32_t stage, uint32_t rows) {
    constexpr uint32_t hidden = QWEN4_DF_HIDDEN;
    constexpr uint32_t groups = QWEN4_DF_HIDDEN / QWEN4_DF_GROUP;
    constexpr uint32_t kernel = 2u;
    const uint64_t count = (uint64_t)rows * hidden;
    const uint64_t kernel_bytes = 2u * kernel * hidden * sizeof(float);
    if (!map || base > size || kernel_bytes > size - base || !rows ||
        rows > QWEN4_DF_BLOCK || stage > 1u || !gvq_floats(out, count) ||
        !gvq_floats(x, count) || out->ptr == x->ptr ||
        !gvq_floats(dyn, (uint64_t)rows * 2u * kernel * groups)) {
        return 0;
    }
    const float *b = (const float *)cuda_model_range_ptr(map, base, kernel_bytes,
                                                        "Qwen4 DFlash2 conv kernel");
    if (!b) { return 0; }
    qwen4_df_conv_kernel<<<dim3((hidden + 255u) / 256u, rows), 256, 0,
                           ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, (const float *)dyn->ptr, b,
        hidden, groups, QWEN4_DF_GROUP, kernel, stage, rows);
    return cuda_ok(cudaGetLastError(), "Qwen4 DFlash2 conv");
}

/* One (KV head, block row) per CTA; the group's eight query heads attend
 * over ring keys [lo, pos], pos = start + r, lo clamped to the sliding window
 * and the first live row. Causal: a block row sees itself and earlier rows.
 * The ring is indexed by position modulo the capacity, as the target's
 * sliding layers do. */
__global__ void qwen4_df_attn_kernel(float *out, const float *q,
        const __half *kv, uint32_t first, uint32_t start, uint32_t rows) {
    constexpr uint32_t G = QWEN4_DF_HEADS / QWEN4_DF_KV_HEADS;
    constexpr uint32_t D = QWEN4_DF_HEAD;
    constexpr uint32_t WARPS = D / 32u;
    constexpr uint32_t L = D / 32u;
    constexpr uint32_t KV = QWEN4_DF_KV;
    __shared__ float sm_m[WARPS][G], sm_s[WARPS][G], sm_acc[WARPS][G][D];
    const uint32_t h = blockIdx.x, r = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    const uint32_t pos = start + r;
    uint32_t lo = pos >= QWEN4_DF_WINDOW - 1u ? pos - (QWEN4_DF_WINDOW - 1u) : 0u;
    if (lo < first) { lo = first; }
    const uint32_t hi = pos + 1u;
    const float scale = rsqrtf((float)D);
    float qv[G][L], acc[G][L], m[G], s[G];
    for (uint32_t g = 0; g < G; g++) {
        const float *qp = q + ((uint64_t)r * QWEN4_DF_HEADS + h * G + g) * D +
                          lane * L;
        for (uint32_t j = 0; j < L; j++) {
            qv[g][j] = qp[j] * scale;
            acc[g][j] = 0.0f;
        }
        m[g] = -INFINITY;
        s[g] = 0.0f;
    }
    for (uint32_t p = lo + warp; p < hi; p += WARPS) {
        const __half *row = kv + (uint64_t)(p % QWEN4_DF_CAP) * 2u * KV +
                            h * D + lane * L;
        float kf[L], vf[L];
        for (uint32_t j = 0; j < L; j++) {
            kf[j] = __half2float(row[j]);
            vf[j] = __half2float(row[KV + j]);
        }
        for (uint32_t g = 0; g < G; g++) {
            float dot = 0.0f;
            for (uint32_t j = 0; j < L; j++) {
                dot = fmaf(qv[g][j], kf[j], dot);
            }
            for (uint32_t o = 16; o; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
            }
            const float top = fmaxf(m[g], dot), corr = __expf(m[g] - top),
                        e = __expf(dot - top);
            s[g] = fmaf(s[g], corr, e);
            for (uint32_t j = 0; j < L; j++) {
                acc[g][j] = fmaf(acc[g][j], corr, e * vf[j]);
            }
            m[g] = top;
        }
    }
    for (uint32_t g = 0; g < G; g++) {
        if (!lane) {
            sm_m[warp][g] = m[g];
            sm_s[warp][g] = s[g];
        }
        for (uint32_t j = 0; j < L; j++) {
            sm_acc[warp][g][lane * L + j] = acc[g][j];
        }
    }
    __syncthreads();
    const uint32_t d = threadIdx.x;
    for (uint32_t g = 0; g < G; g++) {
        float top = -INFINITY, sum = 0.0f, value = 0.0f;
        for (uint32_t w = 0; w < WARPS; w++) { top = fmaxf(top, sm_m[w][g]); }
        for (uint32_t w = 0; w < WARPS; w++) {
            const float e = sm_s[w][g] > 0.0f ? __expf(sm_m[w][g] - top) : 0.0f;
            sum = fmaf(sm_s[w][g], e, sum);
            value = fmaf(sm_acc[w][g][d], e, value);
        }
        out[((uint64_t)r * QWEN4_DF_HEADS + h * G + g) * D + d] = value / sum;
    }
}

extern "C" int ds4_gpu_qwen4_df_attn(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *kv, uint32_t first,
        uint32_t start, uint32_t rows) {
    const uint64_t width = (uint64_t)rows * QWEN4_DF_HEADS * QWEN4_DF_HEAD;
    const uint64_t ring = (uint64_t)QWEN4_DF_CAP * 2u * QWEN4_DF_KV * sizeof(__half);
    if (!rows || rows > QWEN4_DF_BLOCK || first > start ||
        start < first || !gvq_floats(out, width) || !gvq_floats(q, width) ||
        !kv || kv->bytes < ring) {
        return 0;
    }
    qwen4_df_attn_kernel<<<dim3(QWEN4_DF_KV_HEADS, rows), QWEN4_DF_HEAD, 0,
                           ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)q->ptr, (const __half *)kv->ptr,
        first, start, rows);
    return cuda_ok(cudaGetLastError(), "Qwen4 DFlash2 attention");
}

#endif
