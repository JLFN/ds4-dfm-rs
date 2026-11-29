/* Probe for Gemma's dense-down Q8_0 matmul: is the 4-token tile the limit?
 *
 * Copies matmul_q8_0_preq_batch_warp8_tok_kernel (ds4_cuda.cu:9349) with TOK
 * as a parameter and times TOK = 4, 8, 16, 32 at the artifact's shape
 * (out 2,816, K 2,112, 2,048 tokens) on one idle GPU. The 4070 SUPER profile
 * of 2026-11-29 spent 12.33 ms per launch in the TOK=4 kernel, 40.4% of the
 * 8K prefill, so the TOK=4 line here is the fidelity check: within a few
 * percent of 12.33 ms means the probe reproduces the production cost.
 *
 * The weight matrix is 6,318,848 bytes and stays in L2 across the token
 * groups of one launch. A larger TOK removes repeated weight loads but not
 * the dp4a instructions, so the TOK curve separates load-bound from
 * instruction-bound. Every variant accumulates in the same block order, so
 * the outputs are bit-identical; the probe checks that too.
 *
 * Build: make tools/gemma4_q8_down_probe
 * Run:   ./tools/gemma4_q8_down_probe
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

enum : uint32_t {
    OUT_DIM = 2816,
    IN_DIM = 2112,
    Q8_BLOCK = 32,
    Q8_BYTES = 34,
    BLOCKS = (IN_DIM + Q8_BLOCK - 1) / Q8_BLOCK,
    TOKENS = 2048,
    ROWS_PER_BLOCK = 16,
    THREADS = 256,
};

/* int8 helpers, copied from ds4_cuda.cu:8613 and its two loads. */
__device__ __forceinline__ static int32_t load_i8x4_i32_unaligned(const int8_t *p) {
    const uint8_t *u = (const uint8_t *)p;
    return (int32_t)((uint32_t)u[0] |
                     ((uint32_t)u[1] << 8) |
                     ((uint32_t)u[2] << 16) |
                     ((uint32_t)u[3] << 24));
}

__device__ __forceinline__ static int32_t load_i8x4_i32_aligned(const int8_t *p) {
    return *(const int32_t *)p;
}

__device__ __forceinline__ static int32_t dot_i8x32_dp4a(const int8_t *a, const int8_t *b) {
    int32_t dot = 0;
#pragma unroll
    for (uint32_t i = 0; i < 32u; i += 4u) {
        dot = __dp4a(load_i8x4_i32_unaligned(a + i), load_i8x4_i32_aligned(b + i), dot);
    }
    return dot;
}

/* ds4_cuda.cu:8622, kept with its runtime n and use_dp4a so the probe can
 * measure what the production call shape costs against a specialized one. */
__device__ __forceinline__ static int32_t dot_i8_block(const int8_t *a, const int8_t *b,
                                                       uint64_t n, int use_dp4a) {
    if (use_dp4a && n == 32u) return dot_i8x32_dp4a(a, b);
    int32_t dot = 0;
    for (uint64_t i = 0; i < n; i++) dot += (int32_t)a[i] * (int32_t)b[i];
    return dot;
}

/* ds4_cuda.cu:9349, unchanged except the token-tile width and whether the
 * dot keeps the production call shape (GENERIC) or specializes n == 32. */
template <uint32_t TOK, bool GENERIC>
__global__ static void q8_down_tok_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t out_stride,
        uint64_t n_tok,
        uint64_t blocks,
        int use_dp4a) {
    constexpr uint32_t group_width = 16u;
    const uint64_t row = (uint64_t)blockIdx.x * (THREADS / group_width) +
                         threadIdx.x / group_width;
    const uint64_t tok0 = (uint64_t)blockIdx.y * TOK;
    const uint32_t lane = threadIdx.x & (group_width - 1u);
    if (row >= out_dim || tok0 >= n_tok) return;

    const unsigned char *wr = w + row * blocks * Q8_BYTES;
    float acc[TOK], acc_hi[TOK];
#pragma unroll
    for (uint32_t j = 0; j < TOK; j++) { acc[j] = 0.0f; acc_hi[j] = 0.0f; }
    for (uint64_t b = lane; b < blocks; b += group_width) {
        const uint64_t i0 = b * Q8_BLOCK;
        const uint64_t bn = in_dim - i0 < Q8_BLOCK ? in_dim - i0 : Q8_BLOCK;
        const __half *scale_h = (const __half *)(wr + b * Q8_BYTES);
        const int8_t *qs = (const int8_t *)(wr + b * Q8_BYTES + 2);
        const float ws = __half2float(*scale_h);
#pragma unroll
        for (uint32_t j = 0; j < TOK; j++) {
            if (tok0 + j >= n_tok) break;
            const int8_t *xqb = xq + (tok0 + j) * blocks * Q8_BLOCK + b * Q8_BLOCK;
            const int dot = GENERIC ? dot_i8_block(qs, xqb, bn, use_dp4a)
                                    : dot_i8x32_dp4a(qs, xqb);
            const float term = ws * xscale[(tok0 + j) * blocks + b] * (float)dot;
            if (b < group_width) acc[j] += term;
            else acc_hi[j] += term;
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < TOK; j++) {
        if (tok0 + j >= n_tok) break;
        float v = acc[j] + acc_hi[j];
        for (uint32_t offset = group_width / 2u; offset > 0u; offset >>= 1u) {
            v += __shfl_down_sync(0xffffffffu, v, offset, group_width);
        }
        if (lane == 0) out[(tok0 + j) * out_stride + row] = v;
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <uint32_t TOK, bool GENERIC>
static double run_variant(const unsigned char *w, const int8_t *xq, const float *xs,
                          float *out, float *ref, bool check) {
    const dim3 grid(OUT_DIM / ROWS_PER_BLOCK, (TOKENS + TOK - 1) / TOK, 1);
    q8_down_tok_kernel<TOK, GENERIC><<<grid, THREADS>>>(out, w, xq, xs, IN_DIM, OUT_DIM,
                                                       OUT_DIM, TOKENS, BLOCKS, 1);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<double> samples;
    for (int i = 0; i < 7; i++) {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        q8_down_tok_kernel<TOK, GENERIC><<<grid, THREADS>>>(out, w, xq, xs, IN_DIM, OUT_DIM,
                                                           OUT_DIM, TOKENS, BLOCKS, 1);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms);
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
    }

    if (check) {
        std::vector<float> got((size_t)TOKENS * OUT_DIM), want((size_t)TOKENS * OUT_DIM);
        CK(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(want.data(), ref, want.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0;
        for (size_t i = 0; i < got.size(); i++) {
            worst = std::max(worst, (double)std::abs(got[i] - want[i]));
        }
        printf("  TOK %2u%s vs production: max abs diff %.3g\n", TOK,
               GENERIC ? " generic" : "", worst);
    }
    return median(samples);
}

int main(void) {
    int dev = 0;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    int clock_khz = 0;
    CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
    printf("device %s, %d SMs, %.0f MHz clock, %d MB L2\n", prop.name, prop.multiProcessorCount,
           clock_khz / 1000.0, prop.l2CacheSize / (1024 * 1024));

    const size_t w_bytes = (size_t)OUT_DIM * BLOCKS * Q8_BYTES;
    const size_t xq_bytes = (size_t)TOKENS * BLOCKS * Q8_BLOCK;
    const size_t xs_bytes = (size_t)TOKENS * BLOCKS * sizeof(float);

    std::vector<unsigned char> hw(w_bytes);
    std::vector<int8_t> hxq(xq_bytes);
    std::vector<float> hxs(TOKENS * BLOCKS);
    for (size_t row = 0; row < OUT_DIM; row++) {
        for (size_t b = 0; b < BLOCKS; b++) {
            unsigned char *blk = &hw[(row * BLOCKS + b) * Q8_BYTES];
            const __half scale = __float2half(0.01f);
            blk[0] = ((const unsigned char *)&scale)[0];
            blk[1] = ((const unsigned char *)&scale)[1];
            for (size_t i = 0; i < Q8_BLOCK; i++) {
                blk[2 + i] = (unsigned char)(int8_t)((int)((row * 7 + b * 13 + i * 29) % 255) - 127);
            }
        }
    }
    for (size_t i = 0; i < hxq.size(); i++) {
        hxq[i] = (int8_t)((int)((i * 17 + 5) % 255) - 127);
    }
    for (size_t t = 0; t < TOKENS; t++) {
        for (size_t b = 0; b < BLOCKS; b++) {
            hxs[t * BLOCKS + b] = 0.5f + (float)(b % 7) * 0.01f;
        }
    }

    unsigned char *w = nullptr;
    int8_t *xq = nullptr;
    float *xs = nullptr, *out = nullptr, *ref = nullptr;
    CK(cudaMalloc(&w, w_bytes));
    CK(cudaMalloc(&xq, xq_bytes));
    CK(cudaMalloc(&xs, xs_bytes));
    CK(cudaMalloc(&out, (size_t)TOKENS * OUT_DIM * sizeof(float)));
    CK(cudaMalloc(&ref, (size_t)TOKENS * OUT_DIM * sizeof(float)));
    CK(cudaMemcpy(w, hw.data(), w_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xq, hxq.data(), xq_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xs, hxs.data(), xs_bytes, cudaMemcpyHostToDevice));

    /* Reference: the production call shape (runtime n and use_dp4a). */
    const dim3 grid4(OUT_DIM / ROWS_PER_BLOCK, (TOKENS + 3) / 4, 1);
    q8_down_tok_kernel<4, true><<<grid4, THREADS>>>(ref, w, xq, xs, IN_DIM, OUT_DIM, OUT_DIM,
                                                    TOKENS, BLOCKS, 1);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    const double flops = 2.0 * OUT_DIM * IN_DIM * TOKENS;
    const double dp4a = (double)OUT_DIM * BLOCKS * 8.0 * TOKENS;
    printf("%.3f GFLOP, %.3f G dp4a, weight matrix %.2f MB (L2 resident), %u tokens\n",
           flops / 1e9, dp4a / 1e9, w_bytes / 1048576.0, (unsigned)TOKENS);

    double prod_ms = run_variant<4, true>(w, xq, xs, out, ref, false);
    const double reads4 = (double)OUT_DIM * BLOCKS * Q8_BYTES * (TOKENS / 4);
    printf("TOK  4 production shape: %7.2f ms  %6.2f TFLOP/s  %7.0f GB/s logical\n",
           prod_ms, flops / (prod_ms * 1e-3) / 1e12, reads4 / (prod_ms * 1e-3) / 1e9);

    double ms4 = run_variant<4, false>(w, xq, xs, out, ref, true);
    printf("TOK  4 specialized:     %7.2f ms  %6.2f TFLOP/s  %.2fx vs production\n",
           ms4, flops / (ms4 * 1e-3) / 1e12, prod_ms / ms4);

    double ms8 = run_variant<8, false>(w, xq, xs, out, ref, true);
    printf("TOK  8 specialized:     %7.2f ms  %6.2f TFLOP/s  %.2fx vs production\n",
           ms8, flops / (ms8 * 1e-3) / 1e12, prod_ms / ms8);

    double ms32 = run_variant<32, false>(w, xq, xs, out, ref, true);
    printf("TOK 32 specialized:     %7.2f ms  %6.2f TFLOP/s  %.2fx vs production\n",
           ms32, flops / (ms32 * 1e-3) / 1e12, prod_ms / ms32);

    CK(cudaFree(w));
    CK(cudaFree(xq));
    CK(cudaFree(xs));
    CK(cudaFree(out));
    CK(cudaFree(ref));
    return 0;
}
