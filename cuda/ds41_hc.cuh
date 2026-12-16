/* ds41_hc.cuh — DeepSeek V4.1 (ds41) hyper-connection (mHC) family, ported from
 * the C engine at /data/YoungAi (commit 3946dbc), file
 * src/cuda/cuda_v41_hc.inc.cu (mix -> sinkhorn split -> hc_pre -> hc_post).
 *
 * The official model.py hc_mixes / hc_split_sinkhorn / hc_pre / hc_post are
 * the ground truth; f32 compute with explicit bf16 rounding at the official
 * bf16 module boundaries.  The fused variants (mix's three launches folded
 * into the GEMV, split+pre+norm folded into one) are the engine's measured
 * mega-mHC first cut — their accumulation shapes are copied verbatim from the
 * unfused kernels, which is why the engine gates them by NLL/top-1 where a
 * thread count changed and by byte-compare where it did not.
 *
 * Port notes: launches on ds4_current_stream() (the engine's g_cur_stream);
 * the fallback of the mix entry needs the dense f32 GEMV (ds41_dense.cuh),
 * which is included before this file. */
#pragma once

/* ---- hc_mix: rsqrt(mean(flat^2)+eps) per row, multiplied onto the GEMM
 * result (cuda_v41_hc.inc.cu:12-22) ---- */
__global__ static void v41_row_rsqrt_kernel(float *inv, const float *x, uint32_t dim, float eps) {
    const uint32_t r = blockIdx.x; const float *xr = x + (uint64_t)r * dim;
    float s = 0.f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i] * xr[i];
    __shared__ float sh[256]; sh[threadIdx.x] = s; __syncthreads();
    for (uint32_t k = blockDim.x / 2; k > 0; k >>= 1) { if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k]; __syncthreads(); }
    if (threadIdx.x == 0) inv[r] = rsqrtf(sh[0] / (float)dim + eps);
}
__global__ static void v41_scale_rows_kernel(float *y, const float *inv, uint32_t cols, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= inv[i / cols];
}

/* ---- the fused mix (cuda_v41_hc.inc.cu:38-148) ----
 * Three launches folded into one: the row rsqrt (its grid was n_tok = one
 * block at decode, 1.1 ms/step of pure latency), the f32 GEMV (24 rows) and
 * the scale_rows pass.  V41_HC_MIX_SPLIT blocks per row share the 32 K
 * segments; the last-arriving block sums part[] in segment order (atomic
 * counter + threadfence) and folds the scale multiply in.  The rms preamble
 * and the segment dot keep the unfused kernels' accumulation shapes exactly,
 * so the output is bit-identical to the three-launch form. */
#define V41_HC_MIX_SPLIT 2u
__global__ static void v41_hc_mix_fused_kernel(float *mix, float *part, uint32_t *ctr, const float *w, const float *hc,
                                               uint32_t dim, uint32_t out_dim, float eps, uint32_t ksplit, uint32_t nsplit, uint32_t n_tok) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x / nsplit, sp = blockIdx.x % nsplit, kper = ksplit / nsplit;
    __shared__ float sh[1024];
    __shared__ uint32_t s_last;
    /* Weights first, rms preamble second (2026-09-23): W has no dependency on
     * the preamble, and issuing it up front hides DRAM latency behind the
     * tree reduction.  Bit-identical: every item is the same float4 dot in
     * ascending c, just fetched earlier. */
    constexpr uint32_t PF = 5u;
    const uint32_t kpart = sp * kper + warp;
    const bool act = r < out_dim && warp < kper;
    const float *wr = w + (uint64_t)r * dim;
    const uint32_t c0 = kpart * 128u + lane * 4u, cst = ksplit * 128u;
    float4 wpre[PF];
    #pragma unroll
    for (uint32_t i = 0; i < PF; i++) {
        wpre[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (act && c0 + i * cst < dim) wpre[i] = *(const float4 *)(wr + c0 + i * cst);
    }
    v41_pdl_wait();   /* PDL: W (constants) already in flight; wait for the upstream hc here */
    for (uint32_t t = 0; t < n_tok; t++) {   /* tokens in ascending order; the body below is the single-token form */
    const float *x = hc + (uint64_t)t * dim;
    /* (1) the rms preamble, shape verbatim from v41_row_rsqrt_kernel; reads
     * batched 10 at a time (same accumulation order, bit-identical). */
    {
        float s = 0.f;
        for (uint32_t i0 = threadIdx.x; i0 < dim; i0 += 10u * blockDim.x) {
            float xv[10];
            #pragma unroll
            for (uint32_t j = 0; j < 10u; j++) { const uint32_t i = i0 + j * blockDim.x; xv[j] = i < dim ? x[i] : 0.f; }
            #pragma unroll
            for (uint32_t j = 0; j < 10u; j++) if (i0 + j * blockDim.x < dim) s += xv[j] * xv[j];
        }
        sh[threadIdx.x] = s; __syncthreads();
        /* The tree tail moves into warp 0 (2026-10-07): the last six levels
         * keep adding sh[i] + sh[i+k] in the same left-right order, without
         * the block-wide barrier per level (11 -> 6 barriers/token). */
        for (uint32_t k = blockDim.x / 2; k > 32u; k >>= 1) { if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k]; __syncthreads(); }
        if (threadIdx.x < 32u) {
            float v = sh[threadIdx.x] + sh[threadIdx.x + 32u];              /* k=32 */
            #pragma unroll
            for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);   /* k=16..1 */
            if (threadIdx.x == 0) sh[0] = v;
        }
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / (float)dim + eps);
    /* (2) the GEMV ksplit branch, this block's kpart range only */
    float acc = 0.f;
    if (act) {
        #pragma unroll
        for (uint32_t i = 0; i < PF; i++) {
            const uint32_t c = c0 + i * cst;
            if (c < dim) {
                const float4 wv = wpre[i];
                const float4 xv = *(const float4 *)(x + c);
                acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        for (uint32_t c = c0 + PF * cst; c < dim; c += cst) {
            const float4 wv = *(const float4 *)(wr + c);
            const float4 xv = *(const float4 *)(x + c);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) part[((uint64_t)t * out_dim + r) * ksplit + kpart] = acc;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = (atomicAdd(&ctr[(uint64_t)t * out_dim + r], 1u) == nsplit - 1u) ? 1u : 0u;
    __syncthreads();
    if (s_last && threadIdx.x == 0 && r < out_dim) {   /* last block: sum 32 segments in order, fold the scale, reset */
        __threadfence();
        const float *pr = part + ((uint64_t)t * out_dim + r) * ksplit;
        float v = 0.f;
        for (uint32_t k = 0; k < ksplit; k++) v += __ldcg(pr + k);   /* bypass L1 for other blocks' segments */
        mix[(uint64_t)t * out_dim + r] = v * inv;   /* (3) the retired scale_rows pass is this multiply */
        ctr[(uint64_t)t * out_dim + r] = 0u;
    }
    }
}
template <uint32_t NT>
__global__ static void v41_hc_mix_fused_nt_kernel(float *mix, float *part, uint32_t *ctr, const float *w, const float *hc,
                                                  uint32_t dim, uint32_t out_dim, float eps, uint32_t ksplit, uint32_t nsplit) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x / nsplit, sp = blockIdx.x % nsplit, kper = ksplit / nsplit;
    __shared__ float sh[1024];
    __shared__ float inv[NT];
    __shared__ uint32_t s_last;
    constexpr uint32_t PF = 5u;
    const uint32_t kpart = sp * kper + warp;
    const bool act = r < out_dim && warp < kper;
    const float *wr = w + (uint64_t)r * dim;
    const uint32_t c0 = kpart * 128u + lane * 4u, cst = ksplit * 128u;
    float4 wpre[PF];
    #pragma unroll
    for (uint32_t i = 0; i < PF; i++) {
        wpre[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (act && c0 + i * cst < dim) wpre[i] = __ldcs((const float4 *)(wr + c0 + i * cst));
    }
    v41_pdl_wait();
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        const float *x = hc + (uint64_t)t * dim;
        float s = 0.f;
        for (uint32_t i0 = threadIdx.x; i0 < dim; i0 += 10u * blockDim.x) {
            float xv[10];
            #pragma unroll
            for (uint32_t j = 0; j < 10u; j++) { const uint32_t i = i0 + j * blockDim.x; xv[j] = i < dim ? x[i] : 0.f; }
            #pragma unroll
            for (uint32_t j = 0; j < 10u; j++) if (i0 + j * blockDim.x < dim) s += xv[j] * xv[j];
        }
        sh[threadIdx.x] = s; __syncthreads();
        for (uint32_t k = blockDim.x / 2; k > 32u; k >>= 1) { if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k]; __syncthreads(); }
        if (threadIdx.x < 32u) {
            float v = sh[threadIdx.x] + sh[threadIdx.x + 32u];
            #pragma unroll
            for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
            if (threadIdx.x == 0) inv[t] = rsqrtf(v / (float)dim + eps);
        }
        __syncthreads();
    }
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.f;
    if (act) {
        #pragma unroll
        for (uint32_t i = 0; i < PF; i++) {
            const uint32_t c = c0 + i * cst;
            if (c < dim) {
                const float4 wv = wpre[i];
                #pragma unroll
                for (uint32_t t = 0; t < NT; t++) {
                    const float4 xv = *(const float4 *)(hc + (uint64_t)t * dim + c);
                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
        for (uint32_t c = c0 + PF * cst; c < dim; c += cst) {
            const float4 wv = __ldcs((const float4 *)(wr + c));
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) {
                const float4 xv = *(const float4 *)(hc + (uint64_t)t * dim + c);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) part[((uint64_t)t * out_dim + r) * ksplit + kpart] = a;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = (atomicAdd(&ctr[r], 1u) == nsplit - 1u) ? 1u : 0u;
    __syncthreads();
    if (s_last && warp == 0 && lane < NT && r < out_dim) {
        __threadfence();
        const float *pr = part + ((uint64_t)lane * out_dim + r) * ksplit;
        float v = 0.f;
        for (uint32_t k = 0; k < ksplit; k++) v += __ldcg(pr + k);
        mix[(uint64_t)lane * out_dim + r] = v * inv[lane];
        if (lane == 0) ctr[r] = 0u;
    }
}

static v41_scratch g_v41_hc_part, g_v41_hc_ctr;

static bool v41_hc_env_off(const char *name) {
    const char *env = getenv(name);
    return env && !strcmp(env, "0");
}

template<typename HcT>
__device__ __forceinline__ static float v41_hc_load(const HcT *p, uint64_t idx) {
    if constexpr (sizeof(HcT) == 2u) return __bfloat162float(p[idx]);
    else return (float)p[idx];
}

template<uint32_t BT, typename HcT>
__global__ static void v41_hc_dots_kernel(float * __restrict__ mix, const float * __restrict__ w,
                                          const HcT * __restrict__ hc, uint32_t dim, float eps, uint32_t n_tok) {
    const uint32_t gid = threadIdx.x >> 6;
    const uint32_t d4 = threadIdx.x & 63u;
    const uint32_t w2 = (threadIdx.x >> 5) & 1u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t = blockIdx.x * BT + gid;
    const HcT * __restrict__ xt = (t < n_tok) ? (hc + (uint64_t)t * dim) : NULL;
    __shared__ float4 sw4[24][64];
    __shared__ float sred[BT][2][25];
    float ss = 0.f;
    float acc[24];
    #pragma unroll
    for (uint32_t m = 0; m < 24u; m++) acc[m] = 0.f;
    const uint32_t n_slices = dim >> 8;
    for (uint32_t sl = 0; sl < n_slices; sl++) {
        const uint32_t col4 = sl * 64u;
        for (uint32_t idx = threadIdx.x; idx < 24u * 64u; idx += blockDim.x) {
            const uint32_t m = idx >> 6, c = idx & 63u;
            sw4[m][c] = ((const float4 *)(w + (uint64_t)m * dim))[col4 + c];
        }
        __syncthreads();
        if (xt) {
            float4 xv;
            if constexpr (sizeof(HcT) == 2u) {
                const uint2 raw = ((const uint2 *)xt)[col4 + d4];
                __nv_bfloat162 b0, b1;
                memcpy(&b0, &raw.x, 4); memcpy(&b1, &raw.y, 4);
                const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                xv = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                xv = ((const float4 *)xt)[col4 + d4];
            }
            ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            #pragma unroll
            for (uint32_t m = 0; m < 24u; m++) {
                const float4 wm = sw4[m][d4];
                acc[m] += wm.x * xv.x + wm.y * xv.y + wm.z * xv.z + wm.w * xv.w;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0u) sred[gid][w2][24] = ss;
    #pragma unroll
    for (uint32_t m = 0; m < 24u; m++) {
        float vm = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) vm += __shfl_xor_sync(0xffffffffu, vm, off);
        if (lane == 0u) sred[gid][w2][m] = vm;
    }
    __syncthreads();
    if (t < n_tok && d4 < 24u) {
        const float ss_tot = sred[gid][0][24] + sred[gid][1][24];
        const float inv = rsqrtf(ss_tot / (float)dim + eps);
        mix[(uint64_t)t * 24u + d4] = (sred[gid][0][d4] + sred[gid][1][d4]) * inv;
    }
}

extern "C" int ds4_gpu_v41_hc_mix_bf16_tensor(ds4_gpu_tensor *mix, const ds4_gpu_tensor *hc, const void *model_map, uint64_t model_size,
                                              uint64_t fn_offset, uint32_t n_embd, uint32_t n_hc, uint32_t n_tok, float eps) {
    const uint32_t dim = n_embd * n_hc, mix_hc = 2u * n_hc + n_hc * n_hc;
    if (!mix || !hc || dim != 20480u || mix_hc != 24u ||
        hc->bytes < (uint64_t)n_tok * dim * 2u || mix->bytes < (uint64_t)n_tok * mix_hc * 4u) return 0;
    const uint64_t wbytes = (uint64_t)dim * mix_hc * 4u;
    if (fn_offset > model_size || wbytes > model_size - fn_offset) return 0;
    const float *W = (const float *)cuda_model_range_ptr(model_map, fn_offset, wbytes, "v41 hc fn");
    if (!W || (((uintptr_t)W & 15u) != 0u) || (((uintptr_t)hc->ptr & 7u) != 0u)) return 0;
    if (n_tok >= 64u) {
        v41_hc_dots_kernel<4u, __nv_bfloat16><<<(n_tok + 3u) / 4u, 256, 0, ds4_current_stream()>>>(
            (float *)mix->ptr, W, (const __nv_bfloat16 *)hc->ptr, dim, eps, n_tok);
    } else {
        v41_hc_dots_kernel<1u, __nv_bfloat16><<<n_tok, 64, 0, ds4_current_stream()>>>(
            (float *)mix->ptr, W, (const __nv_bfloat16 *)hc->ptr, dim, eps, n_tok);
    }
    return cuda_ok(cudaGetLastError(), "v41 hc mix bf16");
}

extern "C" int ds4_gpu_v41_hc_mix_tensor(ds4_gpu_tensor *mix, const ds4_gpu_tensor *hc, const void *model_map, uint64_t model_size,
                                         uint64_t fn_offset, uint32_t n_embd, uint32_t n_hc, uint32_t n_tok, float eps) {
    const uint32_t dim = n_embd * n_hc, mix_hc = 2u * n_hc + n_hc * n_hc;
    if (!mix || !hc || hc->bytes < (uint64_t)n_tok * dim * 4 || mix->bytes < (uint64_t)n_tok * mix_hc * 4) return 0;
    /* The fused kernel only takes the shape whose GEMV would pick ksplit=8,
     * one row per block — the live 24 x 20480.  Any other shape (other hc
     * widths, prefill batches) walks the original three-launch path so an
     * accumulation order cannot silently change. */
    const uint64_t wbytes = (uint64_t)dim * mix_hc * 4;
    const uint32_t nseg = dim / 128u;
    if (n_tok <= V41_GEMV_MAX_TOK && (dim % 128u) == 0u && mix_hc * 8u < 32768u && nseg >= 32u &&
        fn_offset <= model_size && wbytes <= model_size - fn_offset) {
        const float *W = (const float *)cuda_model_range_ptr(model_map, fn_offset, wbytes, "v41 hc fn");
        if (W) {
            /* 1024 threads = 32 warps (the ncu account in the kernel header):
             * ksplit must equal the warp count, and the K segment unit is 128
             * elements, so dim >= 32*128 = 4096 (20480 live). */
            const uint64_t npart = (uint64_t)n_tok * mix_hc;
            const int fresh = g_v41_hc_ctr.cap < npart * 4;
            float *part = (float *)v41_grow(&g_v41_hc_part, npart * 32u * 4, "v41 hc mix part");
            uint32_t *ctr = (uint32_t *)v41_grow(&g_v41_hc_ctr, npart * 4, "v41 hc mix ctr");
            if (!part || !ctr) return 0;
            if (fresh && !cuda_ok(cudaMemsetAsync(ctr, 0, (size_t)npart * 4, ds4_current_stream()), "v41 hc mix ctr zero")) return 0;
            static int hcmix_nt_off = -1;
            if (hcmix_nt_off < 0) hcmix_nt_off = v41_hc_env_off("DS4_DS41_HC_MIX_NT");
            if (!hcmix_nt_off && n_tok >= 2u && (((uintptr_t)W | (uintptr_t)hc->ptr) & 15u) == 0u) {
                #define V41_HCMIX_NT(NT) do { \
                    v41_pdl_register((const void *)v41_hc_mix_fused_nt_kernel<NT>); \
                    v41_hc_mix_fused_nt_kernel<NT><<<mix_hc * V41_HC_MIX_SPLIT, 1024, 0, ds4_current_stream()>>>( \
                        (float *)mix->ptr, part, ctr, W, (const float *)hc->ptr, dim, mix_hc, eps, 32u, V41_HC_MIX_SPLIT); \
                } while (0)
                switch (n_tok) {
                    case 2: V41_HCMIX_NT(2u); break; case 3: V41_HCMIX_NT(3u); break;
                    case 4: V41_HCMIX_NT(4u); break; case 5: V41_HCMIX_NT(5u); break;
                    case 6: V41_HCMIX_NT(6u); break; case 7: V41_HCMIX_NT(7u); break;
                    default: V41_HCMIX_NT(8u); break;
                }
                #undef V41_HCMIX_NT
                return cuda_ok(cudaGetLastError(), "v41 hc mix fused nt");
            }
            v41_pdl_register((const void *)v41_hc_mix_fused_kernel);   /* waits before touching hc/part/ctr */
            v41_hc_mix_fused_kernel<<<mix_hc * V41_HC_MIX_SPLIT, 1024, 0, ds4_current_stream()>>>(
                (float *)mix->ptr, part, ctr, W, (const float *)hc->ptr, dim, mix_hc, eps, 32u, V41_HC_MIX_SPLIT, n_tok);
            return cuda_ok(cudaGetLastError(), "v41 hc mix fused");
        }
    }
    static int dots_off = -1;
    if (dots_off < 0) dots_off = v41_hc_env_off("DS4_DS41_HC_DOTS");
    if (!dots_off && dim == 20480u && mix_hc == 24u &&
        fn_offset <= model_size && wbytes <= model_size - fn_offset) {
        const float *W = (const float *)cuda_model_range_ptr(model_map, fn_offset, wbytes, "v41 hc fn");
        if (W && ((((uintptr_t)W | (uintptr_t)hc->ptr) & 15u) == 0u)) {
            if (n_tok >= 64u) {
                v41_hc_dots_kernel<4u, float><<<(n_tok + 3u) / 4u, 256, 0, ds4_current_stream()>>>(
                    (float *)mix->ptr, W, (const float *)hc->ptr, dim, eps, n_tok);
            } else {
                v41_hc_dots_kernel<1u, float><<<n_tok, 64, 0, ds4_current_stream()>>>(
                    (float *)mix->ptr, W, (const float *)hc->ptr, dim, eps, n_tok);
            }
            return cuda_ok(cudaGetLastError(), "v41 hc mix dots");
        }
    }
    static v41_scratch g_v41_hc_inv;
    float *inv = (float *)v41_grow(&g_v41_hc_inv, (uint64_t)n_tok * 4, "v41 hc inv");
    if (!inv) return 0;
    v41_row_rsqrt_kernel<<<n_tok, 256, 0, ds4_current_stream()>>>(inv, (const float *)hc->ptr, dim, eps);
    if (!cuda_ok(cudaGetLastError(), "v41 hc rsqrt")) return 0;
    if (!ds4_gpu_v41_matmul_f32_tensor(mix, model_map, model_size, fn_offset, dim, mix_hc, hc, n_tok)) return 0;
    const uint64_t n = (uint64_t)n_tok * mix_hc;
    v41_scale_rows_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ds4_current_stream()>>>((float *)mix->ptr, inv, mix_hc, n);
    return cuda_ok(cudaGetLastError(), "v41 hc mix scale");
}

/* ---- sinkhorn split (cuda_v41_hc.inc.cu:188-230): one block per row ---- */
__global__ static void v41_hc_split_kernel(float *pre, float *post, float *comb, const float *mix, const float *scale,
                                           const float *base, uint32_t hc, uint32_t iters, float eps) {
    const uint32_t n = blockIdx.x, mix_hc = 2u * hc + hc * hc;
    const float *m = mix + (uint64_t)n * mix_hc;
    __shared__ float c[64];
    if (threadIdx.x < hc) {
        pre[n * hc + threadIdx.x] = 1.f / (1.f + expf(-(m[threadIdx.x] * scale[0] + base[threadIdx.x]))) + eps;
        post[n * hc + threadIdx.x] = 2.f / (1.f + expf(-(m[hc + threadIdx.x] * scale[1] + base[hc + threadIdx.x])));
    }
    if (threadIdx.x < hc * hc) c[threadIdx.x] = m[2u * hc + threadIdx.x] * scale[2] + base[2u * hc + threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) {   /* the 4x4 sinkhorn runs serially in the reference's order */
        for (uint32_t j = 0; j < hc; j++) {            /* softmax(-1) + eps */
            float mx = -INFINITY; for (uint32_t k = 0; k < hc; k++) mx = fmaxf(mx, c[j * hc + k]);
            float s = 0.f; for (uint32_t k = 0; k < hc; k++) { c[j * hc + k] = expf(c[j * hc + k] - mx); s += c[j * hc + k]; }
            for (uint32_t k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / s + eps;
        }
        for (uint32_t k = 0; k < hc; k++) {            /* / (sum(-2) + eps) */
            float s = 0.f; for (uint32_t j = 0; j < hc; j++) s += c[j * hc + k];
            for (uint32_t j = 0; j < hc; j++) c[j * hc + k] /= (s + eps);
        }
        for (uint32_t it = 1; it < iters; it++) {
            for (uint32_t j = 0; j < hc; j++) { float s = 0.f; for (uint32_t k = 0; k < hc; k++) s += c[j * hc + k]; for (uint32_t k = 0; k < hc; k++) c[j * hc + k] /= (s + eps); }
            for (uint32_t k = 0; k < hc; k++) { float s = 0.f; for (uint32_t j = 0; j < hc; j++) s += c[j * hc + k]; for (uint32_t j = 0; j < hc; j++) c[j * hc + k] /= (s + eps); }
        }
    }
    __syncthreads();
    if (threadIdx.x < hc * hc) comb[(uint64_t)n * hc * hc + threadIdx.x] = c[threadIdx.x];
}
extern "C" int ds4_gpu_v41_hc_split_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *post, ds4_gpu_tensor *comb,
                                           const ds4_gpu_tensor *mix, const void *model_map, uint64_t model_size,
                                           uint64_t scale_offset, uint64_t base_offset, uint32_t n_hc, uint32_t iters,
                                           float eps, uint32_t n_tok) {
    if (!pre || !post || !comb || !mix || n_hc > 8u) return 0;
    const uint32_t mix_hc = 2u * n_hc + n_hc * n_hc;
    const float *sc = (const float *)cuda_model_range_ptr(model_map, scale_offset, 12, "v41 hc scale");
    const float *bs = (const float *)cuda_model_range_ptr(model_map, base_offset, (uint64_t)mix_hc * 4, "v41 hc base");
    if (!sc || !bs) return 0;
    v41_hc_split_kernel<<<n_tok, 64, 0, ds4_current_stream()>>>((float *)pre->ptr, (float *)post->ptr, (float *)comb->ptr,
                                                                 (const float *)mix->ptr, sc, bs, n_hc, iters, eps);
    return cuda_ok(cudaGetLastError(), "v41 hc split");
}

/* ---- hc_pre (cuda_v41_hc.inc.cu:233-245) ---- */
template<typename HcT>
__global__ static void v41_hc_pre_kernel(float *out, const HcT *hc, const float *pre, uint32_t n_embd, uint32_t n_hc) {
    const uint32_t n = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float s = 0.f;
    for (uint32_t c = 0; c < n_hc; c++) s += pre[n * n_hc + c] * v41_hc_load(hc, ((uint64_t)n * n_hc + c) * n_embd + d);
    out[(uint64_t)n * n_embd + d] = v41_bf16r(s);
}
extern "C" int ds4_gpu_v41_hc_pre_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *hc, const ds4_gpu_tensor *pre,
                                         uint32_t n_embd, uint32_t n_hc, uint32_t n_tok) {
    if (!out || !hc || !pre) return 0;
    v41_hc_pre_kernel<float><<<dim3((n_embd + 255) / 256, n_tok), 256, 0, ds4_current_stream()>>>((float *)out->ptr, (const float *)hc->ptr, (const float *)pre->ptr, n_embd, n_hc);
    return cuda_ok(cudaGetLastError(), "v41 hc pre");
}
extern "C" int ds4_gpu_v41_hc_pre_bf16_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *hc, const ds4_gpu_tensor *pre,
                                              uint32_t n_embd, uint32_t n_hc, uint32_t n_tok) {
    if (!out || !hc || !pre) return 0;
    v41_hc_pre_kernel<__nv_bfloat16><<<dim3((n_embd + 255) / 256, n_tok), 256, 0, ds4_current_stream()>>>((float *)out->ptr, (const __nv_bfloat16 *)hc->ptr, (const float *)pre->ptr, n_embd, n_hc);
    return cuda_ok(cudaGetLastError(), "v41 hc pre bf16");
}

/* ---- the fused split + hc_pre + rms_norm (cuda_v41_hc.inc.cu:246-404) ----
 * ★pre_in and pre are two different things★: the split inside produces THIS
 * layer's pre (for the lower half), while hc_pre must use the pre_in handed
 * down from the previous layer (the official Block.forward pre_mix).  Using
 * the same slot here does not error — every layer's residual mixing
 * coefficients shift one layer and the output still looks plausible. */
template<typename HcT>
__global__ static void v41_hc_fused_kernel(float *pre, float *post, float *comb, float *x, float *xn,
                                           const float *mix, const HcT *hc, const float *pre_in,
                                           const float *scale, const float *base,
                                           const float *nw, uint32_t n_embd, uint32_t n_hc, uint32_t iters,
                                           float hc_eps, float norm_eps) {
    v41_pdl_wait();
    const uint32_t n = blockIdx.x, mix_hc = 2u * n_hc + n_hc * n_hc;
    const float *m = mix + (uint64_t)n * mix_hc;
    __shared__ float c[64], sh[1024];   /* sh slots = blockDim */
    /* The whole sinkhorn lives in warp 0 (2026-09-18): a 4x4 matrix does not
     * need 1024 threads through 80 block-wide barriers; the per-element
     * accumulation order is unchanged (row/column sums run in ascending
     * j/k inside one thread) -> bit-identical.  n_hc <= 5 keeps n_hc^2 <= 32. */
    const uint32_t warp = threadIdx.x >> 5;
    if (warp == 0) {
        if (threadIdx.x < n_hc) {
            pre[n * n_hc + threadIdx.x] = 1.f / (1.f + expf(-(m[threadIdx.x] * scale[0] + base[threadIdx.x]))) + hc_eps;
            post[n * n_hc + threadIdx.x] = 2.f / (1.f + expf(-(m[n_hc + threadIdx.x] * scale[1] + base[n_hc + threadIdx.x])));
        }
        if (threadIdx.x < n_hc * n_hc) c[threadIdx.x] = m[2u * n_hc + threadIdx.x] * scale[2] + base[2u * n_hc + threadIdx.x];
        __syncwarp();
        const uint32_t tj = threadIdx.x / n_hc, tk = threadIdx.x % n_hc;
        const bool act = threadIdx.x < n_hc * n_hc;
        float nv = 0.f;
        if (act) {   /* (1) row softmax + eps */
            float mx = -INFINITY;
            for (uint32_t k = 0; k < n_hc; k++) mx = fmaxf(mx, c[tj * n_hc + k]);
            float sum = 0.f;
            for (uint32_t k = 0; k < n_hc; k++) sum += expf(c[tj * n_hc + k] - mx);
            nv = expf(c[tj * n_hc + tk] - mx) / sum + hc_eps;
        }
        __syncwarp();
        if (act) c[tj * n_hc + tk] = nv;
        __syncwarp();
        if (act) {   /* (2) column normalization */
            float cs = 0.f;
            for (uint32_t j = 0; j < n_hc; j++) cs += c[j * n_hc + tk];
            nv = c[tj * n_hc + tk] / (cs + hc_eps);
        }
        __syncwarp();
        if (act) c[tj * n_hc + tk] = nv;
        __syncwarp();
        for (uint32_t it = 1; it < iters; it++) {
            if (act) {   /* row normalization */
                float rs = 0.f;
                for (uint32_t k = 0; k < n_hc; k++) rs += c[tj * n_hc + k];
                nv = c[tj * n_hc + tk] / (rs + hc_eps);
            }
            __syncwarp();
            if (act) c[tj * n_hc + tk] = nv;
            __syncwarp();
            if (act) {   /* column normalization */
                float cs = 0.f;
                for (uint32_t j = 0; j < n_hc; j++) cs += c[j * n_hc + tk];
                nv = c[tj * n_hc + tk] / (cs + hc_eps);
            }
            __syncwarp();
            if (act) c[tj * n_hc + tk] = nv;
            __syncwarp();
        }
        if (act) comb[(uint64_t)n * n_hc * n_hc + threadIdx.x] = c[threadIdx.x];
    }
    /* hc_pre does not wait on the sinkhorn (2026-09-23): it consumes pre_in
     * (the previous layer's), independent of this layer's warp-0 work. */
    float acc = 0.f;
    const HcT *hcn = hc + (uint64_t)n * n_hc * n_embd;
    const float *pin = pre_in + (uint64_t)n * n_hc;
    float *xr = x ? (x + (uint64_t)n * n_embd) : NULL;
    /* The n_hc == 4, n_embd <= 5*blockDim specialization reads this thread's 5
     * d's x 4 paths in one batch (same values and order as the loop below). */
    constexpr uint32_t DP = 5u;
    float *on = xn + (uint64_t)n * n_embd;
    if (n_hc == 4u && n_embd <= DP * blockDim.x) {
        float hv[DP][4], vv[DP], wv[DP];
        #pragma unroll
        for (uint32_t j = 0; j < DP; j++) {
            const uint32_t d = threadIdx.x + j * blockDim.x;
            #pragma unroll
            for (uint32_t k = 0; k < 4u; k++) hv[j][k] = d < n_embd ? v41_hc_load(hcn, (uint64_t)k * n_embd + d) : 0.f;
            wv[j] = d < n_embd ? nw[d] : 0.f;
        }
        const float p0 = pin[0], p1 = pin[1], p2 = pin[2], p3 = pin[3];
        #pragma unroll
        for (uint32_t j = 0; j < DP; j++) {
            const uint32_t d = threadIdx.x + j * blockDim.x;
            if (d < n_embd) {
                float v = 0.f;
                v += p0 * hv[j][0]; v += p1 * hv[j][1]; v += p2 * hv[j][2]; v += p3 * hv[j][3];
                v = v41_bf16r(v);
                if (xr) xr[d] = v;
                vv[j] = v;
                acc += v * v;
            }
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (uint32_t k = blockDim.x / 2; k > 32u; k >>= 1) { if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k]; __syncthreads(); }
        if (threadIdx.x < 32u) {
            float v = sh[threadIdx.x] + sh[threadIdx.x + 32u];
            #pragma unroll
            for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
            if (threadIdx.x == 0u) sh[0] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(sh[0] / (float)n_embd + norm_eps);
        #pragma unroll
        for (uint32_t j = 0; j < DP; j++) { const uint32_t d = threadIdx.x + j * blockDim.x; if (d < n_embd) on[d] = v41_bf16r(wv[j] * (vv[j] * inv)); }
        return;
    }
    for (uint32_t d = threadIdx.x; d < n_embd; d += blockDim.x) {
        float v = 0.f;
        for (uint32_t k = 0; k < n_hc; k++) v += pin[k] * v41_hc_load(hcn, (uint64_t)k * n_embd + d);
        v = v41_bf16r(v);
        if (xr) xr[d] = v;
        acc += v * v;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t k = blockDim.x / 2; k > 32u; k >>= 1) { if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k]; __syncthreads(); }
    if (threadIdx.x < 32u) {
        float v = sh[threadIdx.x] + sh[threadIdx.x + 32u];
        #pragma unroll
        for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
        if (threadIdx.x == 0u) sh[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / (float)n_embd + norm_eps);
    for (uint32_t d = threadIdx.x; d < n_embd; d += blockDim.x) on[d] = v41_bf16r(nw[d] * (xr[d] * inv));
}
extern "C" int ds4_gpu_v41_hc_fused_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *post, ds4_gpu_tensor *comb,
                                           ds4_gpu_tensor *x, ds4_gpu_tensor *xn, const ds4_gpu_tensor *mix,
                                           const ds4_gpu_tensor *hc, const ds4_gpu_tensor *pre_in,
                                           const void *model_map, uint64_t model_size,
                                           uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
                                           uint32_t n_embd, uint32_t n_hc, uint32_t iters, float hc_eps, float norm_eps,
                                           uint32_t n_tok) {
    if (!pre || !post || !comb || !xn || !mix || !hc || !pre_in || n_hc > 5u) return 0;   /* n_hc^2 in one warp */
    if (!x && !(n_hc == 4u && n_embd <= 5u * 1024u)) return 0;
    const uint32_t mix_hc = 2u * n_hc + n_hc * n_hc;
    const float *sc = (const float *)cuda_model_range_ptr(model_map, scale_offset, 12, "v41 hc scale");
    const float *bs = (const float *)cuda_model_range_ptr(model_map, base_offset, (uint64_t)mix_hc * 4, "v41 hc base");
    const float *nw = (const float *)cuda_model_range_ptr(model_map, norm_offset, (uint64_t)n_embd * 4, "v41 norm w");
    if (!sc || !bs || !nw) return 0;
    v41_hc_fused_kernel<float><<<n_tok, 1024, 0, ds4_current_stream()>>>((float *)pre->ptr, (float *)post->ptr, (float *)comb->ptr,
        x ? (float *)x->ptr : NULL, (float *)xn->ptr, (const float *)mix->ptr, (const float *)hc->ptr,
        (const float *)pre_in->ptr, sc, bs, nw,
        n_embd, n_hc, iters, hc_eps, norm_eps);
    return cuda_ok(cudaGetLastError(), "v41 hc fused");
}
extern "C" int ds4_gpu_v41_hc_fused_bf16_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *post, ds4_gpu_tensor *comb,
                                                ds4_gpu_tensor *x, ds4_gpu_tensor *xn, const ds4_gpu_tensor *mix,
                                                const ds4_gpu_tensor *hc, const ds4_gpu_tensor *pre_in,
                                                const void *model_map, uint64_t model_size,
                                                uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
                                                uint32_t n_embd, uint32_t n_hc, uint32_t iters, float hc_eps, float norm_eps,
                                                uint32_t n_tok) {
    if (!pre || !post || !comb || !xn || !mix || !hc || !pre_in || n_hc > 5u) return 0;
    if (!x && !(n_hc == 4u && n_embd <= 5u * 1024u)) return 0;
    const uint32_t mix_hc = 2u * n_hc + n_hc * n_hc;
    const float *sc = (const float *)cuda_model_range_ptr(model_map, scale_offset, 12, "v41 hc scale");
    const float *bs = (const float *)cuda_model_range_ptr(model_map, base_offset, (uint64_t)mix_hc * 4, "v41 hc base");
    const float *nw = (const float *)cuda_model_range_ptr(model_map, norm_offset, (uint64_t)n_embd * 4, "v41 norm w");
    if (!sc || !bs || !nw) return 0;
    v41_hc_fused_kernel<__nv_bfloat16><<<n_tok, 1024, 0, ds4_current_stream()>>>((float *)pre->ptr, (float *)post->ptr, (float *)comb->ptr,
        x ? (float *)x->ptr : NULL, (float *)xn->ptr, (const float *)mix->ptr, (const __nv_bfloat16 *)hc->ptr,
        (const float *)pre_in->ptr, sc, bs, nw,
        n_embd, n_hc, iters, hc_eps, norm_eps);
    return cuda_ok(cudaGetLastError(), "v41 hc fused bf16");
}

/* ---- hc_post (cuda_v41_hc.inc.cu:409-430): out[k][d] = post[k]*y[d] + sum_j comb[j][k]*res[j][d] -> bf16 ---- */
__global__ static void v41_hc_post_kernel(float *out, const float *y, const float *res, const float *post, const float *comb,
                                          uint32_t n_embd, uint32_t n_hc) {
    v41_pdl_wait();
    const uint32_t n = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    const float yv = y[(uint64_t)n * n_embd + d];
    for (uint32_t k = 0; k < n_hc; k++) {
        float s = post[n * n_hc + k] * yv;
        for (uint32_t j = 0; j < n_hc; j++) s += comb[(uint64_t)n * n_hc * n_hc + j * n_hc + k] * res[((uint64_t)n * n_hc + j) * n_embd + d];
        out[((uint64_t)n * n_hc + k) * n_embd + d] = v41_bf16r(s);
    }
}
__global__ static void v41_hc_post_vec4_kernel(float * __restrict__ out, const float * __restrict__ y,
                                               const float * __restrict__ res, const float * __restrict__ post,
                                               const float * __restrict__ comb, uint32_t n_embd) {
    v41_pdl_wait();
    const uint32_t n = blockIdx.y;
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = n_embd >> 2;
    if (d4 >= n4) return;
    const float4 yv = ((const float4 *)(y + (uint64_t)n * n_embd))[d4];
    const float4 * __restrict__ rbase = (const float4 *)(res + (uint64_t)n * 4u * n_embd);
    float4 * __restrict__ obase = (float4 *)(out + (uint64_t)n * 4u * n_embd);
    const float4 r0 = rbase[0u * n4 + d4];
    const float4 r1 = rbase[1u * n4 + d4];
    const float4 r2 = rbase[2u * n4 + d4];
    const float4 r3 = rbase[3u * n4 + d4];
    const float * __restrict__ pn = post + (uint64_t)n * 4u;
    const float * __restrict__ cn = comb + (uint64_t)n * 16u;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        const float pk = pn[k];
        const float c0 = cn[0u + k], c1 = cn[4u + k], c2 = cn[8u + k], c3 = cn[12u + k];
        float4 o;
        o.x = v41_bf16r((((pk * yv.x + c0 * r0.x) + c1 * r1.x) + c2 * r2.x) + c3 * r3.x);
        o.y = v41_bf16r((((pk * yv.y + c0 * r0.y) + c1 * r1.y) + c2 * r2.y) + c3 * r3.y);
        o.z = v41_bf16r((((pk * yv.z + c0 * r0.z) + c1 * r1.z) + c2 * r2.z) + c3 * r3.z);
        o.w = v41_bf16r((((pk * yv.w + c0 * r0.w) + c1 * r1.w) + c2 * r2.w) + c3 * r3.w);
        obase[(uint64_t)k * n4 + d4] = o;
    }
}
__global__ static void v41_hc_post_bf16_vec4_kernel(__nv_bfloat16 * __restrict__ out, const float * __restrict__ y,
                                                    const __nv_bfloat16 * __restrict__ res, const float * __restrict__ post,
                                                    const float * __restrict__ comb, uint32_t n_embd) {
    const uint32_t n = blockIdx.y;
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = n_embd >> 2;
    if (d4 >= n4) return;
    const float4 yv = ((const float4 *)(y + (uint64_t)n * n_embd))[d4];
    const uint2 * __restrict__ rbase = (const uint2 *)(res + (uint64_t)n * 4u * n_embd);
    uint2 * __restrict__ obase = (uint2 *)(out + (uint64_t)n * 4u * n_embd);
    auto unpack4 = [](uint2 u) -> float4 {
        __nv_bfloat162 b0, b1;
        memcpy(&b0, &u.x, 4); memcpy(&b1, &u.y, 4);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    const float4 r0 = unpack4(rbase[0u * n4 + d4]);
    const float4 r1 = unpack4(rbase[1u * n4 + d4]);
    const float4 r2 = unpack4(rbase[2u * n4 + d4]);
    const float4 r3 = unpack4(rbase[3u * n4 + d4]);
    const float * __restrict__ pn = post + (uint64_t)n * 4u;
    const float * __restrict__ cn = comb + (uint64_t)n * 16u;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        const float pk = pn[k];
        const float c0 = cn[0u + k], c1 = cn[4u + k], c2 = cn[8u + k], c3 = cn[12u + k];
        const float ox = (((pk * yv.x + c0 * r0.x) + c1 * r1.x) + c2 * r2.x) + c3 * r3.x;
        const float oy = (((pk * yv.y + c0 * r0.y) + c1 * r1.y) + c2 * r2.y) + c3 * r3.y;
        const float oz = (((pk * yv.z + c0 * r0.z) + c1 * r1.z) + c2 * r2.z) + c3 * r3.z;
        const float ow = (((pk * yv.w + c0 * r0.w) + c1 * r1.w) + c2 * r2.w) + c3 * r3.w;
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(ox, oy);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(oz, ow);
        uint2 outv; memcpy(&outv.x, &p0, 4); memcpy(&outv.y, &p1, 4);
        obase[(uint64_t)k * n4 + d4] = outv;
    }
}
extern "C" int ds4_gpu_v41_hc_post_bf16_tensor(ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *y, const ds4_gpu_tensor *res,
                                               const ds4_gpu_tensor *post, const ds4_gpu_tensor *comb,
                                               uint32_t n_embd, uint32_t n_hc, uint32_t n_tok) {
    if (!out_hc || !y || !res || !post || !comb || out_hc->ptr == res->ptr || n_hc != 4u || (n_embd & 3u)) return 0;
    if ((((uintptr_t)out_hc->ptr & 7u) != 0u) || (((uintptr_t)res->ptr & 7u) != 0u) || (((uintptr_t)y->ptr & 15u) != 0u)) return 0;
    const uint32_t n4 = n_embd >> 2;
    v41_hc_post_bf16_vec4_kernel<<<dim3((n4 + 255u) / 256u, n_tok), 256u, 0, ds4_current_stream()>>>(
        (__nv_bfloat16 *)out_hc->ptr, (const float *)y->ptr, (const __nv_bfloat16 *)res->ptr,
        (const float *)post->ptr, (const float *)comb->ptr, n_embd);
    return cuda_ok(cudaGetLastError(), "v41 hc post bf16 vec4");
}
extern "C" int ds4_gpu_v41_hc_post_tensor(ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *y, const ds4_gpu_tensor *res,
                                          const ds4_gpu_tensor *post, const ds4_gpu_tensor *comb,
                                          uint32_t n_embd, uint32_t n_hc, uint32_t n_tok) {
    if (!out_hc || !y || !res || !post || !comb || out_hc->ptr == res->ptr) return 0;   /* no in-place: every k reads all j */
    static int post_opt_off = -1;
    if (post_opt_off < 0) post_opt_off = v41_hc_env_off("DS4_DS41_HC_OPT");
    if (!post_opt_off && n_tok <= V41_GEMV_MAX_TOK && n_hc == 4u && (n_embd & 3u) == 0u &&
        ((((uintptr_t)out_hc->ptr | (uintptr_t)y->ptr | (uintptr_t)res->ptr) & 15u) == 0u)) {
        const uint32_t n4 = n_embd >> 2;
        v41_pdl_register((const void *)v41_hc_post_vec4_kernel);
        v41_hc_post_vec4_kernel<<<dim3((n4 + 63u) / 64u, n_tok), 64u, 0, ds4_current_stream()>>>(
            (float *)out_hc->ptr, (const float *)y->ptr, (const float *)res->ptr,
            (const float *)post->ptr, (const float *)comb->ptr, n_embd);
        return cuda_ok(cudaGetLastError(), "v41 hc post vec4");
    }
    v41_hc_post_kernel<<<dim3((n_embd + 255) / 256, n_tok), 256, 0, ds4_current_stream()>>>((float *)out_hc->ptr, (const float *)y->ptr, (const float *)res->ptr,
                                                                                             (const float *)post->ptr, (const float *)comb->ptr, n_embd, n_hc);
    return cuda_ok(cudaGetLastError(), "v41 hc post");
}
