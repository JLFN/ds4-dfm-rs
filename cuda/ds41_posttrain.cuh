/* cuda/ds41_posttrain.cuh — DeepSeek V4.1 (ds41) ③ post-train device
 * pieces: the low-rank MoE amplifier (amp_Lnn.bin) and the unbiased output
 * head residual (head_fp4.bin).
 *
 * Source of truth is the C engine at fodelf/YoungAi (restructure,
 * d38d9650550fed5c4ce093ab78671b64c6151bab):
 *   - core_v41_amp.c:453-465 v41_amp_apply: y += x·(B·A) then bf16 round;
 *     the two Sgemm argument order/shapes are core_v41_amp.c:453 and
 *     src/cuda/cuda_v41_4.inc.cu:321-334.
 *   - core_v41_exit.c:298-345 v41_exit_apply: head_fp4 adds
 *     alpha·(x·W_fp4^T) to the f32 logits; the header is 64 B at
 *     core_v41_exit.h:18-30 and the payload is rows·cols/32·17 B of
 *     fp4x32 blocks (gguf-tools/amp/head_fp4_pack.c:31-33).
 *   - src/cuda/cuda_v41_1.inc.cu:176-238 matmul fp4x32: n <= 8 uses the
 *     fp4x32 GEMV (cuda_v41_4.inc.cu:52-290), n > 8 stages the weights
 *     and activations to bf16 and runs one cublasGemmEx (v41 bf16 tensor
 *     core path); the activation is already on the bf16 grid.
 *   - src/cuda/cuda_v41_4.inc.cu:52-190 v41_fp4x32_gemv_kernel: lane q of
 *     four decodes 4 bytes (8 elements) of one block per round.
 *
 * Named deviations (measured on the 1214 artifact; docs/evidence):
 *   - the GEMV reads the f32 activation for every NT (the engine reads a
 *     bf16 staging copy for NT > 1; the values are identical because every
 *     activation producer rounds to the bf16 grid, named in the engine's
 *     own XB comment, cuda_v41_4.inc.cu:86-98).
 *   - the fp4x32 term is accumulated straight into the logits with cublas
 *     beta=1 (alpha = header alpha) instead of a temp tensor plus axpy
 *     (core_v41_exit.c:309-311); the product is alpha=1.0 for the 1214
 *     head_fp4.bin header and the add is one f32 addition per element.
 *   - the amp Sgemm re-binds the process 32 MiB cuBLAS workspace after
 *     cublasSetStream: the reset to the stream default pool emits
 *     MemAlloc/MemFree graph nodes for n > 1, and CUDA forbids removing
 *     dependencies from a graph containing such nodes
 *     (cuda_runtime_api.h:11516), which made every decode graph's PDL edge
 *     rewrite return cudaErrorNotSupported. Bound-workspace vs default-pool
 *     outputs were bit-identical at n = 2..8, K = 64, D = 5120 on GB10.
 *   - for small batches (n <= 8, D % 4 == 0; kill switch DS4_DS41_AMP_GEMV=0)
 *     the amp runs two native FP32 PDL-ready kernels (x·B^T split-D + fused
 *     y += T·A and optional bf16 round) instead of two cuBLAS Sgemms plus a
 *     separate round kernel.  This removes cuBLAS (and any MemAlloc/MemFree
 *     risk even with DS4_CUDA_WS_MB=0) from decode graphs, halves amp graph
 *     nodes from 4 to 2 per layer, lets every amp edge use PDL, and avoids
 *     TF32 mantissa truncation.
 */
#pragma once

/* ---- ③ low-rank amplifier store (core_v41_amp.c:150-157, 334-397) ---- */
#define V41_AMP_MAX_LAYERS 64u
#define V41_AMP_MAX_RANK 8192u
static struct { float *a, *b; uint32_t k, d; } g_v41_amp[V41_AMP_MAX_LAYERS];
static v41_scratch g_v41_amp_T;

static int v41_amp_gemv_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_DS41_AMP_GEMV");
        on = !(env && !strcmp(env, "0"));
    }
    return on;
}

static uint32_t v41_amp_ksplit(uint32_t k, uint32_t d) {
    const uint32_t d4 = d >> 2;
    if (k < 128u && d4 >= 512u) return 4u;
    if (k < 256u && d4 >= 256u) return 2u;
    return 1u;
}

static uint64_t v41_amp_t_bytes(uint32_t n_tok, uint32_t k, uint32_t d, int use_small) {
    const uint32_t ks = use_small ? v41_amp_ksplit(k, d) : 1u;
    return (uint64_t)ks * n_tok * k * 4u;
}

/* Stage 1 (n <= 8, D % 4 == 0): T_part[ks][t][k] = sum_{d in slice ks} B[k][d] * x[t][d].
 * grid = (K, ksplit), block = 128 (4 warps).  B is [K][D] row-major, so each
 * row streams coalesced float4 loads (4-deep unrolled); PDL waits before
 * reading x so the launch overlaps the upstream MoE tail. */
template <uint32_t NT>
__global__ static void v41_amp_xb_kernel(float * __restrict__ T_part,
                                         const float * __restrict__ B,
                                         const float * __restrict__ x,
                                         uint32_t K, uint32_t D, uint32_t ksplit) {
    const uint32_t k = blockIdx.x;
    const uint32_t ks = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    const uint32_t d4 = D >> 2;
    const uint32_t chunk = (d4 + ksplit - 1u) / ksplit;
    const uint32_t c0 = ks * chunk;
    const uint32_t c1 = (c0 + chunk < d4) ? (c0 + chunk) : d4;
    const float4 *Bk = (const float4 *)(B + (uint64_t)k * D);

    v41_pdl_wait();

    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;

    uint32_t c = c0 + tid;
    for (; c + 384u < c1; c += 512u) {
        const float4 b0 = __ldg(&Bk[c]);
        const float4 b1 = __ldg(&Bk[c + 128u]);
        const float4 b2 = __ldg(&Bk[c + 256u]);
        const float4 b3 = __ldg(&Bk[c + 384u]);
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            const float4 *xt = (const float4 *)(x + (uint64_t)t * D);
            const float4 x0 = __ldg(&xt[c]);
            const float4 x1 = __ldg(&xt[c + 128u]);
            const float4 x2 = __ldg(&xt[c + 256u]);
            const float4 x3 = __ldg(&xt[c + 384u]);
            acc[t] = fmaf(b0.x, x0.x, acc[t]); acc[t] = fmaf(b0.y, x0.y, acc[t]);
            acc[t] = fmaf(b0.z, x0.z, acc[t]); acc[t] = fmaf(b0.w, x0.w, acc[t]);
            acc[t] = fmaf(b1.x, x1.x, acc[t]); acc[t] = fmaf(b1.y, x1.y, acc[t]);
            acc[t] = fmaf(b1.z, x1.z, acc[t]); acc[t] = fmaf(b1.w, x1.w, acc[t]);
            acc[t] = fmaf(b2.x, x2.x, acc[t]); acc[t] = fmaf(b2.y, x2.y, acc[t]);
            acc[t] = fmaf(b2.z, x2.z, acc[t]); acc[t] = fmaf(b2.w, x2.w, acc[t]);
            acc[t] = fmaf(b3.x, x3.x, acc[t]); acc[t] = fmaf(b3.y, x3.y, acc[t]);
            acc[t] = fmaf(b3.z, x3.z, acc[t]); acc[t] = fmaf(b3.w, x3.w, acc[t]);
        }
    }
    for (; c < c1; c += 128u) {
        const float4 b0 = __ldg(&Bk[c]);
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            const float4 x0 = __ldg(&((const float4 *)(x + (uint64_t)t * D))[c]);
            acc[t] = fmaf(b0.x, x0.x, acc[t]); acc[t] = fmaf(b0.y, x0.y, acc[t]);
            acc[t] = fmaf(b0.z, x0.z, acc[t]); acc[t] = fmaf(b0.w, x0.w, acc[t]);
        }
    }

    __shared__ float sm[4][NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0u) sm[warp][t] = v;
    }
    __syncthreads();
    if (tid < NT) {
        T_part[((uint64_t)ks * NT + tid) * K + k] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

/* Stage 2 (n <= 8): y[t][d] = round_out ? bf16(y + sum_k T[t][k]*A[k][d]) : y + sum_k T[t][k]*A[k][d].
 * 8 warps (256 threads) × 32 contiguous d-lanes (128 B cache line per warp),
 * grid = (D + 31) / 32.  Fuses the Stage-1 ksplit reduction into shared Ts
 * and fuses the trailing bf16 round into the y epilogue. */
template <uint32_t NT, int ROUND_OUT>
__global__ static void v41_amp_ta_kernel(float * __restrict__ y,
                                         const float * __restrict__ A,
                                         const float * __restrict__ T_part,
                                         uint32_t K, uint32_t D, uint32_t ksplit) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    const uint32_t d = blockIdx.x * 32u + lane;

    __shared__ float Ts[NT][64];
    __shared__ float red[8][NT][32];

    v41_pdl_wait();

    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;

    for (uint32_t k0 = 0; k0 < K; k0 += 64u) {
        const uint32_t ke = (k0 + 64u < K) ? 64u : (K - k0);
        for (uint32_t idx = tid; idx < NT * ke; idx += 256u) {
            const uint32_t t = idx / ke;
            const uint32_t lk = idx - t * ke;
            float s = 0.0f;
            for (uint32_t ks = 0; ks < ksplit; ks++) {
                s += T_part[((uint64_t)ks * NT + t) * K + (k0 + lk)];
            }
            Ts[t][lk] = s;
        }
        __syncthreads();

        if (d < D) {
            uint32_t lk = warp;
            for (; lk + 24u < ke; lk += 32u) {
                const float a0 = __ldg(&A[(uint64_t)(k0 + lk) * D + d]);
                const float a1 = __ldg(&A[(uint64_t)(k0 + lk + 8u) * D + d]);
                const float a2 = __ldg(&A[(uint64_t)(k0 + lk + 16u) * D + d]);
                const float a3 = __ldg(&A[(uint64_t)(k0 + lk + 24u) * D + d]);
                #pragma unroll
                for (uint32_t t = 0; t < NT; t++) {
                    acc[t] = fmaf(Ts[t][lk], a0, acc[t]);
                    acc[t] = fmaf(Ts[t][lk + 8u], a1, acc[t]);
                    acc[t] = fmaf(Ts[t][lk + 16u], a2, acc[t]);
                    acc[t] = fmaf(Ts[t][lk + 24u], a3, acc[t]);
                }
            }
            for (; lk < ke; lk += 8u) {
                const float a0 = __ldg(&A[(uint64_t)(k0 + lk) * D + d]);
                #pragma unroll
                for (uint32_t t = 0; t < NT; t++) acc[t] = fmaf(Ts[t][lk], a0, acc[t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) red[warp][t][lane] = acc[t];
    __syncthreads();
    if (warp == 0u && d < D) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float v = y[(uint64_t)t * D + d];
            #pragma unroll
            for (uint32_t w = 0; w < 8u; w++) v += red[w][t][lane];
            y[(uint64_t)t * D + d] = ROUND_OUT ? v41_bf16r(v) : v;
        }
    }
}

static int v41_amp_small_batch(float *y, const float *x, const float *A, const float *B, float *T,
                               uint32_t n_tok, uint32_t K, uint32_t D, int round_out) {
    const uint32_t ks = v41_amp_ksplit(K, D);
    const cudaStream_t stream = ds4_current_stream();
    const dim3 g1(K, ks);
    const dim3 g2((D + 31u) / 32u);
    #define V41_AMP_LAUNCH(NT) do { \
        v41_pdl_register((const void *)v41_amp_xb_kernel<NT>); \
        v41_amp_xb_kernel<NT><<<g1, 128, 0, stream>>>(T, B, x, K, D, ks); \
        if (round_out) { \
            v41_pdl_register((const void *)v41_amp_ta_kernel<NT, 1>); \
            v41_amp_ta_kernel<NT, 1><<<g2, 256, 0, stream>>>(y, A, T, K, D, ks); \
        } else { \
            v41_pdl_register((const void *)v41_amp_ta_kernel<NT, 0>); \
            v41_amp_ta_kernel<NT, 0><<<g2, 256, 0, stream>>>(y, A, T, K, D, ks); \
        } \
    } while (0)
    switch (n_tok) {
        case 1: V41_AMP_LAUNCH(1u); break;
        case 2: V41_AMP_LAUNCH(2u); break;
        case 3: V41_AMP_LAUNCH(3u); break;
        case 4: V41_AMP_LAUNCH(4u); break;
        case 5: V41_AMP_LAUNCH(5u); break;
        case 6: V41_AMP_LAUNCH(6u); break;
        case 7: V41_AMP_LAUNCH(7u); break;
        default: V41_AMP_LAUNCH(8u); break;
    }
    #undef V41_AMP_LAUNCH
    return cuda_ok(cudaGetLastError(), "v41 amp small-batch");
}

/* Mount/unmount one layer's merged [K][D] A and B (f32, device); host_a NULL
 * unloads the layer.  The Rust side already merged ②/③ by rank and appended
 * ②'s β into A (zchain.rs), exactly as core_v41_amp.c:234-256 does. */
extern "C" int ds4_gpu_v41_set_amp_override(uint32_t layer, const float *host_a, const float *host_b,
                                            uint32_t k, uint32_t d) {
    if (layer >= V41_AMP_MAX_LAYERS) return 0;
    if (g_v41_amp[layer].a) { (void)cudaFree(g_v41_amp[layer].a); g_v41_amp[layer].a = NULL; }
    if (g_v41_amp[layer].b) { (void)cudaFree(g_v41_amp[layer].b); g_v41_amp[layer].b = NULL; }
    g_v41_amp[layer].k = 0; g_v41_amp[layer].d = 0;
    if (!host_a || !host_b || k == 0u || d == 0u) return 1;
    if (k > V41_AMP_MAX_RANK) return 0;
    const uint64_t bytes = (uint64_t)k * d * 4u;
    float *a = NULL, *b = NULL;
    if (cudaMalloc((void **)&a, (size_t)bytes) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (cudaMalloc((void **)&b, (size_t)bytes) != cudaSuccess) {
        (void)cudaGetLastError(); (void)cudaFree(a); return 0;
    }
    if (cudaMemcpy(a, host_a, (size_t)bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(b, host_b, (size_t)bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError(); (void)cudaFree(a); (void)cudaFree(b); return 0;
    }
    g_v41_amp[layer].a = a; g_v41_amp[layer].b = b; g_v41_amp[layer].k = k; g_v41_amp[layer].d = d;
    return 1;
}

/* y[n][D] += x[n][D]·(B·A); round_out rounds y back to the bf16 grid, the
 * engine's v41_amp_apply tail (core_v41_amp.c:465).  Layer without an amp
 * file is a successful no-op (core_v41_amp.c:454). */
extern "C" int ds4_gpu_v41_amp_layer_apply(uint32_t layer, ds4_gpu_tensor *y, const ds4_gpu_tensor *x,
                                           uint32_t n_tok, uint32_t d, int round_out) {
    if (layer >= V41_AMP_MAX_LAYERS) return 0;
    const float *A = g_v41_amp[layer].a, *B = g_v41_amp[layer].b;
    if (!A) return 1;
    const uint32_t K = g_v41_amp[layer].k;
    if (!y || !x || n_tok == 0u || d == 0u || g_v41_amp[layer].d != d) return 0;
    const uint64_t bytes = (uint64_t)n_tok * d * 4u;
    if (x->bytes < bytes || y->bytes < bytes) return 0;
    const int use_small = v41_amp_gemv_enabled() && n_tok <= V41_GEMV_MAX_TOK && (d % 4u) == 0u;
    if (!use_small && !g_cublas_ready) return 0;
    float *T = (float *)v41_grow(&g_v41_amp_T, v41_amp_t_bytes(n_tok, K, d, use_small), "v41 amp T");
    if (!T) return 0;
    if (use_small) {
        return v41_amp_small_batch((float *)y->ptr, (const float *)x->ptr, A, B, T, n_tok, K, d, round_out);
    }
    (void)cublasSetStream(g_cublas, ds4_current_stream());
    /* cublasSetStream resets cuBLAS's workspace to the stream default pool;
     * during graph capture that path allocates workspace with async memory
     * nodes for n > 1, and CUDA refuses dependency removal on graphs holding
     * allocation/free nodes (cuda_runtime_api.h:11516), losing every PDL
     * edge.  Re-bind the 32 MiB process workspace chosen at cuBLAS init. */
    if (g_cublas_ws && g_cublas_ws_bytes) {
        (void)cublasSetWorkspace(g_cublas, g_cublas_ws, g_cublas_ws_bytes);
    }
    cuda_cublas_ws_prep(ds4_current_stream());
    const float one = 1.0f, zero = 0.0f;
    /* T(K×n) = Bᵀ·xᵀ; yᵀ(D×n) += Aᵀ·Tᵀ (core_v41_amp.c:453; B/A are [K][D]
     * row-major). */
    cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)d, &one,
                                    B, (int)d, (const float *)x->ptr, (int)d, &zero, T, (int)K);
    if (!cublas_ok(st, "v41 amp T=xB")) return 0;
    st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)d, (int)n_tok, (int)K, &one,
                     A, (int)d, T, (int)K, &one, (float *)y->ptr, (int)d);
    if (!cublas_ok(st, "v41 amp y+=TA")) return 0;
    return round_out ? ds4_gpu_v41_round_bf16_tensor(y, (uint64_t)n_tok * d) : 1;
}

/* ---- ③ head_fp4.bin: unbiased residual output head (core_v41_exit.c) ---- */
#define V41_HEAD_FP4_MAGIC 0x34323148u   /* 'H124' (core_v41_exit.h:14) */
#define V41_HEAD_FP4_VER 1u
#define V41_HEAD_BF16_STAGE_ELEMS (200ull * 1000000ull)   /* cuda_v41_1.inc.cu:26 */

static struct {
    uint8_t *w;        /* device fp4x32 payload [rows][cols/32][17 B] */
    uint64_t bytes;
    uint32_t rows, cols;
    float alpha;
    int on;
} g_v41_head;
static v41_scratch g_v41_pt_xbf, g_v41_pt_wbf;

static uint32_t v41_hf4_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t v41_hf4_rd64(const uint8_t *p) {
    return (uint64_t)v41_hf4_rd32(p) | ((uint64_t)v41_hf4_rd32(p + 4) << 32);
}

extern "C" void ds4_gpu_v41_head_fp4_clear(void) {
    if (g_v41_head.w) { (void)cudaFree(g_v41_head.w); g_v41_head.w = NULL; }
    g_v41_head.bytes = 0; g_v41_head.rows = 0; g_v41_head.cols = 0; g_v41_head.alpha = 0.0f;
    g_v41_head.on = 0;
}

/* Load <posttrain>/head_fp4.bin and validate the 64-byte header
 * (core_v41_exit.c:57-101): magic H124, version 1, rows/cols == the model's
 * vocab/embd, total_bytes == 64 + rows·cols/32·17, finite alpha, exact file
 * size.  A missing file is a valid post-train directory without a head
 * (returns 1, no head mounted); a present-but-invalid file returns 0. */
extern "C" int ds4_gpu_v41_head_fp4_load(const char *path, uint32_t want_rows, uint32_t want_cols) {
    ds4_gpu_v41_head_fp4_clear();
    if (!path || !path[0]) return 1;
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    uint8_t hdr[64];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr) {
        fprintf(stderr, "ds4: [pt124] head_fp4.bin header truncated: %s\n", path);
        fclose(f); return 0;
    }
    const uint32_t magic = v41_hf4_rd32(hdr), ver = v41_hf4_rd32(hdr + 4);
    const uint32_t rows = v41_hf4_rd32(hdr + 8), cols = v41_hf4_rd32(hdr + 12);
    float alpha = 0.0f;
    memcpy(&alpha, hdr + 16, 4);
    const uint64_t total = v41_hf4_rd64(hdr + 32);
    const uint64_t payload = (cols % 32u) ? 0u : (uint64_t)rows * (cols / 32u) * 17u;
    if (magic != V41_HEAD_FP4_MAGIC || ver != V41_HEAD_FP4_VER || rows != want_rows || cols != want_cols ||
        cols % 32u || !isfinite(alpha) || total != 64ull + payload) {
        fprintf(stderr, "ds4: [pt124] head_fp4.bin header mismatch: %s "
                        "(magic %08x ver %u rows %u/%u cols %u/%u alpha %.4f bytes %llu/%llu)\n",
                path, magic, ver, rows, want_rows, cols, want_cols, (double)alpha,
                (unsigned long long)total, (unsigned long long)(64ull + payload));
        fclose(f); return 0;
    }
    uint8_t *w = NULL;
    if (cudaMalloc((void **)&w, (size_t)payload) != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "ds4: [pt124] head_fp4.bin device alloc failed (%.1f MB)\n", (double)payload / 1e6);
        fclose(f); return 0;
    }
    const size_t chunk = 64u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(chunk);
    if (!buf) { (void)cudaFree(w); fclose(f); return 0; }
    bool ok = true;
    for (uint64_t off = 0; ok && off < payload; off += chunk) {
        const size_t want = (size_t)((payload - off < chunk) ? (payload - off) : chunk);
        if (fread(buf, 1, want, f) != want ||
            cudaMemcpy(w + off, buf, want, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr, "ds4: [pt124] head_fp4.bin read/copy failed at %llu/%llu: %s\n",
                    (unsigned long long)off, (unsigned long long)payload, path);
            ok = false;
        }
    }
    free(buf);
    if (ok && fgetc(f) != EOF) {
        fprintf(stderr, "ds4: [pt124] head_fp4.bin has bytes past total_bytes: %s\n", path);
        ok = false;
    }
    fclose(f);
    if (!ok) { (void)cudaFree(w); return 0; }
    g_v41_head.w = w; g_v41_head.bytes = payload; g_v41_head.rows = rows; g_v41_head.cols = cols;
    g_v41_head.alpha = alpha; g_v41_head.on = 1;
    fprintf(stderr, "ds4: [pt124] head_fp4 mounted: rows=%u cols=%u alpha=%.4f bytes=%llu\n",
            rows, cols, (double)alpha, (unsigned long long)payload);
    return 1;
}

extern "C" int ds4_gpu_v41_head_fp4_active(void) { return g_v41_head.on; }

/* fp4x32 weight block → bf16 (cuda_v41_1.inc.cu:28-38; fp4 values and the
 * power-of-two scale are exact in bf16). */
__global__ static void v41_hf4_to_bf16_kernel(__nv_bfloat16 *out, const uint8_t *w, uint64_t nblk) {
    const uint64_t b = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const uint8_t *p = w + b * 17u;
    const float s = ds4_e8m0_to_f32(p[16]);
    __nv_bfloat16 *o = out + b * 32u;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        o[2 * j] = __float2bfloat16(ds4_fp4_nibble_to_f32(p[j] & 0x0F) * s);
        o[2 * j + 1] = __float2bfloat16(ds4_fp4_nibble_to_f32(p[j] >> 4) * s);
    }
}

/* n <= 8: logits[t][r] += alpha · (W[r] · x[t]), one warp per row, lane
 * layout of the engine's fp4x32 GEMV (cuda_v41_4.inc.cu:161-190): four lanes
 * share a 32-element block, each takes 4 consecutive bytes = 8 elements. */
template <uint32_t NT>
__global__ static void v41_hf4_gemv_kernel(float *logits, const uint8_t *w, const float *x,
                                           uint32_t in_dim, uint32_t out_dim, float alpha) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    if (r >= out_dim) return;
    const uint32_t nblk = in_dim / 32u;
    const uint8_t *wr = w + (uint64_t)r * nblk * 17u;
    const uint32_t q = lane & 3u, sub = lane >> 2;
    const uint32_t ngrp = (nblk + 7u) / 8u;
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.f;
    for (uint32_t gi = 0; gi < ngrp; gi++) {
        const uint32_t b = gi * 8u + sub;
        if (b >= nblk) continue;
        const uint8_t *p = wr + (uint64_t)b * 17u;
        const float sc = ds4_e8m0_to_f32(p[16]);
        uint32_t w4;
        memcpy(&w4, p + q * 4u, 4);
        float wv[8];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
            const uint32_t byte = (w4 >> (8u * j)) & 0xFFu;
            wv[2u * j] = ds4_fp4_nibble_to_f32(byte & 0x0Fu) * sc;
            wv[2u * j + 1u] = ds4_fp4_nibble_to_f32(byte >> 4) * sc;
        }
        const uint32_t xoff = b * 32u + q * 8u;
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            const float *xt = x + (uint64_t)t * in_dim + xoff;
            const float4 xa = *(const float4 *)xt, xc = *(const float4 *)(xt + 4u);
            acc[t] += wv[0] * xa.x; acc[t] += wv[1] * xa.y;
            acc[t] += wv[2] * xa.z; acc[t] += wv[3] * xa.w;
            acc[t] += wv[4] * xc.x; acc[t] += wv[5] * xc.y;
            acc[t] += wv[6] * xc.z; acc[t] += wv[7] * xc.w;
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0u) logits[(uint64_t)t * out_dim + r] += alpha * v;
    }
}

/* n > 8: bf16 tensor-core arm (cuda_v41_1.inc.cu:205-238).  The activation
 * is already on the bf16 grid; weights are staged in row tiles capped at 400
 * MB, then one cublasGemmEx per tile with beta=1 into the logits rows. */
static int v41_hf4_matmul_bf16(float *logits, const float *x, uint32_t n_tok,
                               uint32_t in_dim, uint32_t out_dim, float alpha) {
    if (!g_cublas_ready || (in_dim % 32u) != 0u) return 0;
    const uint64_t xn = (uint64_t)n_tok * in_dim;
    __nv_bfloat16 *xb = (__nv_bfloat16 *)v41_grow(&g_v41_pt_xbf, xn * sizeof(__nv_bfloat16), "v41 head x bf16");
    if (!xb) return 0;
    v41_x_to_bf16_kernel<<<(unsigned)((xn + 255u) / 256u), 256, 0, ds4_current_stream()>>>(xb, x, xn);
    if (!cuda_ok(cudaGetLastError(), "v41 head x->bf16")) return 0;
    const uint64_t rows_cap = V41_HEAD_BF16_STAGE_ELEMS / in_dim;
    const uint32_t tile = (uint32_t)(rows_cap < 256u ? 256u : (rows_cap > out_dim ? out_dim : rows_cap & ~255ull));
    __nv_bfloat16 *wb = (__nv_bfloat16 *)v41_grow(&g_v41_pt_wbf, (uint64_t)tile * in_dim * sizeof(__nv_bfloat16), "v41 head w bf16");
    if (!wb) return 0;
    (void)cublasSetStream(g_cublas, ds4_current_stream());
    cuda_cublas_ws_prep(ds4_current_stream());
    const float beta = 1.0f;
    for (uint64_t r0 = 0; r0 < out_dim; r0 += tile) {
        const uint32_t rows = (uint32_t)((out_dim - r0 < tile) ? (out_dim - r0) : tile);
        const uint64_t tblk = (uint64_t)rows * (in_dim / 32u);
        v41_hf4_to_bf16_kernel<<<(unsigned)((tblk + 255u) / 256u), 256, 0, ds4_current_stream()>>>(
            wb, g_v41_head.w + r0 * (in_dim / 32u) * 17u, tblk);
        if (!cuda_ok(cudaGetLastError(), "v41 head fp4->bf16")) return 0;
        const cublasStatus_t st = cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                               (int)rows, (int)n_tok, (int)in_dim, &alpha,
                                               wb, CUDA_R_16BF, (int)in_dim,
                                               xb, CUDA_R_16BF, (int)in_dim, &beta,
                                               logits + r0, CUDA_R_32F, (int)out_dim,
                                               CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
        if (!cublas_ok(st, "v41 head fp4 bf16 gemm")) return 0;
    }
    return 1;
}

/* logits[t][r] += alpha · (W_fp4[r] · x[t]) (core_v41_exit.c:298-311). */
extern "C" int ds4_gpu_v41_head_fp4_apply(ds4_gpu_tensor *logits, const ds4_gpu_tensor *xn,
                                          uint32_t n_tok, uint32_t in_dim, uint32_t out_dim) {
    if (!g_v41_head.on) return 1;
    if (!logits || !xn || n_tok == 0u || g_v41_head.rows != out_dim || g_v41_head.cols != in_dim ||
        (in_dim % 32u) != 0u) return 0;
    if (logits->bytes < (uint64_t)n_tok * out_dim * 4u ||
        xn->bytes < (uint64_t)n_tok * in_dim * 4u) return 0;
    float *out = (float *)logits->ptr;
    const float *x = (const float *)xn->ptr;
    if (n_tok > V41_GEMV_MAX_TOK) return v41_hf4_matmul_bf16(out, x, n_tok, in_dim, out_dim, g_v41_head.alpha);
    const uint32_t grid = (out_dim + 7u) / 8u;
    #define V41_HF4_GEMV_LAUNCH(NT) v41_hf4_gemv_kernel<NT><<<grid, 256, 0, ds4_current_stream()>>>( \
        out, g_v41_head.w, x, in_dim, out_dim, g_v41_head.alpha)
    switch (n_tok) {
        case 1: V41_HF4_GEMV_LAUNCH(1u); break;
        case 2: V41_HF4_GEMV_LAUNCH(2u); break;
        case 3: V41_HF4_GEMV_LAUNCH(3u); break;
        case 4: V41_HF4_GEMV_LAUNCH(4u); break;
        case 5: V41_HF4_GEMV_LAUNCH(5u); break;
        case 6: V41_HF4_GEMV_LAUNCH(6u); break;
        case 7: V41_HF4_GEMV_LAUNCH(7u); break;
        default: V41_HF4_GEMV_LAUNCH(8u); break;
    }
    #undef V41_HF4_GEMV_LAUNCH
    return cuda_ok(cudaGetLastError(), "v41 head fp4 gemv");
}

/* Pre-grow every scratch the posttrain apply can take for an n-row step
 * (the decode graph capture calls this before st->graph=1; dg_capture's
 * rule is that no captured kernel allocates). */
extern "C" int ds4_gpu_v41_posttrain_scratch_prepare(uint32_t n_tok, uint32_t n_embd, uint32_t n_vocab) {
    (void)n_vocab;
    if (n_tok == 0u) return 1;
    uint64_t amp_t_need = 0;
    const int small_on = v41_amp_gemv_enabled() && n_tok <= V41_GEMV_MAX_TOK;
    for (uint32_t i = 0; i < V41_AMP_MAX_LAYERS; i++) {
        if (!g_v41_amp[i].a) continue;
        const int use_small = small_on && (g_v41_amp[i].d % 4u) == 0u;
        const uint64_t need = v41_amp_t_bytes(n_tok, g_v41_amp[i].k, g_v41_amp[i].d, use_small);
        if (need > amp_t_need) amp_t_need = need;
    }
    if (amp_t_need && !v41_grow(&g_v41_amp_T, amp_t_need, "v41 amp T")) return 0;
    if (g_v41_head.on && n_tok > V41_GEMV_MAX_TOK && n_embd && (n_embd % 32u) == 0u) {
        if (!v41_grow(&g_v41_pt_xbf, (uint64_t)n_tok * n_embd * sizeof(__nv_bfloat16), "v41 head x bf16")) return 0;
        const uint64_t rows_cap = V41_HEAD_BF16_STAGE_ELEMS / n_embd;
        const uint32_t tile = (uint32_t)(rows_cap < 256u ? 256u : (rows_cap > g_v41_head.rows ? g_v41_head.rows : rows_cap & ~255ull));
        if (!v41_grow(&g_v41_pt_wbf, (uint64_t)tile * n_embd * sizeof(__nv_bfloat16), "v41 head w bf16")) return 0;
    }
    return 1;
}

typedef int ds4_cuda_ds41_posttrain_nonempty_tu;
