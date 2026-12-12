#ifndef DS4_QWEN4_QSA_MMA_CUH
#define DS4_QWEN4_QSA_MMA_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

/* Qwen4-35B QSA score tile on tensor cores.
 *
 * The scalar path (ds4_cuda.cu, qwen4exp_qsa_attention_scores_gqa8_kernel)
 * launches one block per (slot, KV head, row) and has each of eight warps
 * re-decode the same q8_0 key for its own head: 16.8M blocks on a 2.8K
 * prompt and 8x redundant key dequantization. This header keeps the same
 * score layout but computes a 16-slot x 8-head tile per warp:
 *
 *   A = the row's 16 selected keys   (M = slot, K = 256, f16 in shared)
 *   B = the 8 query heads of a KV head (K = 256, N = 8, f16 in registers)
 *   D = 16 x 8 scores, one m16n8k16 per 16 K values
 *
 * Both operands are rounded to f16 (11 significand bits). The query is F32
 * from RMSNorm+RoPE and the keys are q8_0 (8-bit) or F32 rows, so the
 * score error is the rounding of a 256-term dot, not a change of the dot:
 * measured at 2.4e-3 to 3.4e-3 on the 8K shape, against a score scale of
 * about 1 (DS4_QWEN4_QSA_MMA=2 prints the per-launch diff). The kernel is
 * on by default; DS4_QWEN4_QSA_MMA=0 restores the scalar gqa8 kernel for an
 * A/B.
 *
 * Measured on the RTX 4070 SUPER, ctx 8192, chunk 4096, pool 2560, three
 * greedy requests: 1,302 / 1,324 / 1,280 tok/s prefill against the scalar
 * arm's 1,183 / 1,177 / 1,165 (about +10%). At ctx 131072 the chunk is 256
 * and attention is no longer the top block, so the gain there is within
 * noise.
 *
 * The mma, ldmatrix and swizzle are the Gemma-4 attention primitives,
 * copied rather than shared because that header also carries the Gemma-4
 * kernels: g4_mma_ldsm4 (cuda/gemma4_attn_mma.cuh:52-62), g4_mma_mma_h
 * (:88-92), g4_mma_swz (:40-46). The B fragment layout and the
 * [row g, row g+8] x [col, col+8] A order are the ones Gemma-4 and
 * glm_vq_flash.cuh use. */

enum { Q4_QSA_MMA_D = 256u, Q4_QSA_MMA_WARPS = 4u, Q4_QSA_MMA_SLOTS = 16u };

__device__ __forceinline__ uint32_t q4_qsa_swz(uint32_t key, uint32_t chunk,
                                               uint32_t dim) {
    /* Same 16-byte-chunk XOR as g4_mma_swz: the eight rows one ldmatrix
     * reads land on eight distinct bank groups. */
    return key * dim + ((chunk ^ (key & 7u)) << 3);
}

__device__ __forceinline__ void q4_qsa_ldsm4(uint32_t *r, const void *p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void q4_qsa_mma(float *d, const uint32_t *a,
                                           uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q4_qsa_pack(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&v);
}

/* Eight Q8_0 values of one row as eight f16: the block scale times the
 * int8 codes, the same arithmetic as qwen4exp_q8_cache_value
 * (ds4_cuda.cu:11038-11043), rounded once to f16. */
__device__ __forceinline__ uint4 q4_qsa_q8x8(const cuda_block_q8_0 *base,
                                             uint32_t blocks_per_row,
                                             uint32_t row, uint32_t col) {
    const cuda_block_q8_0 *b = base + (uint64_t)row * blocks_per_row +
                               (col >> 5u);
    const float d = __half2float(__ushort_as_half(b->d));
    const int8_t *q = b->qs + (col & 31u);
    const __half2 h0 = __floats2half2_rn(d * (float)q[0], d * (float)q[1]);
    const __half2 h1 = __floats2half2_rn(d * (float)q[2], d * (float)q[3]);
    const __half2 h2 = __floats2half2_rn(d * (float)q[4], d * (float)q[5]);
    const __half2 h3 = __floats2half2_rn(d * (float)q[6], d * (float)q[7]);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

__device__ __forceinline__ uint4 q4_qsa_f32x8(const float *src) {
    const __half2 h0 = __floats2half2_rn(src[0], src[1]);
    const __half2 h1 = __floats2half2_rn(src[2], src[3]);
    const __half2 h2 = __floats2half2_rn(src[4], src[5]);
    const __half2 h3 = __floats2half2_rn(src[6], src[7]);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

/* One (row, KV head) per block; four warps cover 64 slots per pass over the
 * row's selection, all passes reusing the block's query fragment. */
__global__ void __launch_bounds__(Q4_QSA_MMA_WARPS * 32u, 1)
qwen4exp_qsa_scores_mma_kernel(
        float *scores, const float *query, const void *k_cache,
        const int32_t *selected, const uint32_t *counts,
        uint32_t rows, uint32_t selected_cap, uint32_t cache_cap,
        uint32_t kv_q8) {
    constexpr uint32_t D = Q4_QSA_MMA_D;
    constexpr uint32_t SLOTS = Q4_QSA_MMA_SLOTS;
    constexpr uint32_t WARPS = Q4_QSA_MMA_WARPS;

    __shared__ __align__(16) __half qs[8u * D];      /* 8 heads, 8 KiB */
    __shared__ __align__(16) __half ks[WARPS][SLOTS * D]; /* 32 KiB */

    const uint32_t row = blockIdx.x;
    const uint32_t kv_head = blockIdx.y;
    if (row >= rows || kv_head >= 2u) { return; }
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    /* The 8 query heads of this KV head, staged once for every pass. */
    const float *qsrc = query + ((uint64_t)row * 16u + kv_head * 8u) * D;
    for (uint32_t i = tid; i < 8u * D; i += WARPS * 32u) {
        qs[i] = __float2half_rn(qsrc[i]);
    }
    __syncthreads();

    /* B fragments: B[k][n] = q[head n][k], the two K rows per register. */
    const uint32_t n = lane >> 2;
    const uint32_t pair = (lane & 3u) * 2u;
    uint32_t qb[D / 16u][2];
#pragma unroll
    for (uint32_t k = 0; k < D / 16u; k++) {
        const uint32_t col = k * 16u + pair;
        const __half *qr = qs + n * D;
        qb[k][0] = *reinterpret_cast<const uint32_t *>(qr + col);
        qb[k][1] = *reinterpret_cast<const uint32_t *>(qr + col + 8u);
    }

    const uint32_t count = counts[row] < selected_cap
        ? counts[row] : selected_cap;
    const uint32_t slot_key = lane & 15u;
    const uint32_t chunk_half = lane >> 4;
    const uint32_t count_blocks = 512u >> 5u;
    __half *dst = ks[warp];

    for (uint32_t base = warp * SLOTS; base < count; base += WARPS * SLOTS) {
        const uint32_t slot = base + slot_key;
        const bool valid = slot < count;
        const int32_t token = valid
            ? selected[(uint64_t)row * selected_cap + slot] : -1;
        const bool ok = valid && token >= 0 && (uint32_t)token < cache_cap;
        const uint32_t tok = ok ? (uint32_t)token : 0u;

        /* 16 keys x 256 values: two lanes per key, 16 chunks each. A lane
         * whose key is masked stages zeros; the score is masked on write. */
#pragma unroll
        for (uint32_t c = 0; c < 16u; c++) {
            const uint32_t chunk = chunk_half * 16u + c;
            const uint32_t col = chunk * 8u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                if (kv_q8) {
                    v = q4_qsa_q8x8((const cuda_block_q8_0 *)k_cache,
                                    count_blocks, tok,
                                    (kv_head * D) + col);
                } else {
                    v = q4_qsa_f32x8(
                        (const float *)k_cache +
                        (uint64_t)tok * 512u + (uint64_t)kv_head * D + col);
                }
            }
            *reinterpret_cast<uint4 *>(dst + q4_qsa_swz(slot_key, chunk, D)) = v;
        }
        __syncwarp();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k = 0; k < D / 16u; k++) {
            uint32_t a[4];
            const uint32_t mat = lane >> 3;
            const uint32_t krow = (mat & 1u) * 8u + (lane & 7u);
            const uint32_t chunk = k * 2u + (mat >> 1);
            q4_qsa_ldsm4(a, dst + q4_qsa_swz(krow, chunk, D));
            q4_qsa_mma(acc, a, qb[k][0], qb[k][1]);
        }

        /* D = 16 slots x 8 heads: lane holds rows g and g+8, two columns.
         * A partial last tile runs past count, and with count within 15 of
         * selected_cap the tail rows of the slice are past its end: writing
         * them would land in the next head's slice (or past the tensor), so
         * the write is bounded to this head's own row. */
        const uint32_t slot_a = base + (lane >> 2);
        const uint32_t slot_b = slot_a + 8u;
        const uint32_t head_a = kv_head * 8u + (lane & 3u) * 2u;
        const float scale = 0.0625f;
        const float lo_a = slot_a < count ? acc[0] * scale : -INFINITY;
        const float hi_a = slot_a < count ? acc[1] * scale : -INFINITY;
        const float lo_b = slot_b < count ? acc[2] * scale : -INFINITY;
        const float hi_b = slot_b < count ? acc[3] * scale : -INFINITY;
        float *out = scores + ((uint64_t)row * 16u + head_a) * selected_cap;
        if (slot_a < selected_cap) { out[slot_a] = lo_a; }
        if (slot_b < selected_cap) { out[slot_b] = lo_b; }
        out = scores + ((uint64_t)row * 16u + head_a + 1u) * selected_cap;
        if (slot_a < selected_cap) { out[slot_a] = hi_a; }
        if (slot_b < selected_cap) { out[slot_b] = hi_b; }
        __syncwarp();
    }
}

/* Diagnostic (DS4_QWEN4_QSA_MMA=2): the largest disagreement between the
 * tensor-core scores and the scalar gqa8 scores for the same inputs. */
__global__ void qwen4exp_qsa_scores_diff_kernel(
        const float *a, const float *b, uint64_t n, float *stats) {
    __shared__ float smax[256];
    __shared__ uint32_t sbad[256];
    float best = 0.0f;
    uint32_t bad = 0u;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float av = a[i], bv = b[i];
        const bool a_inf = isinf(av), b_inf = isinf(bv);
        if (a_inf || b_inf) {
            /* Both masked is agreement; a one-sided mask is a mismatch. */
            if (a_inf != b_inf) { bad++; }
            continue;
        }
        const float d = fabsf(av - bv);
        best = fmaxf(best, d);
        if (!(d <= 1e-3f)) { bad++; }
    }
    smax[threadIdx.x] = best;
    sbad[threadIdx.x] = bad;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) {
            smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
            sbad[threadIdx.x] += sbad[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        stats[0] = smax[0];
        stats[1] = (float)sbad[0];
    }
}

#endif
