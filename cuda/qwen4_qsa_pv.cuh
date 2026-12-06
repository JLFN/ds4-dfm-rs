#ifndef DS4_QWEN4_QSA_PV_CUH
#define DS4_QWEN4_QSA_PV_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

/* q4_qsa_swz, q4_qsa_ldsm4, q4_qsa_mma and the q8/f32 eight-value readers
 * are the score tile's helpers; this header is included after it. */
#include "qwen4_qsa_mma.cuh"

/* Qwen4-35B QSA P times V on tensor cores (Phase E).
 *
 * The scalar value reduction
 * (ds4_cuda.cu, qwen4exp_qsa_attention_reduce_kernel:11288-11343, value
 * loop:11326-11335) walks every selected slot once per (query, dim) in
 * f32. This header keeps the same softmax and sigmoid gate but folds the
 * selected-slot reduction into m16n8k16 f16 MMAs, reusing the f16 helpers
 * and mirroring the staging of the score tile (cuda/qwen4_qsa_mma.cuh:101-211).
 *
 * Geometry, one CTA per selected row, 8 warps (256 threads):
 *
 *   A = P         16 query rows x 16 selected slots   (f16, K = slots)
 *   B = V          16 selected slots x 8 output dims   (f16, col-major)
 *   D = out        16 query rows x 8 output dims, f32 accumulate
 *
 * Why 16 queries by 2 KV. The artifact has 16 query heads over 2 KV heads
 * (8 queries share each KV head's V). A 16-slot K-chunk of a row has one
 * P matrix for all 16 query heads, so the M rows of one m16n8k16 carry
 * both KV heads: rows 0-7 are KV head 0's queries, rows 8-15 are KV head
 * 1's. A single A fragment therefore serves both KV heads, and the B
 * fragment is V of one KV head at a time. The MMA still produces all 16
 * rows; the 8 rows of the other KV head are computed against the wrong V
 * and dropped in the epilogue. Warps 0-3 own KV head 0 and warps 4-7 own
 * KV head 1, each warp packing 64 of its KV head's 256 dims as 8 n8 tiles
 * (o[8][4] below), the same per-warp slice the Gemma-4 split PV loop uses
 * (cuda/gemma4_attn_split_mma.cuh:236-260).
 *
 * Masking enters twice and both are needed. A slot at or past counts[row]
 * is written as P = 0 and V = 0, so the partial last K-chunk adds nothing
 * (the same slot bound the scalar loop applies at :11326). A selected
 * token that is negative or past cache_cap is written as V = 0; the score
 * kernel already stamped -INFINITY on that slot (gqa8 kernel:11233-11240),
 * so its softmax weight is 0 as well. A row whose count is 0 is zeroed
 * outright, matching the scalar inv_sum of 0.
 *
 * The gate is applied exactly as the scalar reduce at :11337-11341.
 * Operands are rounded to f16 (11 significand bits), so the result is a
 * parity path, not a bit-identical one: P and V each round once. */

enum {
    Q4_QSA_PV_HEADS = 16u,
    Q4_QSA_PV_KV_HEADS = 2u,
    Q4_QSA_PV_D = 256u,
    Q4_QSA_PV_GROUP = 8u,
    Q4_QSA_PV_WARPS = 8u,
    Q4_QSA_PV_THREADS = Q4_QSA_PV_WARPS * 32u,
    Q4_QSA_PV_CHUNK = 16u,
    Q4_QSA_PV_DIMS = Q4_QSA_PV_KV_HEADS * Q4_QSA_PV_D,
    Q4_QSA_PV_DIM_CHUNKS = Q4_QSA_PV_DIMS / 8u,
};

static_assert(Q4_QSA_PV_HEADS * Q4_QSA_PV_CHUNK == Q4_QSA_PV_THREADS,
              "P staging assumes one element per thread");

/* ldmatrix x4 transposed, the B fragment loader of the Gemma-4 split PV
 * loop (cuda/gemma4_attn_mma.cuh:52-62). The staged V tile is [slot][dim],
 * so B (col-major, [slot][dim]) is read through the transposing form. */
__device__ __forceinline__ void q4_qsa_ldsm4_trans(uint32_t *r, const void *p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ float q4_qsa_sigmoid(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x))
                     : expf(x) / (1.0f + expf(x));
}

/* One row per block. The row's selection is walked in 16-slot K-chunks; the
 * softmax weights are normalised once up front (all scores already exist),
 * so the accumulator is a plain sum with no online rescale. */
__global__ void __launch_bounds__(Q4_QSA_PV_THREADS)
qwen4exp_qsa_attention_pv_mma_kernel(
        float *out, float *scores, const float *gate, const void *v_cache,
        const int32_t *selected, const uint32_t *counts,
        uint32_t rows, uint32_t selected_cap, uint32_t cache_cap,
        uint32_t kv_q8) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) { return; }
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t g = lane >> 2u;   /* M row group, A rows g and g + 8 */
    const uint32_t q = lane & 3u;    /* column pair 2q / 2q + 1 */
    const uint32_t count = counts[row] < selected_cap
        ? counts[row] : selected_cap;
    const int32_t *sel = selected + (uint64_t)row * selected_cap;

    __shared__ __align__(16) __half vs[Q4_QSA_PV_CHUNK * Q4_QSA_PV_DIMS];
    __shared__ __align__(16) __half ps[Q4_QSA_PV_HEADS * Q4_QSA_PV_CHUNK];
    __shared__ float inv_sum[Q4_QSA_PV_HEADS];

    if (count == 0u) {
        /* The scalar reduce leaves inv_sum 0, so the whole row is 0. */
        for (uint32_t i = tid; i < Q4_QSA_PV_HEADS * Q4_QSA_PV_D;
             i += Q4_QSA_PV_THREADS) {
            out[(uint64_t)row * Q4_QSA_PV_HEADS * Q4_QSA_PV_D + i] = 0.0f;
        }
        return;
    }

    /* Softmax statistics, then replace the scores with exp(score - max).
     * Warp w owns heads w and w + 8; every lane of a warp sees one head. */
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        const uint32_t head = warp + Q4_QSA_PV_WARPS * pass;
        float *s = scores +
            ((uint64_t)row * Q4_QSA_PV_HEADS + head) * selected_cap;
        float m = -INFINITY;
        for (uint32_t slot = lane; slot < count; slot += 32u) {
            m = fmaxf(m, s[slot]);
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        float sum = 0.0f;
        for (uint32_t slot = lane; slot < count; slot += 32u) {
            /* An all masked head keeps m = -inf; its weights stay 0. */
            const float w = m > -INFINITY ? expf(s[slot] - m) : 0.0f;
            s[slot] = w;
            sum += w;
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0u) {
            inv_sum[head] = sum > 0.0f ? 1.0f / sum : 0.0f;
        }
    }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (uint32_t t = 0u; t < 8u; t++) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; j++) { o[t][j] = 0.0f; }
    }

    const uint32_t kv_head = warp >> 2u;   /* warps 0-3 -> 0, 4-7 -> 1 */
    const uint32_t slice = warp & 3u;      /* 64 output dims per warp */
    const uint32_t mat = lane >> 3u;
    const uint32_t krow = (mat & 1u) * 8u + (lane & 7u);
    const uint32_t kv_blocks = Q4_QSA_PV_DIMS >> 5u;

    for (uint32_t base = 0; base < count; base += Q4_QSA_PV_CHUNK) {
        /* A = P: 16 query rows x 16 slots, plain row-major. The 16-wide
         * row is too narrow for the 8-way XOR swizzle q4_qsa_swz applies
         * (it needs at least 8 chunks per row), so P is staged dense. */
        {
            const uint32_t m = tid >> 4u;
            const uint32_t k = tid & 15u;
            const uint32_t slot = base + k;
            float w = 0.0f;
            if (slot < count) {
                w = scores[((uint64_t)row * Q4_QSA_PV_HEADS + m) *
                           selected_cap + slot];
            }
            ps[m * Q4_QSA_PV_CHUNK + k] = __float2half_rn(w);
        }
        /* B = V: 16 slots x 512 dims (both KV heads), swizzled by 8-value
         * chunk so the eight rows one ldmatrix reads avoid one bank. */
        for (uint32_t i = tid; i < Q4_QSA_PV_CHUNK * Q4_QSA_PV_DIM_CHUNKS;
             i += Q4_QSA_PV_THREADS) {
            const uint32_t slot = i >> 6u;
            const uint32_t chunk = i & 63u;
            const uint32_t dim = chunk * 8u;
            const uint32_t vh = dim >> 8u;
            const uint32_t in_dim = dim & 255u;
            const uint32_t slot_abs = base + slot;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (slot_abs < count) {
                const int32_t token = sel[slot_abs];
                if (token >= 0 && (uint32_t)token < cache_cap) {
                    if (kv_q8) {
                        /* Same q8_0 read as qwen4exp_q8_cache_value
                         * (ds4_cuda.cu:10572-10577), widened to f16. */
                        v = q4_qsa_q8x8((const cuda_block_q8_0 *)v_cache,
                                        kv_blocks, (uint32_t)token,
                                        vh * Q4_QSA_PV_D + in_dim);
                    } else {
                        v = q4_qsa_f32x8(
                            (const float *)v_cache +
                            (uint64_t)(uint32_t)token * Q4_QSA_PV_DIMS +
                            (uint64_t)vh * Q4_QSA_PV_D + in_dim);
                    }
                }
            }
            *reinterpret_cast<uint4 *>(
                vs + q4_qsa_swz(slot, chunk, Q4_QSA_PV_DIMS)) = v;
        }
        __syncthreads();

        /* A fragment from the dense P tile (fragment order is the score
         * tile's A load, qwen4_qsa_mma.cuh:182-188). */
        uint32_t pa[4];
        q4_qsa_ldsm4(pa, ps + krow * Q4_QSA_PV_CHUNK + (mat >> 1u) * 8u);

        const uint32_t bchunk = kv_head * 32u + slice * 8u;
#pragma unroll
        for (uint32_t t = 0u; t < 8u; t += 2u) {
            uint32_t b[4];
            /* Two adjacent n8 dim tiles per ldmatrix x4, as in the Gemma-4
             * split PV loop (gemma4_attn_split_mma.cuh:246-259). */
            const uint32_t chunk = bchunk + t + (mat >> 1u);
            q4_qsa_ldsm4_trans(b, vs + q4_qsa_swz(krow, chunk, Q4_QSA_PV_DIMS));
            q4_qsa_mma(o[t], pa, b[0], b[1]);
            q4_qsa_mma(o[t + 1u], pa, b[2], b[3]);
        }
        __syncthreads();
    }

    /* D = 16 rows x 8 dims: d[0],d[1] are M row g, d[2],d[3] are row g+8.
     * KV head 0 owns rows 0-7, KV head 1 owns rows 8-15, so each warp
     * writes the one row half its KV head owns (head = kv_head*8 + g). */
    const uint32_t head = kv_head * Q4_QSA_PV_GROUP + g;
    const float inv = inv_sum[head];
#pragma unroll
    for (uint32_t t = 0u; t < 8u; t++) {
        const uint32_t d = slice * 64u + t * 8u + 2u * q;
        const uint64_t at = ((uint64_t)row * Q4_QSA_PV_HEADS + head) *
                            Q4_QSA_PV_D + d;
        const float v0 = (kv_head == 0u ? o[t][0] : o[t][2]) * inv;
        const float v1 = (kv_head == 0u ? o[t][1] : o[t][3]) * inv;
        out[at] = v0 * q4_qsa_sigmoid(gate[at]);
        out[at + 1u] = v1 * q4_qsa_sigmoid(gate[at + 1u]);
    }
}

#endif
