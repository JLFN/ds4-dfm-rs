#ifndef DS4_QWEN4_HVQ_CUH
#define DS4_QWEN4_HVQ_CUH

/* Qwen4-35B-A3B hVQ routed experts.
 *
 * The artifact stores one GVQ1 matrix per expert and projection (gate, up,
 * down) and one E4M3 book per stack; gate and up share the book because the
 * checkpoint stored them fused and the emitter partitions the fused stack at
 * the expert midpoint. This header restores the format's own arithmetic:
 * w = bf16(gain * codeword), x = bf16(x), f32 accumulation, the expression
 * cuda/glm_vq.cuh:112-129 defines and cuda/gemma_vq_decode.cuh:74-93 applies.
 *
 * The kernel is one block per few output rows; each thread owns whole 8-wide
 * vectors, so an index is decoded once and used for eight products. That is
 * enough for decode and for chunked prefill at the VQ byte volume. The opt-in
 * DS4_QWEN4_HVQ_MMA=1 path below groups a prefill width by expert and decodes
 * the same weights into bf16 wmma tiles instead; the row kernels stay the
 * default and the fallback.
 *
 * Q4HVQ_KERNEL_TEST keeps the file to the device pieces so a standalone
 * harness can launch the kernels without the ds4 host API. */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "glm_vq.cuh"
#include "glm_vq_decode.cuh"

enum {
    Q4HVQ_EXPERTS = 256,
    Q4HVQ_MATS = 3 * Q4HVQ_EXPERTS,
    Q4HVQ_VECTOR = 8,
    Q4HVQ_ROWS = 4,
    Q4HVQ_THREADS = 256,
    Q4HVQ_WARP_THREADS = 256,
    Q4HVQ_WARP_ROWS = Q4HVQ_WARP_THREADS / 32,
    Q4HVQ_DEC_THREADS = 512,
    Q4HVQ_DEC_WARPS = Q4HVQ_DEC_THREADS / 32,
    Q4HVQ_DEC_BOOK_BYTES = 65536,
    Q4HVQ_DEC_X_ASSIGN = 8,
    Q4HVQ_DEC_SMEM_MAX = Q4HVQ_DEC_BOOK_BYTES +
        Q4HVQ_DEC_X_ASSIGN * 2048 * (uint32_t)sizeof(__nv_bfloat16),
    /* Tiled path: 16-token by 16-output wmma tiles over a 16-wide K chunk,
     * eight warps per CTA, one CTA per expert, the layer's 64 KiB book in
     * shared memory. */
    Q4HVQ_MMA_BM = 16,
    Q4HVQ_MMA_BK = 32,
    Q4HVQ_MMA_THREADS = 256,
    Q4HVQ_MMA_WARPS = 8,
    Q4HVQ_MMA_TILES = 4,
    Q4HVQ_MMA_BOOK_BYTES = 65536,
    Q4HVQ_MMA_A_ELEMS = Q4HVQ_MMA_BM * Q4HVQ_MMA_BK,
    Q4HVQ_MMA_B_ELEMS = Q4HVQ_MMA_BK * 16,
    Q4HVQ_MMA_SMEM_BYTES = Q4HVQ_MMA_BOOK_BYTES +
        Q4HVQ_MMA_TILES * Q4HVQ_MMA_A_ELEMS * 2 +
        Q4HVQ_MMA_WARPS * 2 * Q4HVQ_MMA_B_ELEMS * 2 +
        Q4HVQ_MMA_WARPS * 256 * 4,
};

typedef struct {
    const uint8_t *gain;
    const uint8_t *main;
    const uint8_t *plane;
    const uint8_t *book;
    uint32_t rows, cols, k;
} q4hvq_mat;

typedef struct {
    const uint8_t *book[2];
    q4hvq_mat matrix[Q4HVQ_MATS];
} q4hvq_layer;

/* Host plan and expanded books for the CPU cold-layer path.  The device plan
 * below points cached experts at their device copies; this copy keeps the
 * host pointers for the layers DS4_QWEN4_HVQ_CPU_LAYERS routes to AVX2. */
#include "qwen4_cpu_moe.cuh"

static q4hvq_layer *q4hvq_cpu_plan = NULL;
static uint32_t q4hvq_cpu_plan_layers = 0;
static uint32_t q4hvq_cpu_limit = 0;
static __half *q4hvq_cpu_books[64][2];

__device__ __forceinline__ float q4hvq_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

/* GVQ1 v1 index: two 12-bit indices in three bytes, plus the 13th bit in the
 * plane for k 8192. Same expression as glmvq_restore (cuda/glm_vq.cuh:120). */
__device__ __forceinline__ uint32_t q4hvq_index(const q4hvq_mat &m, uint64_t vector) {
    const uint64_t pair = vector / 2u * 3u;
    uint32_t index = (vector & 1u)
        ? (uint32_t)(m.main[pair + 1] >> 4) | ((uint32_t)m.main[pair + 2] << 4)
        : (uint32_t)m.main[pair] | ((uint32_t)(m.main[pair + 1] & 15u) << 8);
    if (m.plane) {
        index |= ((uint32_t)(m.plane[vector / 8u] >> (vector % 8u)) & 1u) << 12;
    }
    return index;
}

/* One output row dotted over `m.cols` inputs; threads stride over vectors. */
__device__ __forceinline__ float q4hvq_row_dot(const q4hvq_mat &m, uint32_t row,
        const float *x, uint32_t tid, uint32_t nthr) {
    const uint32_t vectors = m.cols / Q4HVQ_VECTOR;
    const uint64_t base = (uint64_t)row * vectors;
    const float gain = __half2float(((const __half *)m.gain)[row]);
    float acc = 0.0f;
    for (uint32_t v = tid; v < vectors; v += nthr) {
        const uint32_t index = q4hvq_index(m, base + v);
        const uint8_t *word = m.book + (uint64_t)index * Q4HVQ_VECTOR;
        const float *in = x + (uint64_t)v * Q4HVQ_VECTOR;
        #pragma unroll
        for (uint32_t d = 0; d < Q4HVQ_VECTOR; d++) {
            const float w = q4hvq_bf16(glmvq_mul(gain, glmvq_e4m3(word[d])));
            const float xv = q4hvq_bf16(in[d]);
            acc = fmaf(w, xv, acc);
        }
    }
    return acc;
}

/* Decode row dot: one warp per output row and a shuffle reduction.  The
 * block-per-four-rows kernel above spends 32 __syncthreads on the same work;
 * at one token the reduction, not the eight FMAs, is the cost.  Each lane
 * owns eight vectors, so the book lookups of one lane overlap. */
__device__ __forceinline__ float q4hvq_warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float q4hvq_row_dot_warp(const q4hvq_mat &m,
        uint32_t row, const float *x, uint32_t lane) {
    const uint32_t vectors = m.cols / Q4HVQ_VECTOR;
    const uint64_t base = (uint64_t)row * vectors;
    const float gain = __half2float(((const __half *)m.gain)[row]);
    float acc = 0.0f;
    for (uint32_t v = lane; v < vectors; v += 32u) {
        const uint32_t index = q4hvq_index(m, base + v);
        const uint8_t *word = m.book + (uint64_t)index * Q4HVQ_VECTOR;
        const float *in = x + (uint64_t)v * Q4HVQ_VECTOR;
        #pragma unroll
        for (uint32_t d = 0; d < Q4HVQ_VECTOR; d++) {
            const float w = q4hvq_bf16(glmvq_mul(gain, glmvq_e4m3(word[d])));
            const float xv = q4hvq_bf16(in[d]);
            acc = fmaf(w, xv, acc);
        }
    }
    return q4hvq_warp_sum(acc);
}

__global__ void q4hvq_gate_up_warp_kernel(float *gate, float *up,
        const float *x, const int32_t *ids, const q4hvq_layer *layers,
        uint32_t layer, uint32_t out_dim, uint32_t n_used,
        uint64_t total_rows) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t r = (uint64_t)blockIdx.x * Q4HVQ_WARP_ROWS + warp;
    if (r >= total_rows) { return; }
    const uint64_t span = (uint64_t)out_dim * 2u;
    const uint64_t assignment = r / span;
    const uint32_t rem = (uint32_t)(r - assignment * span);
    const uint32_t projection = rem / out_dim;
    const uint32_t row = rem - projection * out_dim;
    const int32_t expert = ids[assignment];
    float acc = 0.0f;
    if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
        const q4hvq_mat m =
            layers[layer].matrix[(uint32_t)expert * 3u + projection];
        const float *src =
            x + (uint64_t)(assignment / n_used) * m.cols;
        acc = q4hvq_row_dot_warp(m, row, src, lane);
    }
    if (lane == 0u) {
        (projection ? up : gate)[assignment * out_dim + row] = acc;
    }
}

__global__ void q4hvq_down_warp_kernel(float *out, const float *x,
        const int32_t *ids, const q4hvq_layer *layers, uint32_t layer,
        uint32_t out_dim, uint64_t total_rows) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t r = (uint64_t)blockIdx.x * Q4HVQ_WARP_ROWS + warp;
    if (r >= total_rows) { return; }
    const uint64_t assignment = r / out_dim;
    const uint32_t row = (uint32_t)(r - assignment * out_dim);
    const int32_t expert = ids[assignment];
    float acc = 0.0f;
    if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
        const q4hvq_mat m =
            layers[layer].matrix[(uint32_t)expert * 3u + 2u];
        acc = q4hvq_row_dot_warp(m, row, x + assignment * m.cols, lane);
    }
    if (lane == 0u) {
        out[assignment * out_dim + row] = acc;
    }
}

/* Persistent decode: one CTA per SM stages the layer's 64 KiB book in shared
 * memory once, then its eight warps walk the row list.  A launch-per-row
 * block would re-read the book from L2 for every eight rows; the layer has
 * 8,192 gate/up rows and 16,384 down rows, so the shared copy removes most
 * of that traffic.  This is the GLM VQ decode shape (glm_vq_decode.cuh). */
/* Pair decode: two E4M3 codewords per hardware conversion, gain applied and
 * rounded to bf16, then two f32 fmas on the bf16 x bits.  Same arithmetic as
 * glmvq_decode_word8 (cuda/glm_vq_decode.cuh), kept local so the hVQ header
 * does not pull the whole GLM decode translation unit. */
__device__ __forceinline__ uint32_t q4hvq_scaled_pair(uint32_t bits, float gain) {
    const __half2_raw half = __nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)bits, __NV_E4M3);
    const float2 words = __half22float2(half);
    const __nv_bfloat162_raw value = __floats2bfloat162_rn(
        glmvq_mul(gain, words.x), glmvq_mul(gain, words.y));
    return (uint32_t)value.x | ((uint32_t)value.y << 16);
}

__device__ __forceinline__ float q4hvq_decode_pair(uint32_t word, uint32_t x,
        float gain, float sum) {
    const uint32_t w = q4hvq_scaled_pair(word, gain);
    sum = fmaf(__uint_as_float(w << 16), __uint_as_float(x << 16), sum);
    return fmaf(__uint_as_float(w & 0xffff0000u),
                __uint_as_float(x & 0xffff0000u), sum);
}

__device__ __forceinline__ float q4hvq_decode_word8(uint2 word,
        const uint4 &values, float gain, float sum) {
    sum = q4hvq_decode_pair(word.x, values.x, gain, sum);
    sum = q4hvq_decode_pair(word.x >> 16, values.y, gain, sum);
    sum = q4hvq_decode_pair(word.y, values.z, gain, sum);
    return q4hvq_decode_pair(word.y >> 16, values.w, gain, sum);
}

/* One row's 12-bit stream as three 32-bit words per lane plus the plane
 * words, the GLM VQ decode block layout (glm_vq_decode.cuh:35-66).  A
 * 2048-wide row is 384 bytes of main stream and 32 bytes of plane. */
struct q4hvq_index_block {
    uint32_t a, b, c, plane;
};

__device__ __forceinline__ uint32_t q4hvq_decode_word(
        const q4hvq_index_block &b, uint32_t which) {
    return which == 0u ? b.a : which == 1u ? b.b : b.c;
}

/* This lane's 12-bit index at k-step k, extracted from the block words with
 * the same shuffle/funnel-shift rule the GLM v1 decode uses. */
__device__ __forceinline__ uint32_t q4hvq_block_index(
        const q4hvq_index_block &b, uint32_t k, uint32_t lane,
        uint32_t offset, uint32_t shift) {
    const uint32_t first = k * 12u;
    const uint32_t lr =
        (first & 31u) > 20u ? (first + 31u - lane) / 32u : first / 32u;
    const uint32_t hr = ((first + 1u) & 31u) > 20u
        ? (first + 32u - lane) / 32u
        : (first + 1u) / 32u;
    const uint32_t lo = __shfl_sync(0xffffffffu,
        q4hvq_decode_word(b, lr), first + offset);
    const uint32_t hi = __shfl_sync(0xffffffffu,
        q4hvq_decode_word(b, hr), first + offset + 1u);
    uint32_t index = __funnelshift_r(lo, hi, shift) & 4095u;
    index |= ((__shfl_sync(0xffffffffu, b.plane, k) >> lane) & 1u) << 12;
    return index;
}

__device__ __forceinline__ q4hvq_index_block q4hvq_load_block(
        const q4hvq_mat &m, uint32_t row, uint32_t vectors, uint32_t lane) {
    const uint32_t words = vectors * 3u / 2u / 4u;
    const uint32_t planes = vectors / 32u;
    const uint32_t *main = (const uint32_t *)(m.main +
        (uint64_t)row * vectors * 3u / 2u);
    const uint32_t *plane = m.plane
        ? (const uint32_t *)(m.plane + (uint64_t)row * vectors / 8u)
        : NULL;
    q4hvq_index_block b;
    b.a = lane < words ? main[lane] : 0u;
    b.b = lane + 32u < words ? main[lane + 32u] : 0u;
    b.c = lane + 64u < words ? main[lane + 64u] : 0u;
    b.plane = plane && lane < planes ? plane[lane] : 0u;
    return b;
}

/* Row dot over a bf16 x stage with the block index load. */
__device__ __forceinline__ float q4hvq_row_dot_warp_block(const q4hvq_mat &m,
        uint32_t row, const __nv_bfloat16 *x, uint32_t lane,
        const uint8_t *book) {
    const uint32_t vectors = m.cols / Q4HVQ_VECTOR;
    const uint32_t steps = vectors / 32u;
    const float gain = __half2float(((const __half *)m.gain)[row]);
    const uint32_t offset = lane * 12u / 32u;
    const uint32_t shift = lane * 12u % 32u;
    const q4hvq_index_block block = q4hvq_load_block(m, row, vectors, lane);
    float acc = 0.0f;
    for (uint32_t k = 0u; k < steps; k++) {
        const uint32_t index =
            q4hvq_block_index(block, k, lane, offset, shift);
        const uint2 word = ((const uint2 *)book)[index];
        const uint4 values =
            *((const uint4 *)(x + (uint64_t)(k * 32u + lane) *
                              Q4HVQ_VECTOR));
        acc = q4hvq_decode_word8(word, values, gain, acc);
    }
    return q4hvq_warp_sum(acc);
}

__device__ __forceinline__ float q4hvq_row_dot_warp_book(const q4hvq_mat &m,
        uint32_t row, const float *x, uint32_t lane, const uint8_t *book) {
    const uint32_t vectors = m.cols / Q4HVQ_VECTOR;
    const uint64_t base = (uint64_t)row * vectors;
    const float gain = __half2float(((const __half *)m.gain)[row]);
    float acc = 0.0f;
    for (uint32_t v = lane; v < vectors; v += 32u) {
        const uint32_t index = q4hvq_index(m, base + v);
        // One 8-byte book word, two E4M3 values per hardware conversion, and
        // the same bf16(gain * codeword) / bf16(x) boundary the row kernels
        // use. The pair path is the GLM VQ decode arithmetic.
        const uint2 word = ((const uint2 *)book)[index];
        const float *in = x + (uint64_t)v * Q4HVQ_VECTOR;
        const __nv_bfloat162_raw x01 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162_raw x23 = __floats2bfloat162_rn(in[2], in[3]);
        const __nv_bfloat162_raw x45 = __floats2bfloat162_rn(in[4], in[5]);
        const __nv_bfloat162_raw x67 = __floats2bfloat162_rn(in[6], in[7]);
        const uint4 values = make_uint4(
            (uint32_t)x01.x | ((uint32_t)x01.y << 16),
            (uint32_t)x23.x | ((uint32_t)x23.y << 16),
            (uint32_t)x45.x | ((uint32_t)x45.y << 16),
            (uint32_t)x67.x | ((uint32_t)x67.y << 16));
        acc = q4hvq_decode_word8(word, values, gain, acc);
    }
    return q4hvq_warp_sum(acc);
}

__global__ void q4hvq_gate_up_persist_kernel(float *gate, float *up,
        const float *x, const int32_t *ids, const q4hvq_layer *layers,
        uint32_t layer, uint32_t out_dim, uint32_t n_used, uint32_t in_dim,
        uint64_t total_rows) {
    extern __shared__ __align__(16) uint8_t book_stage[];
    const q4hvq_layer *l = layers + layer;
    const uint4 *src = (const uint4 *)l->book[0];
    uint4 *dst = (uint4 *)book_stage;
    for (uint32_t i = threadIdx.x; i < Q4HVQ_DEC_BOOK_BYTES / 16u;
         i += blockDim.x) {
        dst[i] = src[i];
    }
    const uint32_t assignments = (uint32_t)(total_rows / (2u * out_dim));
    const bool staged = assignments <= Q4HVQ_DEC_X_ASSIGN;
    __nv_bfloat16 *x_stage =
        (__nv_bfloat16 *)(book_stage + Q4HVQ_DEC_BOOK_BYTES);
    if (staged) {
        const uint32_t elems = assignments * in_dim;
        for (uint32_t i = threadIdx.x; i < elems; i += blockDim.x) {
            x_stage[i] = __float2bfloat16_rn(x[i]);
        }
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t span = (uint64_t)out_dim * 2u;
    for (uint64_t r = (uint64_t)blockIdx.x * Q4HVQ_DEC_WARPS + warp;
         r < total_rows; r += (uint64_t)gridDim.x * Q4HVQ_DEC_WARPS) {
        const uint64_t assignment = r / span;
        const uint32_t rem = (uint32_t)(r - assignment * span);
        const uint32_t projection = rem / out_dim;
        const uint32_t row = rem - projection * out_dim;
        const int32_t expert = ids[assignment];
        float acc = 0.0f;
        if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
            const q4hvq_mat m =
                l->matrix[(uint32_t)expert * 3u + projection];
            if (staged) {
                const __nv_bfloat16 *src_x =
                    x_stage + (uint64_t)(assignment / n_used) * in_dim;
                acc = q4hvq_row_dot_warp_block(m, row, src_x, lane,
                                               book_stage);
            } else {
                const float *src_x =
                    x + (uint64_t)(assignment / n_used) * m.cols;
                acc = q4hvq_row_dot_warp_book(m, row, src_x, lane,
                                              book_stage);
            }
        }
        if (lane == 0u) {
            (projection ? up : gate)[assignment * out_dim + row] = acc;
        }
    }
}

__global__ void q4hvq_down_persist_kernel(float *out, const float *x,
        const int32_t *ids, const q4hvq_layer *layers, uint32_t layer,
        uint32_t out_dim, uint32_t in_dim, uint64_t total_rows) {
    extern __shared__ __align__(16) uint8_t book_stage[];
    const q4hvq_layer *l = layers + layer;
    const uint4 *src = (const uint4 *)l->book[1];
    uint4 *dst = (uint4 *)book_stage;
    for (uint32_t i = threadIdx.x; i < Q4HVQ_DEC_BOOK_BYTES / 16u;
         i += blockDim.x) {
        dst[i] = src[i];
    }
    const uint32_t assignments = (uint32_t)(total_rows / out_dim);
    const bool staged = assignments <= Q4HVQ_DEC_X_ASSIGN;
    __nv_bfloat16 *x_stage =
        (__nv_bfloat16 *)(book_stage + Q4HVQ_DEC_BOOK_BYTES);
    if (staged) {
        const uint32_t elems = assignments * in_dim;
        for (uint32_t i = threadIdx.x; i < elems; i += blockDim.x) {
            x_stage[i] = __float2bfloat16_rn(x[i]);
        }
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint64_t r = (uint64_t)blockIdx.x * Q4HVQ_DEC_WARPS + warp;
         r < total_rows; r += (uint64_t)gridDim.x * Q4HVQ_DEC_WARPS) {
        const uint64_t assignment = r / out_dim;
        const uint32_t row = (uint32_t)(r - assignment * out_dim);
        const int32_t expert = ids[assignment];
        float acc = 0.0f;
        if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
            const q4hvq_mat m =
                l->matrix[(uint32_t)expert * 3u + 2u];
            if (staged) {
                const __nv_bfloat16 *src_x =
                    x_stage + (uint64_t)assignment * in_dim;
                acc = q4hvq_row_dot_warp_block(m, row, src_x, lane,
                                               book_stage);
            } else {
                acc = q4hvq_row_dot_warp_book(m, row,
                    x + assignment * m.cols, lane, book_stage);
            }
        }
        if (lane == 0u) {
            out[assignment * out_dim + row] = acc;
        }
    }
}

#ifndef Q4HVQ_KERNEL_TEST
static int q4hvq_persist_ready(void) {
    static int ready = -1;
    if (ready < 0) {
        const int up = cudaFuncSetAttribute(
            (const void *)q4hvq_gate_up_persist_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            Q4HVQ_DEC_SMEM_MAX) == cudaSuccess;
        const int down = cudaFuncSetAttribute(
            (const void *)q4hvq_down_persist_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            Q4HVQ_DEC_SMEM_MAX) == cudaSuccess;
        ready = up && down ? 1 : 0;
        if (!ready) { (void)cudaGetLastError(); }
    }
    return ready;
}

static uint32_t q4hvq_persist_grid(uint64_t rows) {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    if (sms <= 0) { sms = 1; }
    const uint64_t blocks = (rows + Q4HVQ_DEC_WARPS - 1u) / Q4HVQ_DEC_WARPS;
    return (uint32_t)(blocks < (uint64_t)sms ? blocks : (uint64_t)sms);
}
#endif

__device__ __forceinline__ float q4hvq_sum(float value, float *smem) {
    smem[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] += smem[threadIdx.x + s];
        }
        __syncthreads();
    }
    return smem[0];
}

/* Gate and up for one layer: r in [assignments * 2 * out_dim) maps to
 * (assignment, projection, row); projection 0 writes gate, 1 writes up. */
__global__ void q4hvq_gate_up_kernel(float *gate, float *up, const float *x,
        const int32_t *ids, const q4hvq_layer *layers, uint32_t layer,
        uint32_t out_dim, uint32_t n_used, uint64_t total_rows) {
    __shared__ float smem[Q4HVQ_THREADS];
    const uint64_t span = (uint64_t)out_dim * 2u;
    const uint64_t first = (uint64_t)blockIdx.x * Q4HVQ_ROWS;
    for (uint32_t k = 0u; k < Q4HVQ_ROWS; k++) {
        const uint64_t r = first + k;
        if (r >= total_rows) { break; }
        const uint64_t assignment = r / span;
        const uint32_t rem = (uint32_t)(r - assignment * span);
        const uint32_t projection = rem / out_dim;
        const uint32_t row = rem - projection * out_dim;
        const int32_t expert = ids[assignment];
        float acc = 0.0f;
        if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
            const q4hvq_mat m =
                layers[layer].matrix[(uint32_t)expert * 3u + projection];
            const float *src =
                x + (uint64_t)(assignment / n_used) * m.cols;
            acc = q4hvq_row_dot(m, row, src, threadIdx.x, blockDim.x);
        }
        acc = q4hvq_sum(acc, smem);
        if (threadIdx.x == 0u) {
            (projection ? up : gate)[assignment * out_dim + row] = acc;
        }
        __syncthreads();
    }
}

/* Expert down for one layer: r in [assignments * out_dim). */
__global__ void q4hvq_down_kernel(float *out, const float *x,
        const int32_t *ids, const q4hvq_layer *layers, uint32_t layer,
        uint32_t out_dim, uint64_t total_rows) {
    __shared__ float smem[Q4HVQ_THREADS];
    const uint64_t first = (uint64_t)blockIdx.x * Q4HVQ_ROWS;
    for (uint32_t k = 0u; k < Q4HVQ_ROWS; k++) {
        const uint64_t r = first + k;
        if (r >= total_rows) { break; }
        const uint64_t assignment = r / out_dim;
        const uint32_t row = (uint32_t)(r - assignment * out_dim);
        const int32_t expert = ids[assignment];
        float acc = 0.0f;
        if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
            const q4hvq_mat m =
                layers[layer].matrix[(uint32_t)expert * 3u + 2u];
            acc = q4hvq_row_dot(m, row, x + assignment * m.cols,
                                threadIdx.x, blockDim.x);
        }
        acc = q4hvq_sum(acc, smem);
        if (threadIdx.x == 0u) {
            out[assignment * out_dim + row] = acc;
        }
        __syncthreads();
    }
}

/* Group the layer's assignments by expert: offsets[257] and rows[assignments]
 * in the scratch buffers the host sizes to the widest call seen. One block of
 * 256 threads matches the fixed 256-expert table; the ids array is read twice
 * (histogram, scatter), never held. */
__global__ void q4hvq_group_kernel(const int32_t *ids, uint64_t assignments,
        uint32_t *rows, uint32_t *offsets) {
    __shared__ uint32_t count[Q4HVQ_EXPERTS];
    __shared__ uint32_t cursor[Q4HVQ_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < Q4HVQ_EXPERTS) { count[tid] = 0u; }
    __syncthreads();
    for (uint64_t a = tid; a < assignments; a += blockDim.x) {
        const int32_t expert = ids[a];
        if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
            atomicAdd(&count[expert], 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t sum = 0u;
        for (uint32_t e = 0u; e < Q4HVQ_EXPERTS; e++) {
            offsets[e] = sum;
            cursor[e] = sum;
            sum += count[e];
        }
        offsets[Q4HVQ_EXPERTS] = sum;
    }
    __syncthreads();
    for (uint64_t a = tid; a < assignments; a += blockDim.x) {
        const int32_t expert = ids[a];
        if (expert >= 0 && (uint32_t)expert < Q4HVQ_EXPERTS) {
            rows[atomicAdd(&cursor[expert], 1u)] = (uint32_t)a;
        }
    }
}

/* One CTA per expert. Every assignment of that expert is processed in
 * 16-token tiles, and the layer's E4M3 book is staged once in shared memory,
 * so a codeword is decoded once per 16 output products instead of once per
 * product. Weights are bf16(gain * codeword) and activations bf16(x), exactly
 * the row kernels' operands; mma.sync accumulates them in f32. The
 * summation order differs, which is the prefill tile's usual reassociation.
 *
 * DOWN reads the assignment-major SwiGLU rows directly; gate/up read the
 * assignment's token row (assignment / n_used). Gate and up share the book
 * and are accumulated side by side. */
template <bool DOWN, bool EPI>
__global__ void q4hvq_mma_kernel(float *out0, float *out1, const float *x,
        const uint32_t *rows, const uint32_t *offsets,
        const q4hvq_layer *layers, uint32_t layer, uint32_t in_dim,
        uint32_t out_dim, uint32_t n_used) {
    extern __shared__ __align__(16) uint8_t q4hvq_smem[];
    uint8_t *s_book = q4hvq_smem;
    __nv_bfloat16 *s_a =
        (__nv_bfloat16 *)(q4hvq_smem + Q4HVQ_MMA_BOOK_BYTES);
    __nv_bfloat16 *s_b = s_a + Q4HVQ_MMA_TILES * Q4HVQ_MMA_A_ELEMS;
    float *s_c = (float *)(s_b +
        Q4HVQ_MMA_WARPS * 2 * Q4HVQ_MMA_B_ELEMS);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t expert = blockIdx.x;
    const uint32_t begin = offsets[expert];
    const uint32_t end = offsets[expert + 1u];
    if (begin >= end) { return; }

    const uint32_t kchunks = in_dim / Q4HVQ_MMA_BK;
    const uint32_t npasses =
        (out_dim + Q4HVQ_MMA_WARPS * 16u - 1u) / (Q4HVQ_MMA_WARPS * 16u);
    constexpr uint32_t PN = DOWN ? 1u : 2u;
    const uint32_t base_proj = DOWN ? 2u : 0u;
    const uint8_t *book = layers[layer].book[DOWN ? 1u : 0u];
    if (kchunks == 0u || npasses == 0u) { return; }

    for (uint32_t i = tid; i < Q4HVQ_MMA_BOOK_BYTES; i += Q4HVQ_MMA_THREADS) {
        s_book[i] = book[i];
    }
    __syncthreads();

    for (uint32_t base = begin; base < end;
         base += Q4HVQ_MMA_BM * Q4HVQ_MMA_TILES) {
        uint32_t valid[Q4HVQ_MMA_TILES];
        #pragma unroll
        for (uint32_t t = 0u; t < Q4HVQ_MMA_TILES; t++) {
            const uint32_t at = base + t * Q4HVQ_MMA_BM;
            valid[t] = at < end ? ((end - at < Q4HVQ_MMA_BM)
                ? end - at : Q4HVQ_MMA_BM) : 0u;
        }
        for (uint32_t pass = 0u; pass < npasses; pass++) {
            const uint32_t ntile = pass * Q4HVQ_MMA_WARPS + warp;
            const uint32_t row0 = ntile * 16u;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                16, 16, 16, float> acc[Q4HVQ_MMA_TILES][PN];
            #pragma unroll
            for (uint32_t t = 0u; t < Q4HVQ_MMA_TILES; t++) {
                #pragma unroll
                for (uint32_t p = 0u; p < PN; p++) {
                    nvcuda::wmma::fill_fragment(acc[t][p], 0.0f);
                }
            }
            for (uint32_t kc = 0u; kc < kchunks; kc++) {
                __syncthreads();
                #pragma unroll
                for (uint32_t t = 0u; t < Q4HVQ_MMA_TILES; t++) {
                    #pragma unroll
                    for (uint32_t e = tid; e < Q4HVQ_MMA_A_ELEMS;
                         e += Q4HVQ_MMA_THREADS) {
                        const uint32_t row = e / Q4HVQ_MMA_BK;
                        const uint32_t kk = e % Q4HVQ_MMA_BK;
                        float value = 0.0f;
                        if (row < valid[t]) {
                            const uint32_t a =
                                rows[base + t * Q4HVQ_MMA_BM + row];
                            const uint32_t src = DOWN ? a : (a / n_used);
                            value = x[(uint64_t)src * in_dim +
                                      kc * Q4HVQ_MMA_BK + kk];
                        }
                        s_a[t * Q4HVQ_MMA_A_ELEMS + e] =
                            __float2bfloat16_rn(value);
                    }
                }
                #pragma unroll
                for (uint32_t p = 0u; p < PN; p++) {
                    const q4hvq_mat m = layers[layer].matrix[
                        expert * 3u + base_proj + p];
                    const uint32_t vectors = m.cols / Q4HVQ_VECTOR;
                    __nv_bfloat16 *dst =
                        s_b + (warp * 2u + p) * Q4HVQ_MMA_B_ELEMS;
                    /* Two lanes per weight row: each owns two 8-wide GVQ1
                     * vectors, four vectors cover the 32-column chunk, and
                     * the decode is reused by every token tile. */
                    {
                        const uint32_t n = lane >> 1u;
                        const uint32_t half = lane & 1u;
                        const uint32_t out_row = row0 + n;
                        #pragma unroll
                        for (uint32_t q = 0u; q < 2u; q++) {
                            const uint32_t v = half * 2u + q;
                            float w[Q4HVQ_VECTOR];
                            #pragma unroll
                            for (uint32_t d = 0u; d < Q4HVQ_VECTOR; d++) {
                                w[d] = 0.0f;
                            }
                            if (out_row < out_dim) {
                                const uint32_t k0 =
                                    kc * Q4HVQ_MMA_BK +
                                    v * Q4HVQ_VECTOR;
                                const uint32_t index = q4hvq_index(m,
                                    (uint64_t)out_row * vectors +
                                    k0 / Q4HVQ_VECTOR);
                                const uint8_t *word = s_book +
                                    (uint64_t)index * Q4HVQ_VECTOR;
                                if (EPI) {
                                    #pragma unroll
                                    for (uint32_t d = 0u;
                                         d < Q4HVQ_VECTOR; d++) {
                                        w[d] = q4hvq_bf16(
                                            glmvq_e4m3(word[d]));
                                    }
                                } else {
                                    const float g = __half2float(
                                        ((const __half *)m.gain)[out_row]);
                                    #pragma unroll
                                    for (uint32_t d = 0u;
                                         d < Q4HVQ_VECTOR; d++) {
                                        w[d] = q4hvq_bf16(glmvq_mul(g,
                                            glmvq_e4m3(word[d])));
                                    }
                                }
                            }
                            #pragma unroll
                            for (uint32_t d = 0u; d < Q4HVQ_VECTOR; d++) {
                                dst[n * Q4HVQ_MMA_BK +
                                    v * Q4HVQ_VECTOR + d] =
                                    __float2bfloat16_rn(w[d]);
                            }
                        }
                    }
                }
                __syncthreads();
                if (row0 < out_dim) {
                    #pragma unroll
                    for (uint32_t kk = 0u; kk < Q4HVQ_MMA_BK / 16u; kk++) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < Q4HVQ_MMA_TILES; t++) {
                            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                16, 16, 16, __nv_bfloat16,
                                nvcuda::wmma::row_major> a_frag;
                            nvcuda::wmma::load_matrix_sync(a_frag,
                                s_a + t * Q4HVQ_MMA_A_ELEMS + kk * 16u,
                                Q4HVQ_MMA_BK);
                            #pragma unroll
                            for (uint32_t p = 0u; p < PN; p++) {
                                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                    16, 16, 16, __nv_bfloat16,
                                    nvcuda::wmma::col_major> b_frag;
                                nvcuda::wmma::load_matrix_sync(b_frag,
                                    s_b + (warp * 2u + p) * Q4HVQ_MMA_B_ELEMS +
                                    kk * 16u, Q4HVQ_MMA_BK);
                                nvcuda::wmma::mma_sync(acc[t][p], a_frag,
                                    b_frag, acc[t][p]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t t = 0u; t < Q4HVQ_MMA_TILES; t++) {
                if (valid[t] == 0u) { continue; }
                #pragma unroll
                for (uint32_t p = 0u; p < PN; p++) {
                    if (row0 >= out_dim) { break; }
                    nvcuda::wmma::store_matrix_sync(s_c + warp * 256u,
                        acc[t][p], 16, nvcuda::wmma::mem_row_major);
                    __syncwarp();
                    for (uint32_t e = lane; e < 256u; e += 32u) {
                        const uint32_t tt = e >> 4u, col = e & 15u;
                        if (tt >= valid[t]) { continue; }
                        const uint32_t out_col = row0 + col;
                        if (out_col >= out_dim) { continue; }
                        const uint32_t a =
                            rows[base + t * Q4HVQ_MMA_BM + tt];
                        float value = s_c[warp * 256u + e];
                        if (EPI) {
                            const q4hvq_mat m = layers[layer].matrix[
                                expert * 3u + base_proj + p];
                            value *= __half2float(
                                ((const __half *)m.gain)[out_col]);
                        }
                        float *dst = p ? out1 : out0;
                        dst[(uint64_t)a * out_dim + out_col] = value;
                    }
                    __syncwarp();
                }
            }
        }
    }
}

#ifndef Q4HVQ_KERNEL_TEST

/* --- Opt-in tiled path, host side -------------------------------------- */

/* Device book pointers per layer, kept on the host so the GLM decode path can
 * pass the layer's book to its staging kernel without a device readback. */
static const uint8_t *q4hvq_host_books[64][2];
static int q4hvq_experts_device = 0;

static int q4hvq_mma_mode(void) {
    const char *v = getenv("DS4_QWEN4_HVQ_MMA");
    if (!v || !*v) { return 0; }
    return atoi(v);
}

static uint32_t *q4hvq_mma_rows = NULL;
static uint32_t *q4hvq_mma_offsets = NULL;
static uint64_t q4hvq_mma_cap = 0u;

/* Grouping scratch, grown to the widest call seen. The hVQ variant runs on the
 * serial lane; a concurrent second stream would share these buffers, which is
 * why the opt-in path is not offered to banks. */
static int q4hvq_mma_scratch(uint64_t assignments) {
    if (assignments > q4hvq_mma_cap) {
        uint32_t *grown = NULL;
        if (cudaMalloc((void **)&grown,
                (size_t)assignments * sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        if (q4hvq_mma_rows) { (void)cudaFree(q4hvq_mma_rows); }
        q4hvq_mma_rows = grown;
        q4hvq_mma_cap = assignments;
    }
    if (!q4hvq_mma_offsets) {
        if (cudaMalloc((void **)&q4hvq_mma_offsets,
                (Q4HVQ_EXPERTS + 1u) * sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    return 1;
}

template <bool DOWN, bool EPI>
static int q4hvq_mma_ready(void) {
    static int ready = -1;
    if (ready < 0) {
        ready = cudaFuncSetAttribute(
            (const void *)q4hvq_mma_kernel<DOWN, EPI>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)Q4HVQ_MMA_SMEM_BYTES) == cudaSuccess ? 1 : 0;
        if (!ready) { (void)cudaGetLastError(); }
    }
    return ready;
}

/* ------------------------------------------------------- expert slot cache */

/* The Q4K lane's ds4_qwen4_cache.inc shape, applied to GVQ1 blobs: one
 * global LRU pool of expert slots, the experts host-cold in the registered
 * map, and a decode miss fills the selected expert's three blobs into a
 * slot. Instead of a slot id array, the plan entry for that (layer, expert)
 * is rewritten to point at the slot; the existing hVQ kernels keep reading
 * plan[layer].matrix[expert * 3 + proj], so the arithmetic and every kernel
 * stay unchanged. Prefill keeps the mapped path, as the Q4K cache does.
 * Sized by DS4_QWEN4_MOE_CACHE_MIB, the same knob as the Q4K lane. */

#define Q4HVQ_CACHE_MAX_ROWS 2
#define Q4HVQ_CACHE_MAX_USED 32
#define Q4HVQ_CACHE_MAX_LAYERS 64
#define Q4HVQ_CACHE_MAX_MIB (1u << 20)

typedef struct {
    const uint8_t *base;
    uint64_t bytes;
} q4hvq_cache_src;

typedef struct {
    uint64_t gain_rel, main_rel, plane_rel;
    uint32_t rows, cols, k;
} q4hvq_cache_tmpl;

typedef struct q4hvq_slot_cache {
    ds4_gpu_tensor *plan;          /* borrowed from the weights */
    uint32_t layers, n_used;
    uint32_t slots, free_slots;
    uint64_t clock;
    uint64_t gate_stride, up_stride, down_stride;
    ds4_gpu_tensor *gate, *up, *down;
    ds4_gpu_tensor *route_ids;     /* [-1 for a CPU miss] */
    int32_t route_host[Q4HVQ_CACHE_MAX_ROWS * Q4HVQ_CACHE_MAX_USED];
    int miss_cpu;                  /* DS4_QWEN4_MOE_MISS=cpu */
    int32_t *slot_of;              /* [layers * Q4HVQ_EXPERTS] */
    int32_t *key_of;               /* [slots] layer * experts + expert */
    uint64_t *used;                /* [slots] LRU stamp */
    q4hvq_cache_src src[Q4HVQ_CACHE_MAX_LAYERS][Q4HVQ_EXPERTS][3];
    q4hvq_cache_tmpl tmpl[Q4HVQ_CACHE_MAX_LAYERS][3];
    const uint8_t *book[Q4HVQ_CACHE_MAX_LAYERS][2];
    uint64_t hits, misses, evictions, cpu_misses, upload_bytes;
} q4hvq_slot_cache;

static q4hvq_slot_cache *q4hvq_slot_cache_g = NULL;

static uint64_t q4hvq_cache_mib(void) {
    const char *v = getenv("DS4_QWEN4_MOE_CACHE_MIB");
    long mib = v ? strtol(v, NULL, 10) : 0;
    if (mib <= 0) { return 0; }
    if (mib > (long)Q4HVQ_CACHE_MAX_MIB) { mib = Q4HVQ_CACHE_MAX_MIB; }
    return (uint64_t)mib << 20;
}

/* Gemma-4's DS4_GEMMA4_MOE_MISS=cpu policy: once the pool is full, a decode
 * miss is computed by the host instead of evicting a resident slot. */
static int q4hvq_cache_miss_cpu(void) {
    const char *v = getenv("DS4_QWEN4_MOE_MISS");
    return v && strcmp(v, "cpu") == 0;
}

static void q4hvq_cache_free(q4hvq_slot_cache *c) {
    if (!c) { return; }
    const uint64_t total = c->hits + c->misses;
    if (total) {
        fprintf(stderr,
                "ds4: Qwen4 hVQ expert cache: hits %llu misses %llu "
                "cpu %llu evictions %llu (%.1f%% hit), uploaded %.0f MiB\n",
                (unsigned long long)c->hits,
                (unsigned long long)c->misses,
                (unsigned long long)c->cpu_misses,
                (unsigned long long)c->evictions,
                total ? 100.0 * (double)c->hits / (double)total : 0.0,
                (double)c->upload_bytes / 1048576.0);
    }
    ds4_gpu_tensor_free(c->gate);
    ds4_gpu_tensor_free(c->up);
    ds4_gpu_tensor_free(c->down);
    ds4_gpu_tensor_free(c->route_ids);
    free(c->slot_of);
    free(c->key_of);
    free(c->used);
    free(c);
    if (q4hvq_slot_cache_g == c) { q4hvq_slot_cache_g = NULL; }
}

static q4hvq_slot_cache *q4hvq_cache_fail(q4hvq_slot_cache *c) {
    q4hvq_cache_free(c);
    return NULL;
}

static void q4hvq_cache_host_mats(const q4hvq_slot_cache *c, uint32_t layer,
        uint32_t expert, q4hvq_mat mats[3]) {
    for (uint32_t p = 0u; p < 3u; p++) {
        const q4hvq_cache_tmpl *t = &c->tmpl[layer][p];
        const q4hvq_cache_src *s = &c->src[layer][expert][p];
        q4hvq_mat m;
        m.rows = t->rows;
        m.cols = t->cols;
        m.k = t->k;
        m.book = c->book[layer][p == 2u ? 1u : 0u];
        m.gain = s->base + t->gain_rel;
        m.main = s->base + t->main_rel;
        m.plane = t->plane_rel ? s->base + t->plane_rel : NULL;
        mats[p] = m;
    }
}

static void q4hvq_cache_slot_mats(const q4hvq_slot_cache *c, uint32_t layer,
        uint32_t slot, q4hvq_mat mats[3]) {
    for (uint32_t p = 0u; p < 3u; p++) {
        const q4hvq_cache_tmpl *t = &c->tmpl[layer][p];
        const ds4_gpu_tensor *tab = p == 0u ? c->gate
            : p == 1u ? c->up : c->down;
        const uint64_t stride = p == 0u ? c->gate_stride
            : p == 1u ? c->up_stride : c->down_stride;
        const uint8_t *base = (const uint8_t *)tab->ptr +
            (uint64_t)slot * stride;
        q4hvq_mat m;
        m.rows = t->rows;
        m.cols = t->cols;
        m.k = t->k;
        m.book = c->book[layer][p == 2u ? 1u : 0u];
        m.gain = base + t->gain_rel;
        m.main = base + t->main_rel;
        m.plane = t->plane_rel ? base + t->plane_rel : NULL;
        mats[p] = m;
    }
}

/* One plan entry is three adjacent mats; the sync write is below the slot
 * copies in bytes and the route has already synchronized to read the ids. */
static int q4hvq_cache_plan_write(q4hvq_slot_cache *c, uint32_t layer,
        uint32_t expert, const q4hvq_mat mats[3]) {
    const uint64_t off = (uint64_t)layer * sizeof(q4hvq_layer) +
        offsetof(q4hvq_layer, matrix) +
        (uint64_t)expert * 3u * sizeof(q4hvq_mat);
    if (off + 3u * sizeof(q4hvq_mat) > c->plan->bytes) { return 0; }
    return ds4_gpu_tensor_write(c->plan, off, mats,
                                3u * sizeof(q4hvq_mat));
}

static int q4hvq_cache_fill(q4hvq_slot_cache *c, uint32_t layer,
        uint32_t expert, uint32_t slot) {
    for (uint32_t p = 0u; p < 3u; p++) {
        const q4hvq_cache_src *s = &c->src[layer][expert][p];
        ds4_gpu_tensor *tab = p == 0u ? c->gate
            : p == 1u ? c->up : c->down;
        const uint64_t stride = p == 0u ? c->gate_stride
            : p == 1u ? c->up_stride : c->down_stride;
        if (!s->base || s->bytes == 0u || s->bytes > stride ||
            !ds4_gpu_tensor_write_async(tab, (uint64_t)slot * stride,
                                        s->base, s->bytes)) {
            return 0;
        }
    }
    return 1;
}

static int32_t q4hvq_cache_evict(q4hvq_slot_cache *c) {
    uint32_t victim = 0u;
    for (uint32_t s = 1u; s < c->slots; s++) {
        if (c->used[s] < c->used[victim]) { victim = s; }
    }
    const int32_t key = c->key_of[victim];
    if (key >= 0) {
        const uint32_t layer = (uint32_t)key / Q4HVQ_EXPERTS;
        const uint32_t expert = (uint32_t)key % Q4HVQ_EXPERTS;
        q4hvq_mat mats[3];
        q4hvq_cache_host_mats(c, layer, expert, mats);
        if (!q4hvq_cache_plan_write(c, layer, expert, mats)) {
            return -1;
        }
        c->slot_of[key] = -1;
    }
    c->evictions++;
    return (int32_t)victim;
}

static int q4hvq_cache_route(q4hvq_slot_cache *c, uint32_t layer,
        const ds4_gpu_tensor *selected, uint32_t n_rows,
        uint32_t *cpu, uint32_t *ncpu) {
    if (!c || !selected || !c->route_ids || layer >= c->layers ||
        n_rows == 0u || n_rows > Q4HVQ_CACHE_MAX_ROWS ||
        n_rows * c->n_used > Q4HVQ_CACHE_MAX_USED || !cpu || !ncpu) {
        return 0;
    }
    *ncpu = 0u;
    int32_t ids[Q4HVQ_CACHE_MAX_USED];
    const uint64_t id_bytes = (uint64_t)n_rows * c->n_used * sizeof(int32_t);
    if (!ds4_gpu_tensor_read(selected, 0, ids, id_bytes)) { return 0; }
    for (uint32_t row = 0u; row < n_rows; row++) {
        for (uint32_t i = 0u; i < c->n_used; i++) {
            const int32_t e = ids[row * c->n_used + i];
            if (e < 0 || (uint32_t)e >= Q4HVQ_EXPERTS) { return 0; }
            const size_t key = (size_t)layer * Q4HVQ_EXPERTS + (uint32_t)e;
            int32_t s = c->slot_of[key];
            int32_t rid = e;
            if (s < 0) {
                if (c->free_slots > 0u) {
                    s = (int32_t)(--c->free_slots);
                } else if (c->miss_cpu) {
                    /* Gemma's full-pool policy: the host computes this
                     * expert; the GPU lane is -1 and writes nothing. */
                    rid = -1;
                    cpu[(*ncpu)++] = row * c->n_used + i;
                    c->cpu_misses++;
                    c->misses++;
                    c->route_host[row * c->n_used + i] = rid;
                    continue;
                } else {
                    s = q4hvq_cache_evict(c);
                    if (s < 0) { return 0; }
                }
                if (!q4hvq_cache_fill(c, layer, (uint32_t)e, (uint32_t)s)) {
                    return 0;
                }
                q4hvq_mat mats[3];
                q4hvq_cache_slot_mats(c, layer, (uint32_t)s, mats);
                if (!q4hvq_cache_plan_write(c, layer, (uint32_t)e, mats)) {
                    return 0;
                }
                c->slot_of[key] = s;
                c->key_of[s] = (int32_t)key;
                c->misses++;
                for (uint32_t p = 0u; p < 3u; p++) {
                    c->upload_bytes += c->src[layer][(uint32_t)e][p].bytes;
                }
            } else {
                c->hits++;
            }
            c->used[s] = ++c->clock;
            c->route_host[row * c->n_used + i] = rid;
        }
    }
    return ds4_gpu_tensor_write(c->route_ids, 0, c->route_host, id_bytes);
}

static q4hvq_slot_cache *q4hvq_cache_create(ds4_gpu_tensor *plan,
        const q4hvq_layer *host, const ds4_qwen4_hvq_source *sources,
        uint32_t count, uint32_t layers, uint32_t n_used, uint64_t bytes) {
    if (!plan || !host || !sources || bytes == 0u || layers == 0u ||
        layers > Q4HVQ_CACHE_MAX_LAYERS || n_used == 0u ||
        n_used > Q4HVQ_CACHE_MAX_USED ||
        plan->bytes < (uint64_t)layers * sizeof(q4hvq_layer)) {
        return NULL;
    }
    q4hvq_slot_cache *c =
        (q4hvq_slot_cache *)calloc(1u, sizeof(*c));
    if (!c) { return NULL; }
    c->plan = plan;
    c->layers = layers;
    c->n_used = n_used;
    for (uint32_t i = 0u; i < count; i++) {
        const ds4_qwen4_hvq_source s = sources[i];
        if (s.kind != 0u) { continue; }
        if (s.layer >= layers || s.expert >= Q4HVQ_EXPERTS || s.proj > 2u) {
            return q4hvq_cache_fail(c);
        }
        const q4hvq_mat m =
            host[s.layer].matrix[s.expert * 3u + s.proj];
        if (!m.gain || !m.main || m.rows == 0u || m.cols == 0u ||
            s.bytes == 0u) {
            return q4hvq_cache_fail(c);
        }
        c->src[s.layer][s.expert][s.proj].base =
            (const uint8_t *)(m.gain - 128);
        c->src[s.layer][s.expert][s.proj].bytes = s.bytes;
    }
    for (uint32_t l = 0u; l < layers; l++) {
        for (uint32_t p = 0u; p < 3u; p++) {
            const q4hvq_mat m0 = host[l].matrix[p];
            if (!m0.gain || !m0.main || !m0.book ||
                m0.rows == 0u || m0.cols == 0u) {
                return q4hvq_cache_fail(c);
            }
            q4hvq_cache_tmpl *t = &c->tmpl[l][p];
            t->gain_rel = 128u;
            t->main_rel = (uint64_t)(m0.main - m0.gain) + 128u;
            t->plane_rel = m0.plane
                ? (uint64_t)(m0.plane - m0.gain) + 128u : 0u;
            t->rows = m0.rows;
            t->cols = m0.cols;
            t->k = m0.k;
            const uint8_t *layer_book = host[l].book[p == 2u ? 1u : 0u];
            if (!layer_book) { return q4hvq_cache_fail(c); }
            c->book[l][p == 2u ? 1u : 0u] = layer_book;
            for (uint32_t e = 0u; e < Q4HVQ_EXPERTS; e++) {
                const q4hvq_mat m = host[l].matrix[e * 3u + p];
                if (!m.gain || !m.main || m.rows != t->rows ||
                    m.cols != t->cols || m.k != t->k ||
                    (uint64_t)(m.main - m.gain) + 128u != t->main_rel ||
                    (m.plane ? (uint64_t)(m.plane - m.gain) + 128u : 0u) !=
                        t->plane_rel ||
                    c->src[l][e][p].bytes == 0u ||
                    c->src[l][e][p].bytes > (uint64_t)UINT32_MAX) {
                    return q4hvq_cache_fail(c);
                }
            }
        }
    }
    c->gate_stride = 0u;
    c->up_stride = 0u;
    c->down_stride = 0u;
    for (uint32_t l = 0u; l < layers; l++) {
        for (uint32_t e = 0u; e < Q4HVQ_EXPERTS; e++) {
            for (uint32_t p = 0u; p < 3u; p++) {
                const uint64_t b = c->src[l][e][p].bytes;
                if (p == 0u && b > c->gate_stride) { c->gate_stride = b; }
                if (p == 1u && b > c->up_stride) { c->up_stride = b; }
                if (p == 2u && b > c->down_stride) { c->down_stride = b; }
            }
        }
    }
    if (!c->gate_stride || !c->up_stride || !c->down_stride) {
        return q4hvq_cache_fail(c);
    }
    const uint64_t per_slot =
        c->gate_stride + c->up_stride + c->down_stride;
    uint64_t slots = bytes / per_slot;
    const uint64_t cap = (uint64_t)layers * Q4HVQ_EXPERTS;
    if (slots > cap) { slots = cap; }
    if (slots < n_used) {
        fprintf(stderr,
                "ds4: Qwen4 hVQ expert cache: %llu MiB gives %llu slots, "
                "below the top-%u decode minimum (%llu MiB)\n",
                (unsigned long long)(bytes >> 20),
                (unsigned long long)slots, n_used,
                (unsigned long long)((per_slot * n_used) >> 20));
        return q4hvq_cache_fail(c);
    }
    c->slots = (uint32_t)slots;
    c->free_slots = c->slots;
    c->slot_of = (int32_t *)malloc((size_t)layers * Q4HVQ_EXPERTS *
                                   sizeof(c->slot_of[0]));
    c->key_of = (int32_t *)malloc((size_t)c->slots * sizeof(c->key_of[0]));
    c->used = (uint64_t *)calloc(c->slots, sizeof(c->used[0]));
    c->gate = ds4_gpu_tensor_alloc((uint64_t)c->slots * c->gate_stride);
    c->up = ds4_gpu_tensor_alloc((uint64_t)c->slots * c->up_stride);
    c->down = ds4_gpu_tensor_alloc((uint64_t)c->slots * c->down_stride);
    c->route_ids = ds4_gpu_tensor_alloc(
        (uint64_t)Q4HVQ_CACHE_MAX_ROWS * n_used * sizeof(int32_t));
    c->miss_cpu = q4hvq_cache_miss_cpu();
    if (!c->slot_of || !c->key_of || !c->used ||
        !c->gate || !c->up || !c->down || !c->route_ids) {
        fprintf(stderr,
                "ds4: Qwen4 hVQ expert cache: device allocation of %.0f MiB "
                "failed\n",
                (double)per_slot * (double)c->slots / 1048576.0);
        return q4hvq_cache_fail(c);
    }
    for (size_t i = 0u; i < (size_t)layers * Q4HVQ_EXPERTS; i++) {
        c->slot_of[i] = -1;
    }
    for (uint32_t i = 0u; i < c->slots; i++) { c->key_of[i] = -1; }
    fprintf(stderr,
            "ds4: Qwen4 hVQ expert cache: %u slots (global LRU), %.0f MiB, "
            "slot %.0f KiB, miss=%s\n",
            c->slots,
            (double)per_slot * (double)c->slots / 1048576.0,
            (double)per_slot / 1024.0,
            c->miss_cpu ? "cpu" : "evict");
    return c;
}

extern "C" int ds4_gpu_qwen4_hvq_plan(ds4_gpu_tensor **out,
        const void *model_map, uint64_t model_size,
        const ds4_qwen4_hvq_source *sources, uint32_t count,
        uint32_t layers, uint32_t n_used) {
    if (!out || !model_map || !sources || layers == 0u || layers > 64u ||
        count == 0u || model_size == 0u || n_used == 0u ||
        n_used > Q4HVQ_CACHE_MAX_USED) {
        return 0;
    }
    *out = NULL;
    q4hvq_cache_free(q4hvq_slot_cache_g);
    const uint64_t slot_bytes = q4hvq_cache_mib();
    q4hvq_layer *host =
        (q4hvq_layer *)calloc(layers, sizeof(q4hvq_layer));
    if (!host) { return 0; }
    int ok = 1;
    for (uint32_t i = 0u; i < count && ok; i++) {
        const ds4_qwen4_hvq_source s = sources[i];
        if (s.layer >= layers || s.offset > model_size ||
            s.bytes > model_size - s.offset) {
            ok = 0;
            break;
        }
        const char *base = cuda_model_range_ptr(
            model_map, s.offset, s.bytes, "qwen4 hvq weights");
        if (!base) {
            ok = 0;
            break;
        }
        if (s.kind == 1u || s.kind == 2u) {
            host[s.layer].book[s.kind - 1u] = (const uint8_t *)base;
            if (s.layer < 64u) {
                q4hvq_host_books[s.layer][s.kind - 1u] =
                    (const uint8_t *)base;
            }
            continue;
        }
        if (s.kind != 0u || s.expert >= Q4HVQ_EXPERTS || s.proj > 2u) {
            ok = 0;
            break;
        }
        const uint64_t row_vector_bytes =
            (uint64_t)s.rows * ((uint64_t)s.cols * 3u / 16u);
        const uint64_t row_plane_bytes =
            (uint64_t)s.rows * ((uint64_t)s.cols / 64u);
        if (s.gain_rel + (uint64_t)s.rows * 2u > s.bytes ||
            s.main_rel + row_vector_bytes > s.bytes ||
            (s.plane_rel && s.plane_rel + row_plane_bytes > s.bytes)) {
            ok = 0;
            break;
        }
        q4hvq_mat &m = host[s.layer].matrix[s.expert * 3u + s.proj];
        m.gain = (const uint8_t *)base + s.gain_rel;
        m.main = (const uint8_t *)base + s.main_rel;
        m.plane = s.plane_rel ? (const uint8_t *)base + s.plane_rel : NULL;
        m.rows = s.rows;
        m.cols = s.cols;
        m.k = s.k;
    }
    for (uint32_t layer = 0u; layer < layers && ok; layer++) {
        if (!host[layer].book[0] || !host[layer].book[1]) {
            ok = 0;
            break;
        }
        for (uint32_t i = 0u; i < Q4HVQ_MATS; i++) {
            host[layer].matrix[i].book =
                host[layer].book[i % 3u == 2u ? 1u : 0u];
        }
    }
    /* CPU cold-layer split (llama.cpp's -ncmoe shape): keep the host plan and
     * expand the two E4M3 books per layer to FP16.  The device cache below
     * skips these layers so its budget serves only the GPU layers. */
    free(q4hvq_cpu_plan);
    q4hvq_cpu_plan =
        (q4hvq_layer *)malloc((size_t)layers * sizeof(q4hvq_layer));
    if (!q4hvq_cpu_plan) {
        free(host);
        return 0;
    }
    memcpy(q4hvq_cpu_plan, host, (size_t)layers * sizeof(q4hvq_layer));
    q4hvq_cpu_plan_layers = layers;
    for (uint32_t l = 0u; l < layers && ok; l++) {
        for (uint32_t b = 0u; b < 2u; b++) {
            free(q4hvq_cpu_books[l][b]);
            q4hvq_cpu_books[l][b] =
                q4cpu_book_expand(q4hvq_cpu_plan[l].book[b]);
            if (!q4hvq_cpu_books[l][b]) { ok = 0; }
        }
    }
    if (!ok) {
        free(host);
        return 0;
    }
    const char *cpu_env = getenv("DS4_QWEN4_HVQ_CPU_LAYERS");
    long cpu_layers = cpu_env ? strtol(cpu_env, NULL, 10) : 0;
    if (cpu_layers < 0) { cpu_layers = 0; }
    if (cpu_layers > (long)layers) { cpu_layers = layers; }
    q4hvq_cpu_limit = (uint32_t)cpu_layers;
    /* The slot cache keeps every expert host-cold and copies only the two
     * codebooks per layer; the cache fills one expert slot per routed miss.
     * That is the Q4K lane's ds4_qwen4_cache.inc shape. Without the cache,
     * the old static device copy remains: every GVQ1 blob and book once, with
     * the plan pointed at the copies. A CPU layer keeps only its matrices on
     * the host; its two codebooks stay on the card because the GPU prefill
     * reads them by index. DS4_QWEN4_HVQ_EXPERTS=0 keeps the host map; the
     * dense promotion yields to the static experts unless forced. */
    const char *expert_env = getenv("DS4_QWEN4_HVQ_EXPERTS");
    const int static_off = expert_env && expert_env[0] == '0' &&
                           expert_env[1] == '\0';
    const int books_only = slot_bytes > 0u;
    const int want_device = books_only || !static_off;
    if (ok && want_device) {
        uint64_t total = 0u;
        for (uint32_t i = 0u; i < count; i++) {
            if (books_only) {
                if (sources[i].kind == 0u) { continue; }
            } else if (sources[i].kind == 0u &&
                       (uint32_t)sources[i].layer < q4hvq_cpu_limit) {
                continue;
            }
            if (total > UINT64_MAX - sources[i].bytes) {
                ok = 0;
                break;
            }
            total += sources[i].bytes;
        }
        uint64_t budget = total;
        if (!books_only) {
            const char *mib_env = getenv("DS4_QWEN4_HVQ_EXPERT_MIB");
            if (mib_env && mib_env[0]) {
                char *end = NULL;
                const unsigned long long mib = strtoull(mib_env, &end, 10);
                if (end != mib_env && *end == '\0') {
                    budget = (uint64_t)mib << 20;
                    if (budget > total) { budget = total; }
                }
            }
        }
        void *device = NULL;
        if (ok && budget && cudaMalloc(&device, (size_t)budget) == cudaSuccess) {
            uint8_t *at = (uint8_t *)device;
            uint64_t used = 0u;
            for (uint32_t i = 0u; i < count && ok; i++) {
                const ds4_qwen4_hvq_source *s = &sources[i];
                if (books_only) {
                    if (s->kind == 0u) { continue; }
                } else if (s->kind == 0u &&
                           (uint32_t)s->layer < q4hvq_cpu_limit) {
                    continue;
                }
                if (used + s->bytes > budget) { continue; }
                if (cudaMemcpy(at, (const uint8_t *)model_map + s->offset,
                               (size_t)s->bytes,
                               cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    ok = 0;
                    break;
                }
                if (s->kind == 1u || s->kind == 2u) {
                    host[s->layer].book[s->kind - 1u] = at;
                    if (s->layer < 64u) {
                        q4hvq_host_books[s->layer][s->kind - 1u] = at;
                    }
                } else {
                    q4hvq_mat &m =
                        host[s->layer].matrix[s->expert * 3u + s->proj];
                    m.gain = at + s->gain_rel;
                    m.main = at + s->main_rel;
                    m.plane = s->plane_rel ? at + s->plane_rel : NULL;
                }
                at += s->bytes;
                used += s->bytes;
            }
            if (ok && used && books_only) {
                fprintf(stderr,
                        "ds4: Qwen4 hVQ codebooks on device: %.2f of %.2f MiB\n",
                        (double)used / 1048576.0,
                        (double)total / 1048576.0);
            } else if (ok && used) {
                q4hvq_experts_device = 1;
                fprintf(stderr,
                        "ds4: Qwen4 hVQ experts on device: %.2f of %.2f GiB\n",
                        (double)used / 1073741824.0,
                        (double)total / 1073741824.0);
            } else {
                (void)cudaFree(device);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
            fprintf(stderr,
                    "ds4: Qwen4 hVQ experts did not fit; staying host-mapped\n");
        }
    }
    /* The device plan must carry the post-copy book pointers; the CPU plan
     * above was copied before the copy and keeps its host books. */
    for (uint32_t l = 0u; l < layers && ok; l++) {
        for (uint32_t i = 0u; i < Q4HVQ_MATS; i++) {
            host[l].matrix[i].book =
                host[l].book[i % 3u == 2u ? 1u : 0u];
        }
    }
    const uint64_t bytes = (uint64_t)layers * sizeof(q4hvq_layer);
    ds4_gpu_tensor *plan = ok ? ds4_gpu_tensor_alloc(bytes) : NULL;
    if (plan && !ds4_gpu_tensor_write(plan, 0u, host, bytes)) {
        ds4_gpu_tensor_free(plan);
        plan = NULL;
    }
    if (ok && plan && books_only) {
        q4hvq_slot_cache_g = q4hvq_cache_create(
            plan, host, sources, count, layers, n_used, slot_bytes);
        if (!q4hvq_slot_cache_g) { ok = 0; }
    }
    free(host);
    if (!plan || !ok) {
        if (plan) { ds4_gpu_tensor_free(plan); }
        return 0;
    }
    *out = plan;
    return 1;
}

extern "C" void *ds4_gpu_qwen4_hvq_cache(void) {
    return q4hvq_slot_cache_g;
}

extern "C" uint32_t ds4_gpu_qwen4_hvq_cache_layers(const void *cache) {
    const q4hvq_slot_cache *c = (const q4hvq_slot_cache *)cache;
    return c ? c->layers : 0u;
}

extern "C" int ds4_gpu_qwen4_hvq_cache_route(void *cache, uint32_t layer,
        const ds4_gpu_tensor *selected, uint32_t n_rows,
        uint32_t *cpu, uint32_t *ncpu) {
    return q4hvq_cache_route((q4hvq_slot_cache *)cache, layer, selected,
                             n_rows, cpu, ncpu);
}

extern "C" ds4_gpu_tensor *ds4_gpu_qwen4_hvq_cache_ids(void *cache) {
    q4hvq_slot_cache *c = (q4hvq_slot_cache *)cache;
    return c ? c->route_ids : NULL;
}

extern "C" void ds4_gpu_qwen4_hvq_cache_free(void *cache) {
    q4hvq_cache_free((q4hvq_slot_cache *)cache);
}

extern "C" int ds4_gpu_qwen4_hvq_cpu_layers(void) {
    return (int)q4hvq_cpu_limit;
}

/* Decode-only cold-layer MoE on the CPU, mirroring the CUDA row arithmetic.
 * The caller has already routed the token; this writes the layer's
 * assignment-major routed_down rows and leaves the GPU kernels untouched. */
extern "C" int ds4_gpu_qwen4_hvq_cpu_layer(
        ds4_gpu_tensor *down, const ds4_gpu_tensor *input,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights,
        uint32_t layer, uint32_t hidden, uint32_t ff,
        uint32_t n_tokens, uint32_t n_used) {
    if (!down || !input || !ids || !weights ||
        layer >= q4hvq_cpu_plan_layers || hidden == 0u || ff == 0u ||
        n_tokens == 0u || n_used == 0u) {
        return 0;
    }
    const uint64_t in_count = (uint64_t)n_tokens * hidden;
    const uint64_t id_count = (uint64_t)n_tokens * n_used;
    const uint64_t out_count = id_count * hidden;
    if (in_count > UINT64_MAX / sizeof(float) ||
        id_count > UINT64_MAX / sizeof(int32_t) ||
        out_count > UINT64_MAX / sizeof(float) ||
        input->bytes < in_count * sizeof(float) ||
        ids->bytes < id_count * sizeof(int32_t) ||
        weights->bytes < id_count * sizeof(float) ||
        down->bytes < out_count * sizeof(float)) {
        return 0;
    }
    static float *xin, *win, *dout;
    static int32_t *iin;
    static uint64_t cap_in, cap_id, cap_out;
    if (in_count > cap_in) {
        free(xin);
        xin = (float *)malloc((size_t)in_count * sizeof(float));
        cap_in = xin ? in_count : 0u;
    }
    if (id_count > cap_id) {
        free(iin);
        free(win);
        iin = (int32_t *)malloc((size_t)id_count * sizeof(int32_t));
        win = (float *)malloc((size_t)id_count * sizeof(float));
        cap_id = (iin && win) ? id_count : 0u;
    }
    if (out_count > cap_out) {
        free(dout);
        dout = (float *)malloc((size_t)out_count * sizeof(float));
        cap_out = dout ? out_count : 0u;
    }
    if (!xin || !iin || !win || !dout ||
        in_count > cap_in || id_count > cap_id || out_count > cap_out) {
        return 0;
    }
    cudaStream_t s = ds4_current_stream();
    if (cudaStreamSynchronize(s) != cudaSuccess ||
        cudaMemcpyAsync(xin, input->ptr, (size_t)in_count * sizeof(float),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(iin, ids->ptr, (size_t)id_count * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(win, weights->ptr, (size_t)id_count * sizeof(float),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        return 0;
    }
    if (!q4cpu_layer(&q4hvq_cpu_plan[layer], q4hvq_cpu_books[layer],
                     hidden, ff, n_used, iin, win, xin, n_tokens, dout)) {
        return 0;
    }
    if (cudaMemcpyAsync(down->ptr, dout, (size_t)out_count * sizeof(float),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return 0;
    }
    return cudaStreamSynchronize(s) == cudaSuccess;
}

/* Gemma-4's full-pool CPU miss: compute only the listed assignments on the
 * AVX2 pool and overwrite their assignment-major routed_down rows, which the
 * GPU skipped with id -1. The stream is synchronized before the overwrite so
 * the resident lanes' down kernel has finished. */
extern "C" int ds4_gpu_qwen4_hvq_cpu_miss(
        ds4_gpu_tensor *down, const ds4_gpu_tensor *input,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights,
        uint32_t layer, uint32_t hidden, uint32_t ff,
        uint32_t n_tokens, uint32_t n_used,
        const uint32_t *assign, uint32_t count) {
    if (!down || !input || !ids || !weights || !assign || count == 0u ||
        layer >= q4hvq_cpu_plan_layers || hidden == 0u || ff == 0u ||
        n_tokens == 0u || n_tokens > 2u || n_used == 0u ||
        count > n_tokens * n_used) {
        return 0;
    }
    const uint64_t in_count = (uint64_t)n_tokens * hidden;
    const uint64_t id_count = (uint64_t)n_tokens * n_used;
    const uint64_t out_count = (uint64_t)count * hidden;
    if (input->bytes < in_count * sizeof(float) ||
        ids->bytes < id_count * sizeof(int32_t) ||
        weights->bytes < id_count * sizeof(float) ||
        down->bytes < id_count * hidden * sizeof(float)) {
        return 0;
    }
    static float *xin, *win, *dout;
    static int32_t *iin;
    static uint64_t cap_in, cap_id, cap_out;
    if (in_count > cap_in) {
        free(xin);
        xin = (float *)malloc((size_t)in_count * sizeof(float));
        cap_in = xin ? in_count : 0u;
    }
    if (id_count > cap_id) {
        free(iin);
        free(win);
        iin = (int32_t *)malloc((size_t)id_count * sizeof(int32_t));
        win = (float *)malloc((size_t)id_count * sizeof(float));
        cap_id = (iin && win) ? id_count : 0u;
    }
    if (out_count > cap_out) {
        free(dout);
        dout = (float *)malloc((size_t)out_count * sizeof(float));
        cap_out = dout ? out_count : 0u;
    }
    if (!xin || !iin || !win || !dout ||
        in_count > cap_in || id_count > cap_id || out_count > cap_out) {
        return 0;
    }
    cudaStream_t s = ds4_current_stream();
    if (cudaStreamSynchronize(s) != cudaSuccess ||
        cudaMemcpyAsync(xin, input->ptr, (size_t)in_count * sizeof(float),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(iin, ids->ptr, (size_t)id_count * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(win, weights->ptr,
                        (size_t)id_count * sizeof(float),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        return 0;
    }
    if (!q4cpu_miss(&q4hvq_cpu_plan[layer], q4hvq_cpu_books[layer],
                    hidden, ff, n_used, iin, win, xin, n_tokens,
                    assign, count, dout)) {
        return 0;
    }
    for (uint32_t k = 0u; k < count; k++) {
        const uint64_t row = (uint64_t)assign[k] * hidden;
        if (assign[k] >= n_tokens * n_used ||
            cudaMemcpyAsync((uint8_t *)down->ptr +
                                row * sizeof(float),
                            dout + (size_t)k * hidden,
                            (size_t)hidden * sizeof(float),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            return 0;
        }
    }
    return cudaStreamSynchronize(s) == cudaSuccess;
}

extern "C" int ds4_gpu_qwen4_hvq_experts_on_device(void) {
    return q4hvq_experts_device;
}

#ifndef Q4HVQ_KERNEL_TEST
/* The dense skeleton is read on every token; the experts are not.  Copy the
 * merged dense spans to device memory once and publish them over the host
 * map, so only the routed experts stay on the PCIe side.  The whole-map
 * registration that made the plan resolvable also makes these copies cheap
 * (pinned source).  A span that cannot be allocated stays mapped. */
extern "C" int ds4_gpu_qwen4_hvq_promote_dense(
        const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint64_t *sizes, uint32_t count) {
    if (!model_map || model_size == 0 || !offsets || !sizes || count == 0) {
        return 0;
    }
    const char *off_env = getenv("DS4_QWEN4_HVQ_DENSE");
    if (off_env && off_env[0] == '0' && off_env[1] == '\0') { return 0; }
    uint64_t total = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i] > model_size || sizes[i] == 0 ||
            sizes[i] > model_size - offsets[i]) {
            return 0;
        }
        if (total > UINT64_MAX - sizes[i]) { return 0; }
        total += sizes[i];
    }
    uint64_t cap = 4096ull << 20;
    const char *cap_env = getenv("DS4_QWEN4_HVQ_DENSE_MAX_MIB");
    if (cap_env && cap_env[0]) {
        char *end = NULL;
        unsigned long long mib = strtoull(cap_env, &end, 10);
        if (end != cap_env && *end == '\0') { cap = mib << 20; }
    }
    if (total > cap) {
        fprintf(stderr,
                "ds4: Qwen4 hVQ dense weights %.2f GiB exceed the %.2f GiB cap; "
                "staying host-mapped\n",
                (double)total / 1073741824.0, (double)cap / 1073741824.0);
        return 0;
    }
    uint64_t copied = 0;
    uint32_t spans = 0;
    for (uint32_t i = 0; i < count; i++) {
        void *dev = NULL;
        cudaError_t err = cudaMalloc(&dev, (size_t)sizes[i]);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr,
                    "ds4: Qwen4 hVQ dense span %.2f GiB did not fit; "
                    "staying host-mapped\n",
                    (double)sizes[i] / 1073741824.0);
            continue;
        }
        err = cudaMemcpy(dev, (const char *)model_map + offsets[i],
                         (size_t)sizes[i], cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(dev);
            fprintf(stderr,
                    "ds4: Qwen4 hVQ dense span copy failed; staying host-mapped\n");
            continue;
        }
        cuda_model_range nr = {};
        nr.host_base = model_map;
        nr.offset = offsets[i];
        nr.bytes = sizes[i];
        nr.device_ptr = (char *)dev;
        if (!cuda_model_range_publish(nr)) {
            (void)cudaFree(dev);
            continue;
        }
        g_model_range_bytes += sizes[i];
        cuda_mem_note_alloc_src(DS4_MEMC_WEIGHT_SPAN, DS4_MEMD_UNIFIED_DEVICE,
                                sizes[i], sizes[i], model_map);
        if (!g_model_plan_frozen) {
            ds4_gov_publish_use(DS4_GOVC_ENGINE_BOOT, g_model_range_bytes,
                                g_model_range_bytes);
        }
        copied += sizes[i];
        spans++;
    }
    if (copied) {
        fprintf(stderr,
                "ds4: Qwen4 hVQ dense weights on device: %.2f GiB in %u spans\n",
                (double)copied / 1073741824.0, spans);
    }
    return copied == total ? 1 : 0;
}
#endif

/* --- GLM VQ decode reuse (single-token decode only) --------------------
 * The GLM VQ decode kernel is the mature GVQ1 v1 GEMV: one warp per output
 * row, block-staged book, bf16 x, pair E4M3 conversion.  The hVQ container is
 * the same 12-bit + 13th-plane + E4M3 + row-gain format, so the same kernel
 * can serve the 8-expert decode once the plan is packed into its item struct.
 * Opt-in with DS4_QWEN4_HVQ_DECODE=glm until it is measured against the
 * persistent kernel. */
static glmvq_decode_item *q4hvq_glm_items = NULL;
static __nv_bfloat16 *q4hvq_glm_mid = NULL;
static __nv_bfloat16 *q4hvq_glm_down_x = NULL;

static int q4hvq_glm_mode(void) {
    const char *v = getenv("DS4_QWEN4_HVQ_DECODE");
    return v && strcmp(v, "glm") == 0;
}

__global__ void q4hvq_build_items(glmvq_decode_item *items, const int32_t *ids,
        const q4hvq_layer *plan, uint32_t layer, uint32_t n_used) {
    const uint32_t e = threadIdx.x;
    if (e >= n_used || e >= GLMVQ_DEC_USED) { return; }
    const int32_t expert = ids[e];
    if (expert < 0 || (uint32_t)expert >= Q4HVQ_EXPERTS) { return; }
    const q4hvq_mat *mats = (plan + layer)->matrix;
    const q4hvq_mat *g = &mats[(uint32_t)expert * 3u + 0u];
    const q4hvq_mat *u = &mats[(uint32_t)expert * 3u + 1u];
    const q4hvq_mat *d = &mats[(uint32_t)expert * 3u + 2u];
    glmvq_matrix gm;
    gm.main = g->main;
    gm.plane = g->plane;
    gm.book = g->book;
    gm.gain = (const __half *)g->gain;
    gm.rows = g->rows;
    gm.cols = g->cols;
    gm.precision = GLMVQ_E4M3;
    gm.res = NULL;
    gm.res_book = NULL;
    glmvq_matrix um = gm;
    um.main = u->main;
    um.plane = u->plane;
    um.book = u->book;
    um.gain = (const __half *)u->gain;
    um.rows = u->rows;
    um.cols = u->cols;
    glmvq_matrix dm = gm;
    dm.main = d->main;
    dm.plane = d->plane;
    dm.book = d->book;
    dm.gain = (const __half *)d->gain;
    dm.rows = d->rows;
    dm.cols = d->cols;
    items[e].gate = gm;
    items[e].up = um;
    items[e].down = dm;
    items[e].pair = (uint32_t)expert;
}

__global__ void q4hvq_f32_to_bf16(__nv_bfloat16 *dst, const float *src,
        uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { dst[i] = __float2bfloat16_rn(src[i]); }
}

static int q4hvq_glm_ready(void) {
    static int ready = -1;
    if (ready < 0) {
        ready = 0;
        if (cudaMalloc((void **)&q4hvq_glm_items,
                GLMVQ_DEC_USED * sizeof(glmvq_decode_item)) != cudaSuccess ||
            cudaMalloc((void **)&q4hvq_glm_mid,
                GLMVQ_DEC_USED * 2048 * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc((void **)&q4hvq_glm_down_x,
                GLMVQ_DEC_USED * 2048 * sizeof(__nv_bfloat16)) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        const int gu = cudaFuncSetAttribute(
            (const void *)glmvq_decode_gu<13, 16, GLMVQ_DEC_PROOF,
                GLMVQ_GAIN_WEIGHT, 512, GLMVQ_CLAMP_GATE, false, 2048,
                GLMVQ_DEC_FULL>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 69632) == cudaSuccess;
        const int dn = cudaFuncSetAttribute(
            (const void *)glmvq_decode_down<13, 16, GLMVQ_GAIN_WEIGHT, 512,
                false, 2048, GLMVQ_DEC_USED>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 73728) == cudaSuccess;
        ready = gu && dn ? 1 : 0;
        if (!ready) { (void)cudaGetLastError(); }
    }
    return ready;
}

static uint32_t q4hvq_glm_grid(void) {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    return sms > 0 ? (uint32_t)sms : 1u;
}

static int q4hvq_glm_gate_up(ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
        const ds4_gpu_tensor *plan, uint32_t layer, uint32_t n_used) {
    if (!q4hvq_glm_ready() || layer >= 64u ||
        !q4hvq_host_books[layer][0]) {
        return 0;
    }
    q4hvq_build_items<<<1, 32, 0, ds4_current_stream()>>>(
        q4hvq_glm_items, (const int32_t *)ids->ptr,
        (const q4hvq_layer *)plan->ptr, layer, n_used);
    glmvq_decode_gu<13, 16, GLMVQ_DEC_PROOF, GLMVQ_GAIN_WEIGHT, 512,
        GLMVQ_CLAMP_GATE, false, 2048, GLMVQ_DEC_FULL>
        <<<q4hvq_glm_grid(), 16 * 32, 69632, ds4_current_stream()>>>(
        q4hvq_glm_items, (const uint4 *)q4hvq_host_books[layer][0],
        (const float *)x->ptr, q4hvq_glm_mid, 0.0f,
        (float *)gate->ptr, (float *)up->ptr, NULL);
    return cuda_ok(cudaGetLastError(), "qwen4 hvq glm gate/up");
}

static int q4hvq_glm_down(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *plan,
        uint32_t layer, uint32_t in_dim, uint32_t assignments) {
    if (!q4hvq_glm_ready() || layer >= 64u ||
        !q4hvq_host_books[layer][1]) {
        return 0;
    }
    const uint64_t elems = (uint64_t)assignments * in_dim;
    const uint32_t threads = 256;
    const uint32_t blocks = (uint32_t)((elems + threads - 1u) / threads);
    q4hvq_f32_to_bf16<<<blocks, threads, 0, ds4_current_stream()>>>(
        q4hvq_glm_down_x, (const float *)x->ptr, elems);
    q4hvq_build_items<<<1, 32, 0, ds4_current_stream()>>>(
        q4hvq_glm_items, (const int32_t *)ids->ptr,
        (const q4hvq_layer *)plan->ptr, layer, assignments);
    glmvq_decode_down<13, 16, GLMVQ_GAIN_WEIGHT, 512, false, 2048,
        GLMVQ_DEC_USED>
        <<<q4hvq_glm_grid(), 16 * 32, 73728, ds4_current_stream()>>>(
        q4hvq_glm_items, (const uint4 *)q4hvq_host_books[layer][1],
        q4hvq_glm_down_x, (float *)out->ptr, NULL);
    return cuda_ok(cudaGetLastError(), "qwen4 hvq glm down");
}

extern "C" int ds4_gpu_qwen4_hvq_gate_up_tensor(ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
        const ds4_gpu_tensor *plan, uint32_t layer, uint32_t in_dim,
        uint32_t out_dim, uint32_t n_tokens, uint32_t n_used) {
    if (!gate || !up || !x || !ids || !plan || in_dim == 0u ||
        out_dim == 0u || n_tokens == 0u || n_used == 0u) {
        return 0;
    }
    const uint64_t assignments = (uint64_t)n_tokens * n_used;
    const uint64_t total_rows = assignments * out_dim * 2u;
    if (x->bytes < (uint64_t)n_tokens * in_dim * sizeof(float) ||
        ids->bytes < assignments * sizeof(int32_t) ||
        gate->bytes < assignments * out_dim * sizeof(float) ||
        up->bytes < assignments * out_dim * sizeof(float) ||
        total_rows == 0u ||
        total_rows > (uint64_t)0x7fffffff * Q4HVQ_ROWS) {
        return 0;
    }
    const int mode = q4hvq_mma_mode();
    if (q4hvq_glm_mode() && n_tokens == 1u && n_used == GLMVQ_DEC_USED &&
        q4hvq_glm_gate_up(gate, up, x, ids, plan, layer, n_used)) {
        return 1;
    }
    if (mode > 0 && n_tokens >= Q4HVQ_MMA_BM &&
        in_dim % Q4HVQ_MMA_BK == 0u && out_dim % 16u == 0u &&
        q4hvq_mma_scratch(assignments)) {
        q4hvq_group_kernel<<<1, Q4HVQ_EXPERTS, 0, ds4_current_stream()>>>(
            (const int32_t *)ids->ptr, assignments,
            q4hvq_mma_rows, q4hvq_mma_offsets);
        if (cuda_ok(cudaGetLastError(), "qwen4 hvq group")) {
            if (mode >= 2) {
                if (q4hvq_mma_ready<false, true>()) {
                    q4hvq_mma_kernel<false, true><<<Q4HVQ_EXPERTS,
                        Q4HVQ_MMA_THREADS, Q4HVQ_MMA_SMEM_BYTES,
                        ds4_current_stream()>>>(
                        (float *)gate->ptr, (float *)up->ptr,
                        (const float *)x->ptr, q4hvq_mma_rows,
                        q4hvq_mma_offsets, (const q4hvq_layer *)plan->ptr,
                        layer, in_dim, out_dim, n_used);
                    if (cuda_ok(cudaGetLastError(),
                            "qwen4 hvq gate/up mma epi")) {
                        return 1;
                    }
                }
            } else if (q4hvq_mma_ready<false, false>()) {
                q4hvq_mma_kernel<false, false><<<Q4HVQ_EXPERTS,
                    Q4HVQ_MMA_THREADS, Q4HVQ_MMA_SMEM_BYTES,
                    ds4_current_stream()>>>(
                    (float *)gate->ptr, (float *)up->ptr,
                    (const float *)x->ptr, q4hvq_mma_rows,
                    q4hvq_mma_offsets, (const q4hvq_layer *)plan->ptr,
                    layer, in_dim, out_dim, n_used);
                if (cuda_ok(cudaGetLastError(), "qwen4 hvq gate/up mma")) {
                    return 1;
                }
            }
        }
    }
    if (q4hvq_persist_ready()) {
        const uint32_t grid = q4hvq_persist_grid(total_rows);
        const uint32_t assignments = (uint32_t)(total_rows / (2u * out_dim));
        const uint32_t staged = assignments <= Q4HVQ_DEC_X_ASSIGN;
        const uint32_t smem = Q4HVQ_DEC_BOOK_BYTES +
            (staged ? assignments * in_dim * (uint32_t)sizeof(__nv_bfloat16) : 0u);
        q4hvq_gate_up_persist_kernel<<<grid, Q4HVQ_DEC_THREADS,
            smem, ds4_current_stream()>>>(
            (float *)gate->ptr, (float *)up->ptr, (const float *)x->ptr,
            (const int32_t *)ids->ptr, (const q4hvq_layer *)plan->ptr, layer,
            out_dim, n_used, in_dim, total_rows);
        if (cuda_ok(cudaGetLastError(), "qwen4 hvq gate/up persist")) {
            return 1;
        }
    }
    const uint64_t blocks = (total_rows + Q4HVQ_WARP_ROWS - 1u) / Q4HVQ_WARP_ROWS;
    q4hvq_gate_up_warp_kernel<<<(uint32_t)blocks, Q4HVQ_WARP_THREADS, 0,
                                ds4_current_stream()>>>(
        (float *)gate->ptr, (float *)up->ptr, (const float *)x->ptr,
        (const int32_t *)ids->ptr, (const q4hvq_layer *)plan->ptr, layer,
        out_dim, n_used, total_rows);
    return cuda_ok(cudaGetLastError(), "qwen4 hvq gate/up");
}

extern "C" int ds4_gpu_qwen4_hvq_down_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
        const ds4_gpu_tensor *plan, uint32_t layer, uint32_t in_dim,
        uint32_t out_dim, uint32_t assignments) {
    if (!out || !x || !ids || !plan || in_dim == 0u || out_dim == 0u ||
        assignments == 0u) {
        return 0;
    }
    const uint64_t total_rows = (uint64_t)assignments * out_dim;
    if (x->bytes < (uint64_t)assignments * in_dim * sizeof(float) ||
        ids->bytes < (uint64_t)assignments * sizeof(int32_t) ||
        out->bytes < total_rows * sizeof(float) ||
        total_rows == 0u ||
        total_rows > (uint64_t)0x7fffffff * Q4HVQ_ROWS) {
        return 0;
    }
    const int mode = q4hvq_mma_mode();
    if (q4hvq_glm_mode() && assignments == GLMVQ_DEC_USED &&
        q4hvq_glm_down(out, x, ids, plan, layer, in_dim, assignments)) {
        return 1;
    }
    if (mode > 0 && assignments >= Q4HVQ_MMA_WARPS * Q4HVQ_MMA_BM &&
        in_dim % Q4HVQ_MMA_BK == 0u && out_dim % 16u == 0u &&
        q4hvq_mma_scratch(assignments)) {
        q4hvq_group_kernel<<<1, Q4HVQ_EXPERTS, 0, ds4_current_stream()>>>(
            (const int32_t *)ids->ptr, assignments,
            q4hvq_mma_rows, q4hvq_mma_offsets);
        if (cuda_ok(cudaGetLastError(), "qwen4 hvq group")) {
            if (mode >= 2) {
                if (q4hvq_mma_ready<true, true>()) {
                    q4hvq_mma_kernel<true, true><<<Q4HVQ_EXPERTS,
                        Q4HVQ_MMA_THREADS, Q4HVQ_MMA_SMEM_BYTES,
                        ds4_current_stream()>>>(
                        (float *)out->ptr, NULL, (const float *)x->ptr,
                        q4hvq_mma_rows, q4hvq_mma_offsets,
                        (const q4hvq_layer *)plan->ptr, layer, in_dim,
                        out_dim, 1u);
                    if (cuda_ok(cudaGetLastError(),
                            "qwen4 hvq down mma epi")) {
                        return 1;
                    }
                }
            } else if (q4hvq_mma_ready<true, false>()) {
                q4hvq_mma_kernel<true, false><<<Q4HVQ_EXPERTS,
                    Q4HVQ_MMA_THREADS, Q4HVQ_MMA_SMEM_BYTES,
                    ds4_current_stream()>>>(
                    (float *)out->ptr, NULL, (const float *)x->ptr,
                    q4hvq_mma_rows, q4hvq_mma_offsets,
                    (const q4hvq_layer *)plan->ptr, layer, in_dim,
                    out_dim, 1u);
                if (cuda_ok(cudaGetLastError(), "qwen4 hvq down mma")) {
                    return 1;
                }
            }
        }
    }
    if (q4hvq_persist_ready()) {
        const uint32_t grid = q4hvq_persist_grid(total_rows);
        const uint32_t assignments = (uint32_t)(total_rows / out_dim);
        const uint32_t staged = assignments <= Q4HVQ_DEC_X_ASSIGN;
        const uint32_t smem = Q4HVQ_DEC_BOOK_BYTES +
            (staged ? assignments * in_dim * (uint32_t)sizeof(__nv_bfloat16) : 0u);
        q4hvq_down_persist_kernel<<<grid, Q4HVQ_DEC_THREADS,
            smem, ds4_current_stream()>>>(
            (float *)out->ptr, (const float *)x->ptr,
            (const int32_t *)ids->ptr, (const q4hvq_layer *)plan->ptr, layer,
            out_dim, in_dim, total_rows);
        if (cuda_ok(cudaGetLastError(), "qwen4 hvq down persist")) {
            return 1;
        }
    }
    const uint64_t blocks = (total_rows + Q4HVQ_WARP_ROWS - 1u) / Q4HVQ_WARP_ROWS;
    q4hvq_down_warp_kernel<<<(uint32_t)blocks, Q4HVQ_WARP_THREADS, 0,
                             ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr,
        (const int32_t *)ids->ptr, (const q4hvq_layer *)plan->ptr, layer,
        out_dim, total_rows);
    return cuda_ok(cudaGetLastError(), "qwen4 hvq down");
}

#endif /* Q4HVQ_KERNEL_TEST */
#endif
