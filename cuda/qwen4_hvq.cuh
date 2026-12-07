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
 * enough for decode and for chunked prefill at the VQ byte volume; a tiled
 * gather GEMM is the next step when prefill is measured.
 *
 * Q4HVQ_KERNEL_TEST keeps the file to the device pieces so a standalone
 * harness can launch the kernels without the ds4 host API. */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>
#include "glm_vq.cuh"

enum {
    Q4HVQ_EXPERTS = 256,
    Q4HVQ_MATS = 3 * Q4HVQ_EXPERTS,
    Q4HVQ_VECTOR = 8,
    Q4HVQ_ROWS = 4,
    Q4HVQ_THREADS = 256,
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

#ifndef Q4HVQ_KERNEL_TEST

extern "C" int ds4_gpu_qwen4_hvq_plan(ds4_gpu_tensor **out,
        const void *model_map, uint64_t model_size,
        const ds4_qwen4_hvq_source *sources, uint32_t count,
        uint32_t layers) {
    if (!out || !model_map || !sources || layers == 0u || layers > 64u ||
        count == 0u || model_size == 0u) {
        return 0;
    }
    *out = NULL;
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
    const uint64_t bytes = (uint64_t)layers * sizeof(q4hvq_layer);
    ds4_gpu_tensor *plan = ok ? ds4_gpu_tensor_alloc(bytes) : NULL;
    if (plan && !ds4_gpu_tensor_write(plan, 0u, host, bytes)) {
        ds4_gpu_tensor_free(plan);
        plan = NULL;
    }
    free(host);
    if (!plan) { return 0; }
    *out = plan;
    return 1;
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
    const uint64_t blocks = (total_rows + Q4HVQ_ROWS - 1u) / Q4HVQ_ROWS;
    q4hvq_gate_up_kernel<<<(uint32_t)blocks, Q4HVQ_THREADS, 0,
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
    const uint64_t blocks = (total_rows + Q4HVQ_ROWS - 1u) / Q4HVQ_ROWS;
    q4hvq_down_kernel<<<(uint32_t)blocks, Q4HVQ_THREADS, 0,
                        ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr,
        (const int32_t *)ids->ptr, (const q4hvq_layer *)plan->ptr, layer,
        out_dim, total_rows);
    return cuda_ok(cudaGetLastError(), "qwen4 hvq down");
}

#endif /* Q4HVQ_KERNEL_TEST */
#endif
