/* Mistral 5 (Nano / Flash / Mini) CUDA kernels.
 * Ported from pr-1421 (0454c459) ds4_mistral5_cuda.cuh; included once by
 * ds4_cuda.cu beside the other family headers (tree ds4_cuda.cu:49735).
 * Uses the TU's shared helpers: cuda_decode_stream() (ds4_cuda.cu:2199),
 * cuda_ok() (:2583), cuda_resolve_weight_ptr() (:2187), dev_f16_to_f32()
 * (:35574), the cuda_block_* layouts (:96-119) and the IQ2 tables
 * (ds4_iq2_tables_cuda.inc:12). The reference imports dot, scalar, row_bytes,
 * sum and block_sum from qwen4_cuda (pr-1421 ds4_mistral5_cuda.cuh:19-24);
 * this tree has no ds4_qwen4_cuda.cuh, so m5_gpu defines the subset it uses,
 * ported from 0454c459:ds4_qwen4_cuda.cuh:311-520 and :1207-1216.
 * The reference HIP branch (:8-17) is omitted: this tree has no ROCm backend.
 * All kernels and extern "C" ds4_gpu_m5_* entry points keep their reference
 * names and formulas; pr-1421 line ranges are cited at each section.
 *
 * Integration switch: DS4_M5_HAVE_MXFP4_MMQ defaults on and calls
 * cuda_use_mxfp4_mmq() (ds4_cuda.cu, ported from pr-1421
 * ds4_cuda.cu:1286-1311), ds4_mmq_mxfp4_moe_vec(), ds4_mmq_mxfp4_moe() and
 * ds4_mmq_mxfp4_moe_down_sum_vec() (pr-1421
 * ds4_mistral5_cuda.cuh:1147-1200). Off restores the in-file mxfp4_dot2
 * kernels. DS4_M5_HAVE_NETWORK_TP_RANK is off until TP rank lands; single
 * rank is assumed. */

#ifndef DS4_M5_HAVE_MXFP4_MMQ
#define DS4_M5_HAVE_MXFP4_MMQ 1
#endif
#ifndef DS4_M5_HAVE_NETWORK_TP_RANK
#define DS4_M5_HAVE_NETWORK_TP_RANK 0
#endif

namespace m5_gpu {

/* Shared device helpers, ports of 0454c459:ds4_qwen4_cuda.cuh:
 * sum/block_sum (:332-345), row_bytes (:311-326), value/scalar/value4
 * (:360-505) and dot (:1207-1216). Kept inside m5_gpu, no global names. */
__device__ __forceinline__ float sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float *shared) {
    x = sum(x);
    if (!(threadIdx.x & 31)) shared[threadIdx.x / 32] = x;
    __syncthreads();
    float result = 0;
    for (unsigned i = 0; i < blockDim.x / 32; i++) result += shared[i];
    __syncthreads();
    return result;
}

static uint64_t row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
    case 0: return n * 4;
    case 1: case 30: return n * 2;
    case 2: return n % 32 ? 0 : n / 32 * 18;
    case 8: return n % 32 ? 0 : n / 32 * 34;
    case 39: return n % 32 ? 0 : n / 32 * 17;
    case 10: return n % 256 ? 0 : n / 256 * 84;
    case 12: return n % 256 ? 0 : n / 256 * 144;
    case 16: return n % 256 ? 0 : n / 256 * 66;
    default: return 0;
    }
}

/* Reads GGUF value i of a row; references cuda_iq2xxs_grid and
 * cuda_ksigns_iq2xs from the TU's IQ2 tables (ds4_iq2_tables_cuda.inc). */
template<unsigned TYPE>
__device__ __forceinline__ float value(const char *row, unsigned i,
        const uint64_t *grid_table = NULL, const uint8_t *sign_table = NULL) {
    if (TYPE == 0) return ((const float *)row)[i];
    if (TYPE == 1) return __half2float(((const __half *)row)[i]);
    if (TYPE == 30) return __bfloat162float(((const __nv_bfloat16 *)row)[i]);
    if (TYPE == 8) {
        const char *b = row + (i / 32) * 34;
        return __half2float(*(const __half *)b) * (float)((const int8_t *)b)[2 + i % 32];
    }
    if (TYPE == 2) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 18;
        return __half2float(*(const __half *)b) *
            (float)((int)((b[2 + i % 16] >> (4 * (i % 32 / 16))) & 15) - 8);
    }
    if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 17;
        const unsigned q = (b[1 + i % 16] >> (4 * (i % 32 / 16))) & 15;
        const float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0] << 23);
        return (q & 8 ? -levels[q & 7] : levels[q & 7]) * scale;
    }
    if (TYPE == 10) {
        const cuda_block_q2_K *b = (const cuda_block_q2_K *)row + i / 256;
        const unsigned j = i % 256, sc = b->scales[j / 16];
        const unsigned q = (b->qs[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
        return dev_f16_to_f32(b->d) * (sc & 15) * q - dev_f16_to_f32(b->dmin) * (sc >> 4);
    }
    if (TYPE == 12) {
        const cuda_block_q4_K *b = (const cuda_block_q4_K *)row + i / 256;
        const unsigned j = i % 256, group = j / 32;
        unsigned sc, mn;
        if (group < 4) { sc = b->scales[group] & 63; mn = b->scales[group + 4] & 63; }
        else {
            sc = (b->scales[group + 4] & 15) | ((b->scales[group - 4] >> 6) << 4);
            mn = (b->scales[group + 4] >> 4) | ((b->scales[group] >> 6) << 4);
        }
        const unsigned q = (b->qs[j / 64 * 32 + j % 32] >> (4 * (group & 1))) & 15;
        return dev_f16_to_f32(b->d) * sc * q - dev_f16_to_f32(b->dmin) * mn;
    }
    if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row + i / 256;
        const unsigned j = i % 256, group = j / 32, sub = j % 32 / 8;
        const uint16_t *p = b->qs + group * 4;
        const unsigned grid_ids = (unsigned)p[0] | ((unsigned)p[1] << 16);
        const unsigned signs_scale = (unsigned)p[2] | ((unsigned)p[3] << 16);
        const unsigned gi = (grid_ids >> (8 * sub)) & 255, si = (signs_scale >> (7 * sub)) & 127;
        const uint64_t grid = grid_table ? grid_table[gi] : cuda_iq2xxs_grid[gi];
        const unsigned signs = sign_table ? sign_table[si] : cuda_ksigns_iq2xs[si];
        float v = (float)((grid >> (8 * (j & 7))) & 255);
        if (signs & (1u << (j & 7))) v = -v;
        return dev_f16_to_f32(b->d) * (.5f + (signs_scale >> 28)) * .25f * v;
    }
    return 0;
}

__device__ __forceinline__ float scalar(const char *row, unsigned i, unsigned type) {
    switch (type) {
    case 0: return value<0>(row, i);
    case 1: return value<1>(row, i);
    case 2: return value<2>(row, i);
    case 8: return value<8>(row, i);
    case 30: return value<30>(row, i);
    case 39: return value<39>(row, i);
    default: return 0;
    }
}

template<unsigned TYPE>
__device__ __forceinline__ float4 value4(const char *row, unsigned i,
        const uint64_t *grid_table, const uint8_t *sign_table) {
    float4 out;
    float *v = (float *)&out;
    if (TYPE == 1) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        const float2 a = __half22float2(*(__half2 *)&bits.x), b = __half22float2(*(__half2 *)&bits.y);
        out = make_float4(a.x,a.y,b.x,b.y);
    } else if (TYPE == 30) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        out = make_float4(__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xffff0000u),
                          __uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xffff0000u));
    } else if (TYPE == 0) {
        out = *(const float4 *)(row+i*4);
    } else if (TYPE == 8) {
        const char *b = row+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        out = make_float4((float)(int8_t)q[0]*scale,(float)(int8_t)(q[0]>>8)*scale,
                         (float)(int8_t)q[1]*scale,(float)(int8_t)(q[1]>>8)*scale);
    } else if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row+(i/32)*17;
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0]<<23);
        unsigned packed;
        memcpy(&packed,b+1+i%16,4);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned q = (packed>>(k*8+(i%32/16)*4))&15, mag = q&7;
            const float level = mag < 2 ? .5f*mag : __uint_as_float(((mag/2+126)<<23)|((mag&1)<<22));
            v[k] = (q&8 ? -level : level)*scale;
        }
    } else if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row+i/256;
        const unsigned j = i%256, sub = (j%32)/8;
        const uint16_t *p = b->qs+(j/32)*4;
        const unsigned ids = (unsigned)p[0]|((unsigned)p[1]<<16);
        const unsigned ss = (unsigned)p[2]|((unsigned)p[3]<<16);
        const uint64_t grid = grid_table[(ids>>(8*sub))&255];
        const unsigned signs = sign_table[(ss>>(7*sub))&127];
        const float scale = dev_f16_to_f32(b->d)*(.5f+(ss>>28))*.25f;
        /* Apply four signs before conversion. IQ2's nonzero magnitudes keep
         * the packed negations from carrying into neighboring bytes. */
        const unsigned offset = j&7;
        const unsigned bits = (((signs>>offset)&15)*0x00204081u)&0x01010101u;
        const unsigned packed = (((unsigned)(grid>>(8*offset)))^(bits*255u))+bits;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            v[k] = scale*(float)(int8_t)(packed>>(8*k));
        }
    } else if (TYPE == 10 || TYPE == 12) {
        const unsigned j = i%256;
        unsigned sc, mn, qs, shift;
        float d, dm;
        if (TYPE == 10) {
            const cuda_block_q2_K *b = (const cuda_block_q2_K *)row+i/256;
            const unsigned s = b->scales[j/16];
            sc = s&15; mn = s>>4;
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/128)*32+j%32);
            shift = 2*((j%128)/32);
        } else {
            const cuda_block_q4_K *b = (const cuda_block_q4_K *)row+i/256;
            const unsigned group = j/32;
            if (group < 4) { sc = b->scales[group]&63; mn = b->scales[group+4]&63; }
            else {
                sc = (b->scales[group+4]&15)|((b->scales[group-4]>>6)<<4);
                mn = (b->scales[group+4]>>4)|((b->scales[group]>>6)<<4);
            }
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/64)*32+j%32);
            shift = 4*(group&1);
        }
        const float scale = d*sc, offset = dm*mn;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = scale*((qs>>(8*k+shift))&(TYPE == 10 ? 3 : 15))-offset;
    } else {
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = value<TYPE>(row,i+k,grid_table,sign_table);
    }
    return out;
}

template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid = NULL, const uint8_t *signs = NULL) {
    float acc = 0;
    if ((TYPE == 1 || TYPE == 30) && !(n%4) && !((uintptr_t)x&15) && !((uintptr_t)row&7)) {
        for (unsigned i = (threadIdx.x&31)*4; i < n; i += 128) {
            const float4 w = value4<TYPE>(row,i,grid,signs), v = *(const float4 *)(x+i);
            acc += w.x*v.x; acc += w.y*v.y; acc += w.z*v.z; acc += w.w*v.w;
        }
    } else {
        for (unsigned i = threadIdx.x & 31; i < n; i += 32) acc += value<TYPE>(row, i, grid, signs) * x[i];
    }
    return sum(acc);
}

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Mistral 5 weights");
}

static bool has_bytes(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static const uint32_t *g_m5_d_pos0 = NULL;

__device__ __constant__ float m5_mxfp4_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* NVFP4 KV cache helpers mirror the JLFN/llama.cpp reference commit
 * 2b885b18da1864bfde34ae200b8f6569adfabdd0:
 *   block layout: ggml/src/ggml-common.h:224-230 (QK_NVFP4=64,
 *     QK_NVFP4_SUB=16, 36 bytes = 4 UE4M3 scales + 32 packed E2M1 bytes);
 *   quantization: ggml/src/ggml-cuda/cpy-utils.cuh:189-208;
 *   dequantization: ggml/src/ggml-cuda/cpy.cu:127-141;
 *   UE4M3/FP4 conversion: ggml/src/ggml-cuda/common-float.cuh:23-50,66-139.
 * The local vendored cuda/mmq/common.cuh fp32_to_ue4m3 is Blackwell-only, so
 * the generic reference conversion is kept here for sm_89 builds. The
 * reference ue4m3_to_fp32 returns half the E4M3 value and kvalues_mxfp4 is
 * doubled (ggml/src/ggml-common.h:1136-1141); their product is the stored
 * scale times the E2M1 level. */
#define M5_NVFP4_QK 64u
#define M5_NVFP4_SUB 16u
#define M5_NVFP4_BLOCK_BYTES 36u

__device__ __constant__ float m5_nvfp4_values[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ __forceinline__ uint8_t m5_fp32_to_f8_e4m3(float x) {
    const uint8_t sign = (__float_as_uint(x) >> 31) ? 0x80u : 0u;
    x = fabsf(x);
    if (isnan(x)) return (uint8_t)(sign | 0x7Fu);
    if (x == 0.0f) return sign;
    if (isinf(x) || x >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (x < 0.015625f) return (uint8_t)(sign | (uint8_t)__float2int_rn(x * 512.0f));
    int exp = 0;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) { encoded_man = 0; encoded_exp++; }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | (uint8_t)(encoded_exp << 3) | (uint8_t)encoded_man);
}

__device__ __forceinline__ uint8_t m5_fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    return (uint8_t)(m5_fp32_to_f8_e4m3(x) & 0x7Fu);
}

__device__ __forceinline__ float m5_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || (x == 0x7F && x != 0xFF)) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float)man, -9);
    } else {
        raw = ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    }
    return raw / 2.0f;
}

__device__ __forceinline__ uint8_t m5_fp4_e2m1_from_f32(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    const float ax = fabsf(x) * e;
    static constexpr float pos_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int best_i = 0;
    float best_err = fabsf(ax - pos_lut[0]);
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) { best_err = err; best_i = i; }
    }
    return (uint8_t)(best_i | sign_bit);
}

__device__ __forceinline__ void m5_nvfp4_encode_subblock(
        const float *src, uint32_t base, uint32_t dim, uint8_t *block, uint32_t sub) {
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < M5_NVFP4_SUB; ++j) {
        const uint32_t e = base + j;
        const float v = e < dim ? src[e] : 0.0f;
        amax = fmaxf(amax, fabsf(v));
    }
    const uint8_t ue = m5_fp32_to_ue4m3(amax / 6.0f);
    block[sub] = ue;
    const float d_half = m5_ue4m3_to_fp32(ue);
    const float inv_d = d_half > 0.0f ? (0.5f / d_half) : 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < M5_NVFP4_SUB / 2; ++j) {
        const uint32_t e0 = base + j;
        const uint32_t e1 = base + M5_NVFP4_SUB / 2 + j;
        const float x0 = e0 < dim ? src[e0] : 0.0f;
        const float x1 = e1 < dim ? src[e1] : 0.0f;
        const uint8_t c0 = m5_fp4_e2m1_from_f32(x0, inv_d);
        const uint8_t c1 = m5_fp4_e2m1_from_f32(x1, inv_d);
        block[4u + sub * (M5_NVFP4_SUB / 2) + j] = (uint8_t)(c0 | (c1 << 4));
    }
}

__device__ __forceinline__ float m5_nvfp4_dequant_elem(const uint8_t *row, uint32_t elem) {
    const uint32_t blk = elem >> 6;
    const uint32_t rem = elem & 63u;
    const uint32_t sub = rem >> 4;
    const uint32_t in_sub = rem & 15u;
    const uint8_t *b = row + (uint64_t)blk * M5_NVFP4_BLOCK_BYTES;
    const uint8_t q = b[4u + sub * (M5_NVFP4_SUB / 2) + (in_sub & 7u)];
    const uint32_t nib = in_sub >= 8u ? (q >> 4) : (q & 0x0Fu);
    return m5_ue4m3_to_fp32(b[sub]) * m5_nvfp4_values[nib];
}

static int ok_launch(const char *what) {
    return cuda_ok(cudaGetLastError(), what);
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float logsigmoidf(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamp_sqreluf(float x, float clamp_scale) {
    if (clamp_scale > 0.0f) x = clamp_scale * tanhf(x / clamp_scale);
    return x > 0.0f ? x * x : 0.0f;
}

/* 1. Embedding lookup + replicate across n_wr Wide Residual streams
 * (pr-1421 ds4_mistral5_cuda.cuh:70-83). */
__global__ void embed_replicate_kernel(float *R_out, const int32_t *token_ids,
        const char *embd, uint32_t weight_type, uint64_t stride,
        uint32_t T, uint32_t E, uint32_t V, uint32_t WR) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    int32_t id = token_ids[t];
    if (id < 0 || (uint32_t)id >= V) id = 0;
    const float v = scalar(embd + (uint64_t)id * stride, d, weight_type);
    for (uint32_t s = 0; s < WR; s++) {
        R_out[((uint64_t)t * WR + s) * E + d] = v;
    }
}

/* 2. Fused Wide Residual reader + RMSNorm (vectorized float4, 1024 threads)
 * (pr-1421 ds4_mistral5_cuda.cuh:85-156). */
__global__ void wr_read_rms_kernel(float *out, const float *R,
        const float *read_logit, const float *norm_w,
        uint32_t T, uint32_t E, uint32_t WR, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sw[8];
    __shared__ float sh_sum[32];
    if (threadIdx.x < WR) sw[threadIdx.x] = sigmoidf(read_logit[threadIdx.x]);
    __syncthreads();

    const float *Rt = R + (uint64_t)t * WR * E;
    float *yt = out + (uint64_t)t * E;
    float ss = 0.0f;
    if ((E & 3u) == 0u && E <= 4096u * 4u) {
        const uint32_t E4 = E >> 2u;
        const float4 *Rt4 = (const float4 *)Rt;
        const float4 *nw4 = (const float4 *)norm_w;
        float4 *yt4 = (float4 *)yt;
        /* Fast path: when E <= 4 * blockDim.x (covers Nano E=3072/4096, Flash E=4096),
         * keep acc4 in registers to eliminate the yt global write+reread round-trip! */
        if (E4 <= blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t d4 = threadIdx.x;
            if (d4 < E4) {
                for (uint32_t s = 0; s < WR; s++) {
                    const float w = sw[s];
                    const float4 v = Rt4[(uint64_t)s * E4 + d4];
                    acc.x += w * v.x; acc.y += w * v.y;
                    acc.z += w * v.z; acc.w += w * v.w;
                }
                ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            }
            const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
            if (d4 < E4) {
                const float4 nw = nw4[d4];
                yt4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                      acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
            }
            return;
        }
        for (uint32_t d4 = threadIdx.x; d4 < E4; d4 += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0; s < WR; s++) {
                const float w = sw[s];
                const float4 v = Rt4[(uint64_t)s * E4 + d4];
                acc.x += w * v.x; acc.y += w * v.y;
                acc.z += w * v.z; acc.w += w * v.w;
            }
            yt4[d4] = acc;
            ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
        for (uint32_t d4 = threadIdx.x; d4 < E4; d4 += blockDim.x) {
            const float4 acc = yt4[d4];
            const float4 nw = nw4[d4];
            yt4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                  acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
        }
        return;
    }
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < WR; s++) acc += sw[s] * Rt[(uint64_t)s * E + d];
        yt[d] = acc;
        ss += acc * acc;
    }
    const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        yt[d] = yt[d] * inv_rms * norm_w[d];
    }
}

/* 3. Wide Residual writer (+ optional fused u_add)
 * (pr-1421 ds4_mistral5_cuda.cuh:158-181). */
__global__ void wr_write_kernel(float *R, const float *u, const float *u_add,
        const float *write_logit, const float *retain_logit,
        uint32_t T, uint32_t E, uint32_t WR, float max_forget) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    __shared__ float ww[8];
    __shared__ float disc[8];
    if (threadIdx.x == 0) {
        for (uint32_t s = 0; s < WR; s++) {
            ww[s] = 2.0f * sigmoidf(write_logit[s]);
            disc[s] = 1.0f - max_forget * sigmoidf(-retain_logit[s]);
        }
    }
    __syncthreads();
    const float val = u[(uint64_t)t * E + d] + (u_add ? u_add[(uint64_t)t * E + d] : 0.0f);
    float *Rt = R + (uint64_t)t * WR * E;
    for (uint32_t s = 0; s < WR; s++) {
        const uint64_t idx = (uint64_t)s * E + d;
        Rt[idx] = disc[s] * Rt[idx] + ww[s] * val;
    }
}

/* 4. Standalone RMSNorm (pr-1421 ds4_mistral5_cuda.cuh:182-200). */
__global__ void rmsnorm_kernel(float *out, const float *x, const float *w,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(dst_row_offset + t) * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xt[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = xt[d] * inv * w[d];
    }
}

/* 5. LayerNorm with bias (pr-1421 ds4_mistral5_cuda.cuh:201-223). */
__global__ void layernorm_kernel(float *out, const float *x,
        const float *g, const float *b,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, const uint32_t *d_row_off, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t row_off = d_row_off ? *d_row_off : dst_row_offset;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(row_off + t) * D;
    float s1 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) s1 += xt[d];
    const float mean = block_sum(s1, sh_sum) / (float)D;
    float s2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = xt[d] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = (xt[d] - mean) * inv * g[d] + b[d];
    }
}

/* 6. Clamped Squared ReLU in-place
 * (pr-1421 ds4_mistral5_cuda.cuh:225-229). */
__global__ void sqrelu_kernel(float *x, uint32_t count, float clamp_scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = clamp_sqreluf(x[i], clamp_scale);
}

/* pr-1421 ds4_mistral5_cuda.cuh:230-244: MXFP4 MMQ down weighted sum. */
__global__ void moe_down_weighted_sum_kernel(float *out, const float *down_slots,
        const int32_t *top_idx, const float *top_w,
        uint32_t T, uint32_t K, uint32_t LD) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= LD) return;
    float sum = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t slot = t * K + k;
        if (top_idx[slot] >= 0) {
            sum += top_w[slot] * down_slots[(uint64_t)slot * LD + d];
        }
    }
    out[(uint64_t)t * LD + d] = sum;
}

/* pr-1421 ds4_mistral5_cuda.cuh:246-265: capture-safe MMQ down scratch. */
static __attribute__((unused)) float *mmq_down_scratch(size_t need_bytes, cudaStream_t stream) {
    static float *g_ptr[16] = {};
    static size_t g_cap[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return NULL;
    if (g_ptr[dev] && g_cap[dev] >= need_bytes) return g_ptr[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return NULL;
    }
    size_t alloc_bytes = 4u * 1024u * 1024u;
    if (alloc_bytes < need_bytes) alloc_bytes = need_bytes;
    if (g_ptr[dev]) { (void)cudaFree(g_ptr[dev]); g_ptr[dev] = NULL; g_cap[dev] = 0; }
    float *p = NULL;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess || !p) { (void)cudaGetLastError(); return NULL; }
    g_ptr[dev] = p;
    g_cap[dev] = alloc_bytes;
    return p;
}

/* 7. Causal depthwise conv1d + SiLU with rolling history
 * (pr-1421 ds4_mistral5_cuda.cuh:267-291). */
__global__ void conv1d_silu_kernel(float *out, float *hist, float *hist_snap_t0, const float *x,
        const float *cw, uint32_t T, uint32_t C, uint32_t K) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float hbuf[8];
    for (uint32_t j = 0; j < ht; j++) hbuf[j] = hist[(uint64_t)j * C + c];
    const float *wc = cw + (uint64_t)c * K;
    for (uint32_t t = 0; t < T; t++) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; j++) acc += hbuf[j] * wc[j];
        acc += cur * wc[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; j++) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
        if (t == 0u && hist_snap_t0) {
            for (uint32_t j = 0; j < ht; j++) hist_snap_t0[(uint64_t)j * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = hbuf[j];
}

/* 8. Generalized Delta Product (GDP, n_h Householder steps) recurrent scan
 * (pr-1421 ds4_mistral5_cuda.cuh:293-378).
 * One block per v-head; one thread per dv column (blockDim.x = v_head_dim).
 * S[dk, dv] stays resident in registers across all T tokens! */
__global__ void gdp_scan_kernel(float *o_out, float *S_buf, float *S_snap_t0,
        const float *q, const float *k, const float *v,
        const float *dec_raw, const float *beta_raw,
        const float *a_log, const float *dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_d, uint32_t v_d, uint32_t nh, float decay_lb) {
    const uint32_t hv = blockIdx.x;
    const uint32_t dv = threadIdx.x;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = rsqrtf((float)qk_d);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float *Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s_col[128];
    for (uint32_t dk = 0; dk < qk_d; dk++) {
        s_col[dk] = Sh[(uint64_t)dk * v_d + dv];
    }

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];
    __shared__ float red[8];

    for (uint32_t t = 0; t < T; t++) {
        /* 1. Decay gate (clamped lower bound in log-space, applied before u=0) */
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] *= alpha;

        /* 2. nh sequential Householder delta steps */
        for (uint32_t step = 0; step < nh; step++) {
            const float *kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            float kn2 = 0.0f;
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
                const float kv = kt[dk];
                k_sh[dk] = kv;
                kn2 += kv * kv;
            }
            const float kinv = rsqrtf(block_sum(kn2, red) + 1e-6f);
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) k_sh[dk] *= kinv;
            __syncthreads();

            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            float sk = 0.0f;
            for (uint32_t dk = 0; dk < qk_d; dk++) sk += s_col[dk] * k_sh[dk];
            const float delta = beta * (vt - sk);
            for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] += k_sh[dk] * delta;
            __syncthreads();
        }

        /* 3. Query readout */
        const float *qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        float qn2 = 0.0f;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
            const float qv = qt[dk];
            q_sh[dk] = qv;
            qn2 += qv * qv;
        }
        const float qinv = rsqrtf(block_sum(qn2, red) + 1e-6f) * q_scale;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) q_sh[dk] *= qinv;
        __syncthreads();

        float acc = 0.0f;
        for (uint32_t dk = 0; dk < qk_d; dk++) acc += s_col[dk] * q_sh[dk];
        o_out[((uint64_t)t * v_dim) + (uint64_t)hv * v_d + dv] = acc;
        if (t == 0u && S_snap_t0) {
            float *Ssnap = S_snap_t0 + (uint64_t)hv * qk_d * v_d;
            for (uint32_t dk = 0; dk < qk_d; dk++) {
                Ssnap[(uint64_t)dk * v_d + dv] = s_col[dk];
            }
        }
        __syncthreads();
    }

    for (uint32_t dk = 0; dk < qk_d; dk++) {
        Sh[(uint64_t)dk * v_d + dv] = s_col[dk];
    }
}

/* 9. Mamba2 grouped gated RMSNorm: rmsnorm_group(o * silu(gate)) * w
 * (pr-1421 ds4_mistral5_cuda.cuh:379-400). */
__global__ void gdp_gated_rms_kernel(float *out, const float *o, const float *gate,
        const float *w, uint32_t T, uint32_t n_groups, uint32_t group_size, float eps) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || g >= n_groups) return;
    __shared__ float sh_sum[8];
    const uint32_t total = n_groups * group_size;
    const uint64_t base = (uint64_t)t * total + (uint64_t)g * group_size;
    const float *wg = w + (uint64_t)g * group_size;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float v = o[base + i] * siluf(gate[base + i]);
        out[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)group_size + eps);
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        out[base + i] = out[base + i] * inv * wg[i];
    }
}

/* 10. KV cache store (pr-1421 ds4_mistral5_cuda.cuh:401-414). */
__global__ void kv_store_kernel(float *kv_k, float *kv_v,
        const float *k_in, const float *v_in,
        uint32_t T, uint32_t kv_dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= kv_dim) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint64_t dst = (uint64_t)(pos0 + t) * kv_dim + d;
    const uint64_t src = (uint64_t)t * kv_dim + d;
    kv_k[dst] = k_in[src];
    kv_v[dst] = v_in[src];
}

/* 10b. NVFP4 KV cache store (reference cpy-utils.cuh:189-208, cpy.cu:127-141):
 * one thread encodes one 16-value sub-block of K and V into the 36-byte block
 * (4 UE4M3 scales + 32 packed E2M1 bytes). */
__global__ void kv_store_nvfp4_kernel(uint8_t *kv_k, uint8_t *kv_v,
        const float *k_in, const float *v_in,
        uint32_t T, uint32_t kv_dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t subblocks = kv_dim / M5_NVFP4_SUB;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= T * subblocks) return;
    const uint32_t t = gid / subblocks;
    const uint32_t sb = gid % subblocks;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t row_blocks = kv_dim / M5_NVFP4_QK;
    const uint64_t row_bytes = (uint64_t)row_blocks * M5_NVFP4_BLOCK_BYTES;
    const uint64_t dst_row = (uint64_t)(pos0 + t) * row_bytes;
    const uint32_t blk = sb / (M5_NVFP4_QK / M5_NVFP4_SUB);
    const uint32_t sub = sb % (M5_NVFP4_QK / M5_NVFP4_SUB);
    uint8_t *kd = kv_k + dst_row + (uint64_t)blk * M5_NVFP4_BLOCK_BYTES;
    uint8_t *vd = kv_v + dst_row + (uint64_t)blk * M5_NVFP4_BLOCK_BYTES;
    const float *ks = k_in + (uint64_t)t * kv_dim;
    const float *vs = v_in + (uint64_t)t * kv_dim;
    m5_nvfp4_encode_subblock(ks, sb * M5_NVFP4_SUB, kv_dim, kd, sub);
    m5_nvfp4_encode_subblock(vs, sb * M5_NVFP4_SUB, kv_dim, vd, sub);
}

/* 10c. NVFP4 DSA index-key store. Rows are padded to whole 64-value blocks;
 * padding values encode as zero and are never read. */
__global__ void idx_store_nvfp4_kernel(uint8_t *idx_k, const float *x,
        uint32_t T, uint32_t dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t row_blocks = (dim + M5_NVFP4_QK - 1u) / M5_NVFP4_QK;
    const uint32_t subblocks = row_blocks * (M5_NVFP4_QK / M5_NVFP4_SUB);
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= T * subblocks) return;
    const uint32_t t = gid / subblocks;
    const uint32_t sb = gid % subblocks;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint64_t row_bytes = (uint64_t)row_blocks * M5_NVFP4_BLOCK_BYTES;
    const uint64_t dst_row = (uint64_t)(pos0 + t) * row_bytes;
    const uint32_t blk = sb / (M5_NVFP4_QK / M5_NVFP4_SUB);
    const uint32_t sub = sb % (M5_NVFP4_QK / M5_NVFP4_SUB);
    uint8_t *dst = idx_k + dst_row + (uint64_t)blk * M5_NVFP4_BLOCK_BYTES;
    m5_nvfp4_encode_subblock(x + (uint64_t)t * dim, sb * M5_NVFP4_SUB, dim, dst, sub);
}

/* 11a. DSA indexer score pass (stride-looped for static CUDA Graph launch grid)
 * (pr-1421 ds4_mistral5_cuda.cuh:415-437). */
__global__ void dsa_scores_kernel(float *scores, const float *qi, const float *wi,
        const float *idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return; /* dense window: scores are not needed */
    const float *qt = qi + (uint64_t)t * IH * ID;
    const float *wt = wi + (uint64_t)t * IH;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const float *kj = idx_k + (uint64_t)j * ID;
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ih++) {
            const float *qh = qt + (uint64_t)ih * ID;
            float dotp = 0.0f;
            for (uint32_t d = 0; d < ID; d++) dotp += qh[d] * kj[d];
            if (dotp > 0.0f) s += wt[ih] * dotp;
        }
        scores[(uint64_t)t * stride + j] = s;
    }
}

/* 11a'. DSA score pass over NVFP4 index keys (reference lightning-indexer
 * accepts NVFP4 K and dequantizes through dequantize_V_nvfp4,
 * ggml/src/ggml-cuda/lightning-indexer.cu:772 and fattn-vec-quant.cuh:576-631). */
__global__ void dsa_scores_nvfp4_kernel(float *scores, const float *qi, const float *wi,
        const uint8_t *idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride, uint32_t row_bytes) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return;
    const float *qt = qi + (uint64_t)t * IH * ID;
    const float *wt = wi + (uint64_t)t * IH;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const uint8_t *kj = idx_k + (uint64_t)j * row_bytes;
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ih++) {
            const float *qh = qt + (uint64_t)ih * ID;
            float dotp = 0.0f;
            for (uint32_t d = 0; d < ID; d++) dotp += qh[d] * m5_nvfp4_dequant_elem(kj, d);
            if (dotp > 0.0f) s += wt[ih] * dotp;
        }
        scores[(uint64_t)t * stride + j] = s;
    }
}

/* Order-preserving IEEE-754 float -> uint32 key (NaN mapped to -FLT_MAX).
 * (pr-1421 ds4_mistral5_cuda.cuh:438-443). */
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -3.402823466e+38f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

/* 11b. DSA top-k selection (256-thread parallel; 4-pass IEEE-754 radix-select for
 * real top_k > 64 (~500x faster at ctx > 2048), exact ordered select for small synthetic K).
 * (pr-1421 ds4_mistral5_cuda.cuh:444-549). */
__global__ void dsa_topk_kernel(int32_t *sel, float *scores,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return; /* attn_nope_mqa_kernel skips sel when seq_len <= top_k */
    int32_t *dst = sel + (uint64_t)t * top_k;
    float *sc = scores + (uint64_t)t * stride;
    const uint32_t tid = threadIdx.x;

    if (top_k > 64u) {
        __shared__ uint32_t hist[256];
        __shared__ uint32_t sh_prefix;
        __shared__ uint32_t sh_need;
        __shared__ uint32_t sh_out_cnt;
        if (tid == 0) { sh_prefix = 0u; sh_need = top_k; sh_out_cnt = 0u; }
        __syncthreads();

        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = sh_prefix;
            const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
            for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
                const uint32_t u = f32_to_ord(sc[j]);
                if ((u & mask) == prefix) {
                    atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = sh_need;
                for (int b = 255; b >= 0; b--) {
                    const uint32_t c = hist[b];
                    if (c < need) {
                        need -= c;
                    } else {
                        sh_prefix = prefix | ((uint32_t)b << shift);
                        sh_need = need;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t thresh = sh_prefix;
        /* Pass 1: emit all indices strictly greater than threshold */
        for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
            if (f32_to_ord(sc[j]) > thresh) {
                const uint32_t pos = atomicAdd(&sh_out_cnt, 1u);
                if (pos < top_k) dst[pos] = (int32_t)j;
            }
        }
        __syncthreads();
        /* Pass 2: fill remaining slots with lowest-index ties == threshold */
        if (tid == 0) {
            uint32_t cnt = sh_out_cnt;
            for (uint32_t j = 0; j < seq_len && cnt < top_k; j++) {
                if (f32_to_ord(sc[j]) == thresh) {
                    dst[cnt++] = (int32_t)j;
                }
            }
        }
        return;
    }

    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    for (uint32_t k = 0; k < top_k; k++) {
        float best = -3.402823466e+38f;
        int32_t best_j = 0x7fffffff;
        for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
            const float v = sc[j];
            if (v > best || (v == best && (int32_t)j < best_j)) { best = v; best_j = (int32_t)j; }
        }
        sh_v[tid] = best;
        sh_i[tid] = best_j;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float ov = sh_v[tid + s];
                const int32_t oi = sh_i[tid + s];
                if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                    sh_v[tid] = ov; sh_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t pick = sh_i[0];
            dst[k] = pick;
            if (pick >= 0 && (uint32_t)pick < seq_len) sc[pick] = -3.402823466e+38f;
        }
        __syncthreads();
    }
}

/* 12. Online-softmax NoPE MQA (dense or DSA sparse)
 * (pr-1421 ds4_mistral5_cuda.cuh:550-594). */
__global__ void attn_nope_mqa_kernel(float *out, const float *q,
        const float *kv_k, const float *kv_v, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= head_dim) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);

    const float qd = q[((uint64_t)t * n_heads + h) * head_dim + d];
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    __shared__ float sh_sum[8];
    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;

    for (uint32_t it = 0; it < n_iter; it++) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * head_dim + d;
        const float prod = qd * kv_k[kv_off];
        const float score = block_sum(prod, sh_sum) * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);
        acc = acc * e_old + e_new * kv_v[kv_off];
        l_run = l_run * e_old + e_new;
        m_run = m_new;
    }

    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}

/* 12'. Online-softmax NoPE MQA over NVFP4 K/V (dense or DSA sparse).
 * K and V are consumed in the reference block layout with per-element
 * dequantization; each thread owns one head_dim element. */
__global__ void attn_nope_mqa_nvfp4_kernel(float *out, const float *q,
        const uint8_t *kv_k, const uint8_t *kv_v, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= head_dim) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);
    const uint64_t row_bytes = (uint64_t)(kv_dim / M5_NVFP4_QK) * M5_NVFP4_BLOCK_BYTES;

    const uint32_t elem = kh * head_dim + d;
    const uint32_t blk = elem >> 6;
    const uint32_t rem = elem & 63u;
    const uint32_t sub = rem >> 4;
    const uint32_t in_sub = rem & 15u;
    const uint32_t scale_off = blk * M5_NVFP4_BLOCK_BYTES + sub;
    const uint32_t q_off = blk * M5_NVFP4_BLOCK_BYTES + 4u +
                           sub * (M5_NVFP4_SUB / 2) + (in_sub & 7u);
    const uint32_t shift = in_sub >= 8u ? 4u : 0u;

    const float qd = q[((uint64_t)t * n_heads + h) * head_dim + d];
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    __shared__ float sh_sum[8];
    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;

    for (uint32_t it = 0; it < n_iter; it++) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint8_t *krow = kv_k + (uint64_t)pos * row_bytes;
        const uint8_t *vrow = kv_v + (uint64_t)pos * row_bytes;
        const float kscale = m5_ue4m3_to_fp32(krow[scale_off]);
        const uint32_t kq = (krow[q_off] >> shift) & 0x0Fu;
        const float prod = qd * (kscale * m5_nvfp4_values[kq]);
        const float score = block_sum(prod, sh_sum) * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);
        const float vscale = m5_ue4m3_to_fp32(vrow[scale_off]);
        const uint32_t vq = (vrow[q_off] >> shift) & 0x0Fu;
        const float vval = vscale * m5_nvfp4_values[vq];
        acc = acc * e_old + e_new * vval;
        l_run = l_run * e_old + e_new;
        m_run = m_new;
    }

    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}

/* 13. MoE Router (score or logit bias space, logsigmoid-normalized softmax * routed_scale)
 * (pr-1421 ds4_mistral5_cuda.cuh:595-682). */
/* 13. Parallel MoE router: 256 threads/token, exact tie-breaking (e < best_e) */
__global__ void moe_router_kernel(int32_t *top_idx, float *top_w,
        const float *logits, const float *bias,
        uint32_t T, uint32_t NE, uint32_t K, bool bias_logit, float routed_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const float *lt = logits + (uint64_t)t * NE;
    int32_t *idx_t = top_idx + (uint64_t)t * K;
    float *w_t = top_w + (uint64_t)t * K;

    __shared__ float sh_sc[512];
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];
    __shared__ uint32_t picked_idx[16];

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t n_warps = blockDim.x >> 5u;

    const bool use_sh = (NE <= 512u);
    if (use_sh) {
        for (uint32_t e = tid; e < NE; e += blockDim.x) {
            const float lv = lt[e];
            sh_sc[e] = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
        }
        __syncthreads();
    }

    for (uint32_t k = 0; k < K; k++) {
        float best = -3.402823466e+38f;
        uint32_t best_e = 0xffffffffu;
        if (use_sh) {
            for (uint32_t e = tid; e < NE; e += blockDim.x) {
                const float s = sh_sc[e];
                if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
            }
        } else {
            for (uint32_t e = tid; e < NE; e += blockDim.x) {
                bool used = false;
                for (uint32_t u = 0; u < k; u++) { if (picked_idx[u] == e) { used = true; break; } }
                if (used) continue;
                const float lv = lt[e];
                const float s = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
                if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
            }
        }
        /* Intra-warp top-1 reduction via warp shuffle (zero barriers) */
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_down_sync(0xffffffffu, best_e, off);
            if (ov > best || (ov == best && oi < best_e)) { best = ov; best_e = oi; }
        }
        if (lane == 0) { sh_v[warp] = best; sh_i[warp] = best_e; }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_v[0];
            uint32_t be = sh_i[0];
            for (uint32_t w = 1; w < n_warps; w++) {
                const float ov = sh_v[w];
                const uint32_t oi = sh_i[w];
                if (ov > bv || (ov == bv && oi < be)) { bv = ov; be = oi; }
            }
            picked_idx[k] = be;
            if (use_sh && be < NE) sh_sc[be] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float ls[16];
        float mx = -3.402823466e+38f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = logsigmoidf(lt[picked_idx[k]]);
            if (ls[k] > mx) mx = ls[k];
        }
        float denom = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = expf(ls[k] - mx);
            denom += ls[k];
        }
        const float mult = denom > 0.0f ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            idx_t[k] = (int32_t)picked_idx[k];
            w_t[k] = ls[k] * mult;
        }
    }
}

/* 14. Multi-quant dense matvec (4 warps per block = 128 threads)
 * (pr-1421 ds4_mistral5_cuda.cuh:684-694). */
template<unsigned TYPE>
__global__ void dense_gemv_kernel(float *out, const char *W, const float *x,
        uint32_t T, uint32_t in_dim, uint32_t out_dim, uint64_t stride) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (t >= T || row >= out_dim) return;
    const float v = dot<TYPE>(W + (uint64_t)row * stride, x + (uint64_t)t * in_dim, in_dim);
    if ((threadIdx.x & 31u) == 0u) out[(uint64_t)t * out_dim + row] = v;
}

/* 15. Multi-quant MoE experts up + clamped SqReLU
 * (pr-1421 ds4_mistral5_cuda.cuh:695-710). */
template<unsigned TYPE>
__global__ void moe_up_sqrelu_kernel(float *h_out, const float *latent,
        const int32_t *top_idx, const char *W_up,
        uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
        uint64_t row_stride, uint64_t exp_stride, float clamp_scale) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K || row >= FE) return;
    const uint32_t t = tk / K;
    const int32_t ei = top_idx[tk];
    if (ei < 0) return;
    const uint32_t e = (uint32_t)ei;
    const float v = dot<TYPE>(W_up + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                              latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        h_out[(uint64_t)tk * FE + row] = clamp_sqreluf(v, clamp_scale);
    }
}

/* 15b. Vectorized MXFP4 (type 39) 2-row-per-warp block dot product
 * (pr-1421 ds4_mistral5_cuda.cuh:711-790).
 * 4 lanes per 17-byte block (8 blocks/warp/iter); loads aligned float4 xlo/xhi
 * ONCE and dots against 2 rows simultaneously using constant-cache FP4 LUT. */
__device__ __forceinline__ float2 mxfp4_dot2(const char *row0, const char *row1,
        bool has1, const float *x, uint32_t in_dim) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_dim >> 5;
    const uint32_t ix = lane >> 2;  /* 0..7 */
    const uint32_t it = lane & 3u;  /* 0..3 */
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 8u) {
        const float *xb = x + (ib << 5) + (it << 2);
        const float4 xlo = *(const float4 *)(xb);
        const float4 xhi = *(const float4 *)(xb + 16u);
        {
            const uint8_t *b = (const uint8_t *)(row0 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                fmaf(xlo.x, m5_mxfp4_lut[q0 & 15u],
                fmaf(xlo.y, m5_mxfp4_lut[q1 & 15u],
                fmaf(xlo.z, m5_mxfp4_lut[q2 & 15u],
                fmaf(xlo.w, m5_mxfp4_lut[q3 & 15u],
                fmaf(xhi.x, m5_mxfp4_lut[q0 >> 4],
                fmaf(xhi.y, m5_mxfp4_lut[q1 >> 4],
                fmaf(xhi.z, m5_mxfp4_lut[q2 >> 4],
                     xhi.w * m5_mxfp4_lut[q3 >> 4])))))));
            a0 = fmaf(d, s, a0);
        }
        if (has1) {
            const uint8_t *b = (const uint8_t *)(row1 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                fmaf(xlo.x, m5_mxfp4_lut[q0 & 15u],
                fmaf(xlo.y, m5_mxfp4_lut[q1 & 15u],
                fmaf(xlo.z, m5_mxfp4_lut[q2 & 15u],
                fmaf(xlo.w, m5_mxfp4_lut[q3 & 15u],
                fmaf(xhi.x, m5_mxfp4_lut[q0 >> 4],
                fmaf(xhi.y, m5_mxfp4_lut[q1 >> 4],
                fmaf(xhi.z, m5_mxfp4_lut[q2 >> 4],
                     xhi.w * m5_mxfp4_lut[q3 >> 4])))))));
            a1 = fmaf(d, s, a1);
        }
    }
    return make_float2(sum(a0), has1 ? sum(a1) : 0.0f);
}

/* Grid: (ceil(FE / 8), T * K); blockDim = 128 (4 warps x 2 rows = 8 rows/block)
 * (pr-1421 ds4_mistral5_cuda.cuh:767-790). */
__global__ void moe_up_sqrelu_mxfp4_kernel(float *h_out, const float *latent,
        const int32_t *top_idx, const char *W_up,
        uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
        uint64_t row_stride, uint64_t exp_stride, float clamp_scale) {
    const uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K || row0 >= FE) return;
    const bool has1 = (row0 + 1u) < FE;
    const uint32_t t = tk / K;
    const int32_t ei = top_idx[tk];
    if (ei < 0) return;
    const uint32_t e = (uint32_t)ei;
    const char *wbase = W_up + (uint64_t)e * exp_stride + (uint64_t)row0 * row_stride;
    const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        const uint64_t out_off = (uint64_t)tk * FE + row0;
        h_out[out_off] = clamp_sqreluf(v.x, clamp_scale);
        if (has1) h_out[out_off + 1u] = clamp_sqreluf(v.y, clamp_scale);
    }
}

/* Parallel-K MXFP4 down projection + weighted accumulate
 * (pr-1421 ds4_mistral5_cuda.cuh:792-829).
 * Grid: (ceil(LD / 2), T); blockDim = 128 (4 warps cooperate across K experts
 * on the SAME 2 rows -> 1024-1792 blocks saturating all SMs, deterministic reduction!) */
__global__ void moe_down_accum_mxfp4_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn,
        uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
        uint64_t row_stride, uint64_t exp_stride) {
    const uint32_t row0 = blockIdx.x * 2u;
    const uint32_t t = blockIdx.y;
    if (t >= T || row0 >= LD) return;
    const bool has1 = (row0 + 1u) < LD;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t k = warp; k < K; k += 4u) {
        const uint32_t tk = t * K + k;
        const int32_t ei = top_idx[tk];
        if (ei < 0) continue;
        const uint32_t e = (uint32_t)ei;
        const float wk = top_w[tk];
        const char *wbase = W_dn + (uint64_t)e * exp_stride + (uint64_t)row0 * row_stride;
        const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, h_in + (uint64_t)tk * FE, FE);
        acc0 = fmaf(wk, v.x, acc0);
        acc1 = fmaf(wk, v.y, acc1);
    }
    __shared__ float sh0[4];
    __shared__ float sh1[4];
    if (lane == 0u) {
        sh0[warp] = acc0;
        sh1[warp] = acc1;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint64_t out_off = (uint64_t)t * LD + row0;
        out[out_off] = (sh0[0] + sh0[1]) + (sh0[2] + sh0[3]);
        if (has1) out[out_off + 1u] = (sh1[0] + sh1[1]) + (sh1[2] + sh1[3]);
    }
}

/* 16. Multi-quant MoE experts down + weighted accumulate over K experts
 * (pr-1421 ds4_mistral5_cuda.cuh:831-852). */
template<unsigned TYPE>
__global__ void moe_down_accum_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn,
        uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
        uint64_t row_stride, uint64_t exp_stride) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (t >= T || row >= LD) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t tk = t * K + k;
        const int32_t ei = top_idx[tk];
        if (ei < 0) continue;
        const uint32_t e = (uint32_t)ei;
        const float v = dot<TYPE>(W_dn + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                                  h_in + (uint64_t)tk * FE, FE);
        acc += top_w[tk] * v;
    }
    if ((threadIdx.x & 31u) == 0u) out[(uint64_t)t * LD + row] = acc;
}

/* 17. TP expert shard filter (pr-1421 ds4_mistral5_cuda.cuh:853-867). */
__global__ void tp_filter_experts_kernel(int32_t *idx_out, float *w_out,
        const int32_t *idx_in, const float *w_in,
        uint32_t count, uint32_t exp_first, uint32_t exp_count) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    const int32_t e = idx_in[gid];
    if (e >= (int32_t)exp_first && e < (int32_t)(exp_first + exp_count)) {
        idx_out[gid] = e - (int32_t)exp_first;
        w_out[gid]   = w_in[gid];
    } else {
        idx_out[gid] = -1;
        w_out[gid]   = 0.0f;
    }
}

template<typename LaunchFn>
static int dispatch_quant(uint32_t type, LaunchFn fn) {
    switch (type) {
    case 0:  fn.template operator()<0>();  return 1;
    case 1:  fn.template operator()<1>();  return 1;
    case 2:  fn.template operator()<2>();  return 1;
    case 8:  fn.template operator()<8>();  return 1;
    case 10: fn.template operator()<10>(); return 1;
    case 12: fn.template operator()<12>(); return 1;
    case 16: fn.template operator()<16>(); return 1;
    case 30: fn.template operator()<30>(); return 1;
    case 39: fn.template operator()<39>(); return 1;
    default: return 0;
    }
}

struct LaunchDense {
    float *out; const char *W; const float *x;
    uint32_t T, in_dim, out_dim; uint64_t stride;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        dense_gemv_kernel<TYPE><<<grid, 128, 0, stream>>>(out, W, x, T, in_dim, out_dim, stride);
    }
};

struct LaunchMoeUp {
    float *h_out; const float *latent; const int32_t *top_idx; const char *W_up;
    uint32_t T, K, LD, FE; uint64_t row_stride, exp_stride; float clamp_scale;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        moe_up_sqrelu_kernel<TYPE><<<grid, 128, 0, stream>>>(
            h_out, latent, top_idx, W_up, T, K, LD, FE, row_stride, exp_stride, clamp_scale);
    }
};

struct LaunchMoeDown {
    float *out; const float *h_in; const int32_t *top_idx; const float *top_w; const char *W_dn;
    uint32_t T, K, FE, LD; uint64_t row_stride, exp_stride;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        moe_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
            out, h_in, top_idx, top_w, W_dn, T, K, FE, LD, row_stride, exp_stride);
    }
};

} /* namespace m5_gpu */

/* pr-1421 ds4_mistral5_cuda.cuh:916-931. */
extern "C" int ds4_gpu_m5_embed_replicate_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *token_ids,
        const void *model_map, uint64_t model_size, uint64_t embd_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_vocab, uint32_t n_wr) {
    const uint64_t stride = m5_gpu::row_bytes(weight_type, n_embd);
    if (!stride || !n_tokens || !n_embd || !n_vocab || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(R_out, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(token_ids, (uint64_t)n_tokens * sizeof(int32_t))) return 0;
    const char *embd = m5_gpu::weight_ptr(model_map, model_size, embd_offset, (uint64_t)n_vocab * stride);
    if (!embd) return 0;
    const dim3 grid((n_embd + 255u) / 256u, n_tokens);
    m5_gpu::embed_replicate_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)R_out->ptr, (const int32_t *)token_ids->ptr, embd, weight_type, stride,
        n_tokens, n_embd, n_vocab, n_wr);
    return m5_gpu::ok_launch("Mistral 5 embed_replicate");
}

/* pr-1421 ds4_mistral5_cuda.cuh:933-947. */
extern "C" int ds4_gpu_m5_wr_read_rms_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t read_offset, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr, float eps) {
    if (!n_tokens || !n_embd || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(R, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float))) return 0;
    const float *rl = (const float *)m5_gpu::weight_ptr(model_map, model_size, read_offset, (uint64_t)n_wr * sizeof(float));
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, (uint64_t)n_embd * sizeof(float));
    if (!rl || !nw) return 0;
    const uint32_t tpb = (n_embd >= 2048u) ? 1024u : ((n_embd >= 1024u) ? 512u : 256u);
    m5_gpu::wr_read_rms_kernel<<<n_tokens, tpb, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)R->ptr, rl, nw, n_tokens, n_embd, n_wr, eps);
    return m5_gpu::ok_launch("Mistral 5 wr_read_rms");
}

/* pr-1421 ds4_mistral5_cuda.cuh:949-965. */
extern "C" int ds4_gpu_m5_wr_write_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *u, const ds4_gpu_tensor *u_add,
        const void *model_map, uint64_t model_size, uint64_t write_offset, uint64_t retain_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr, float max_forget) {
    if (!n_tokens || !n_embd || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(R, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(u, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    if (u_add && !m5_gpu::has_bytes(u_add, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    const float *wl = (const float *)m5_gpu::weight_ptr(model_map, model_size, write_offset, (uint64_t)n_wr * sizeof(float));
    const float *rl = (const float *)m5_gpu::weight_ptr(model_map, model_size, retain_offset, (uint64_t)n_wr * sizeof(float));
    if (!wl || !rl) return 0;
    const dim3 grid((n_embd + 255u) / 256u, n_tokens);
    m5_gpu::wr_write_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)R->ptr, (const float *)u->ptr, u_add ? (const float *)u_add->ptr : NULL,
        wl, rl, n_tokens, n_embd, n_wr, max_forget);
    return m5_gpu::ok_launch("Mistral 5 wr_write");
}

/* pr-1421 ds4_mistral5_cuda.cuh:967-979. */
extern "C" int ds4_gpu_m5_rmsnorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!n_tokens || !dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)(dst_row_offset + n_tokens) * dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, (uint64_t)dim * sizeof(float));
    if (!nw) return 0;
    m5_gpu::rmsnorm_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, nw, n_tokens, dim, dst_row_offset, eps);
    return m5_gpu::ok_launch("Mistral 5 rmsnorm");
}

/* pr-1421 ds4_mistral5_cuda.cuh:981-983. */
extern "C" void ds4_gpu_m5_set_decode_pos_tensor(const ds4_gpu_tensor *d_pos0) {
    m5_gpu::g_m5_d_pos0 = (d_pos0 && d_pos0->ptr) ? (const uint32_t *)d_pos0->ptr : NULL;
}

/* pr-1421 ds4_mistral5_cuda.cuh:985-1002. */
extern "C" int ds4_gpu_m5_layernorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t g_offset, uint64_t b_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!n_tokens || !dim) return 0;
    const bool use_dpos = (dst_row_offset == UINT32_MAX && m5_gpu::g_m5_d_pos0 != NULL);
    const uint64_t min_out = use_dpos ? ((uint64_t)n_tokens * dim * sizeof(float))
                                      : ((uint64_t)(dst_row_offset + n_tokens) * dim * sizeof(float));
    if (!m5_gpu::has_bytes(out, min_out) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *gw = (const float *)m5_gpu::weight_ptr(model_map, model_size, g_offset, (uint64_t)dim * sizeof(float));
    const float *bw = (const float *)m5_gpu::weight_ptr(model_map, model_size, b_offset, (uint64_t)dim * sizeof(float));
    if (!gw || !bw) return 0;
    m5_gpu::layernorm_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, gw, bw, n_tokens, dim,
        use_dpos ? 0u : dst_row_offset, use_dpos ? m5_gpu::g_m5_d_pos0 : NULL, eps);
    return m5_gpu::ok_launch("Mistral 5 layernorm");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1004-1010. */
extern "C" int ds4_gpu_m5_sqrelu_tensor(ds4_gpu_tensor *x, uint32_t count, float clamp_scale) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(x, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::sqrelu_kernel<<<(count + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
        (float *)x->ptr, count, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 sqrelu");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1012-1030. */
extern "C" int ds4_gpu_m5_conv1d_silu_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *hist, ds4_gpu_tensor *hist_snap_t0,
        const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t cw_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t conv_k) {
    if (!n_tokens || !channels || !conv_k || conv_k > 8u) return 0;
    const uint32_t ht = conv_k > 1u ? conv_k - 1u : 1u;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * channels * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * channels * sizeof(float)) ||
        !m5_gpu::has_bytes(hist, (uint64_t)ht * channels * sizeof(float)) ||
        (hist_snap_t0 && !m5_gpu::has_bytes(hist_snap_t0, (uint64_t)ht * channels * sizeof(float)))) return 0;
    const float *cw = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_offset, (uint64_t)channels * conv_k * sizeof(float));
    if (!cw) return 0;
    m5_gpu::conv1d_silu_kernel<<<(channels + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (float *)hist->ptr,
        hist_snap_t0 ? (float *)hist_snap_t0->ptr : NULL,
        (const float *)x->ptr, cw, n_tokens, channels, conv_k);
    return m5_gpu::ok_launch("Mistral 5 conv1d_silu");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1032-1054. */
extern "C" int ds4_gpu_m5_gdp_scan_tensor(
        ds4_gpu_tensor *o_out, ds4_gpu_tensor *S_buf, ds4_gpu_tensor *S_snap_t0,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *dec_raw, const ds4_gpu_tensor *beta_raw,
        const void *model_map, uint64_t model_size, uint64_t a_log_offset, uint64_t dt_bias_offset,
        uint32_t n_tokens, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_head_dim, uint32_t v_head_dim, uint32_t num_householder,
        float decay_lower_bound) {
    if (!n_tokens || !qk_heads || !v_heads || !qk_head_dim || !v_head_dim || qk_head_dim > 128u || v_head_dim > 256u) return 0;
    const float *al = (const float *)m5_gpu::weight_ptr(model_map, model_size, a_log_offset, (uint64_t)v_heads * sizeof(float));
    const float *db = (const float *)m5_gpu::weight_ptr(model_map, model_size, dt_bias_offset, (uint64_t)v_heads * sizeof(float));
    if (!al || !db) return 0;
    if (!m5_gpu::has_bytes(o_out, (uint64_t)n_tokens * v_heads * v_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(S_buf, (uint64_t)v_heads * qk_head_dim * v_head_dim * sizeof(float)) ||
        (S_snap_t0 && !m5_gpu::has_bytes(S_snap_t0, (uint64_t)v_heads * qk_head_dim * v_head_dim * sizeof(float)))) return 0;
    m5_gpu::gdp_scan_kernel<<<v_heads, v_head_dim, 0, cuda_decode_stream()>>>(
        (float *)o_out->ptr, (float *)S_buf->ptr,
        S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
        (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
        (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
        n_tokens, qk_heads, v_heads, qk_head_dim, v_head_dim, num_householder, decay_lower_bound);
    return m5_gpu::ok_launch("Mistral 5 gdp_scan");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1056-1072. */
extern "C" int ds4_gpu_m5_gdp_gated_rms_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *o, const ds4_gpu_tensor *gate,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_groups, uint32_t group_size, float eps) {
    if (!n_tokens || !n_groups || !group_size) return 0;
    const uint64_t total = (uint64_t)n_groups * group_size;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * total * sizeof(float)) ||
        !m5_gpu::has_bytes(o, (uint64_t)n_tokens * total * sizeof(float)) ||
        !m5_gpu::has_bytes(gate, (uint64_t)n_tokens * total * sizeof(float))) return 0;
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, total * sizeof(float));
    if (!nw) return 0;
    const dim3 grid(n_groups, n_tokens);
    m5_gpu::gdp_gated_rms_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)o->ptr, (const float *)gate->ptr, nw,
        n_tokens, n_groups, group_size, eps);
    return m5_gpu::ok_launch("Mistral 5 gdp_gated_rms");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1074-1088. */
extern "C" int ds4_gpu_m5_kv_store_tensor(
        ds4_gpu_tensor *kv_k, ds4_gpu_tensor *kv_v,
        const ds4_gpu_tensor *k_in, const ds4_gpu_tensor *v_in,
        uint32_t n_tokens, uint32_t kv_dim, uint32_t pos0) {
    if (!n_tokens || !kv_dim) return 0;
    if (!m5_gpu::has_bytes(kv_k, (uint64_t)(pos0 + n_tokens) * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(kv_v, (uint64_t)(pos0 + n_tokens) * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(k_in, (uint64_t)n_tokens * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(v_in, (uint64_t)n_tokens * kv_dim * sizeof(float))) return 0;
    const dim3 grid((kv_dim + 255u) / 256u, n_tokens);
    m5_gpu::kv_store_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)kv_k->ptr, (float *)kv_v->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
        n_tokens, kv_dim, pos0, m5_gpu::g_m5_d_pos0);
    return m5_gpu::ok_launch("Mistral 5 kv_store");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1090-1112. */
extern "C" int ds4_gpu_m5_dsa_select_tensor(
        ds4_gpu_tensor *sel, ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *qi, const ds4_gpu_tensor *wi, const ds4_gpu_tensor *idx_k,
        uint32_t n_tokens, uint32_t pos0, uint32_t idx_heads, uint32_t idx_head_dim, uint32_t top_k) {
    if (!n_tokens || !idx_heads || !idx_head_dim || !top_k) return 0;
    const uint32_t max_seq = pos0 + n_tokens;
    const uint32_t stride = (uint32_t)(scores->bytes / (sizeof(float) * (uint64_t)n_tokens));
    if (stride < max_seq) return 0;
    if (!m5_gpu::has_bytes(sel, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(qi, (uint64_t)n_tokens * idx_heads * idx_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(wi, (uint64_t)n_tokens * idx_heads * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_k, (uint64_t)max_seq * idx_head_dim * sizeof(float))) return 0;
    const uint32_t span = m5_gpu::g_m5_d_pos0 ? stride : max_seq;
    const uint32_t bx = ((span + 255u) / 256u) < 64u ? ((span + 255u) / 256u) : 64u;
    const dim3 grid(bx ? bx : 1u, n_tokens);
    m5_gpu::dsa_scores_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr, (const float *)idx_k->ptr,
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, idx_heads, idx_head_dim, top_k, stride);
    if (!m5_gpu::ok_launch("Mistral 5 dsa_scores")) return 0;
    m5_gpu::dsa_topk_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (int32_t *)sel->ptr, (float *)scores->ptr, n_tokens, pos0, m5_gpu::g_m5_d_pos0, top_k, stride);
    return m5_gpu::ok_launch("Mistral 5 dsa_topk");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1114-1128. */
extern "C" int ds4_gpu_m5_attn_nope_mqa_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_k, const ds4_gpu_tensor *kv_v, const ds4_gpu_tensor *sel,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    if (!n_tokens || !n_heads || !n_kv_heads || !head_dim || head_dim > 256u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float))) return 0;
    const dim3 grid(n_heads, n_tokens);
    m5_gpu::attn_nope_mqa_kernel<<<grid, head_dim, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr,
        sel ? (const int32_t *)sel->ptr : NULL,
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, head_dim, dsa_top_k);
    return m5_gpu::ok_launch("Mistral 5 attn_nope_mqa");
}

/* NVFP4 KV cache entries: block layout and quantization mirror reference
 * commit 2b885b18 (ggml/src/ggml-common.h:224-230, cpy-utils.cuh:189-208,
 * cpy.cu:127-141); attention consumes the same blocks as fattn-vec-quant.cuh:
 * 286-313,576-631 and lightning-indexer.cu:772. */
extern "C" int ds4_gpu_m5_kv_store_nvfp4_tensor(
        ds4_gpu_tensor *kv_k, ds4_gpu_tensor *kv_v,
        const ds4_gpu_tensor *k_in, const ds4_gpu_tensor *v_in,
        uint32_t n_tokens, uint32_t kv_dim, uint32_t pos0) {
    if (!n_tokens || !kv_dim || (kv_dim % M5_NVFP4_QK) != 0u) return 0;
    const uint64_t row_bytes = (uint64_t)(kv_dim / M5_NVFP4_QK) * M5_NVFP4_BLOCK_BYTES;
    if (!m5_gpu::has_bytes(kv_k, (uint64_t)(pos0 + n_tokens) * row_bytes) ||
        !m5_gpu::has_bytes(kv_v, (uint64_t)(pos0 + n_tokens) * row_bytes) ||
        !m5_gpu::has_bytes(k_in, (uint64_t)n_tokens * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(v_in, (uint64_t)n_tokens * kv_dim * sizeof(float))) return 0;
    const uint32_t total = n_tokens * (kv_dim / M5_NVFP4_SUB);
    const dim3 grid((total + 255u) / 256u);
    m5_gpu::kv_store_nvfp4_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (uint8_t *)kv_k->ptr, (uint8_t *)kv_v->ptr,
        (const float *)k_in->ptr, (const float *)v_in->ptr,
        n_tokens, kv_dim, pos0, m5_gpu::g_m5_d_pos0);
    return m5_gpu::ok_launch("Mistral 5 kv_store_nvfp4");
}

extern "C" int ds4_gpu_m5_idx_store_nvfp4_tensor(
        ds4_gpu_tensor *idx_k, const ds4_gpu_tensor *x,
        uint32_t n_tokens, uint32_t dim, uint32_t pos0) {
    if (!n_tokens || !dim) return 0;
    const uint32_t row_blocks = (dim + M5_NVFP4_QK - 1u) / M5_NVFP4_QK;
    const uint64_t row_bytes = (uint64_t)row_blocks * M5_NVFP4_BLOCK_BYTES;
    if (!m5_gpu::has_bytes(idx_k, (uint64_t)(pos0 + n_tokens) * row_bytes) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const uint32_t total = n_tokens * row_blocks * (M5_NVFP4_QK / M5_NVFP4_SUB);
    const dim3 grid((total + 255u) / 256u);
    m5_gpu::idx_store_nvfp4_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (uint8_t *)idx_k->ptr, (const float *)x->ptr,
        n_tokens, dim, pos0, m5_gpu::g_m5_d_pos0);
    return m5_gpu::ok_launch("Mistral 5 idx_store_nvfp4");
}

extern "C" int ds4_gpu_m5_dsa_select_nvfp4_tensor(
        ds4_gpu_tensor *sel, ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *qi, const ds4_gpu_tensor *wi, const ds4_gpu_tensor *idx_k,
        uint32_t n_tokens, uint32_t pos0, uint32_t idx_heads, uint32_t idx_head_dim, uint32_t top_k) {
    if (!n_tokens || !idx_heads || !idx_head_dim || !top_k) return 0;
    const uint32_t max_seq = pos0 + n_tokens;
    const uint32_t stride = (uint32_t)(scores->bytes / (sizeof(float) * (uint64_t)n_tokens));
    if (stride < max_seq) return 0;
    const uint32_t row_blocks = (idx_head_dim + M5_NVFP4_QK - 1u) / M5_NVFP4_QK;
    const uint64_t row_bytes = (uint64_t)row_blocks * M5_NVFP4_BLOCK_BYTES;
    if (!m5_gpu::has_bytes(sel, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(qi, (uint64_t)n_tokens * idx_heads * idx_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(wi, (uint64_t)n_tokens * idx_heads * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_k, (uint64_t)max_seq * row_bytes)) return 0;
    const uint32_t span = m5_gpu::g_m5_d_pos0 ? stride : max_seq;
    const uint32_t bx = ((span + 255u) / 256u) < 64u ? ((span + 255u) / 256u) : 64u;
    const dim3 grid(bx ? bx : 1u, n_tokens);
    m5_gpu::dsa_scores_nvfp4_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr,
        (const uint8_t *)idx_k->ptr,
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, idx_heads, idx_head_dim, top_k, stride, row_bytes);
    if (!m5_gpu::ok_launch("Mistral 5 dsa_scores_nvfp4")) return 0;
    m5_gpu::dsa_topk_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (int32_t *)sel->ptr, (float *)scores->ptr, n_tokens, pos0, m5_gpu::g_m5_d_pos0, top_k, stride);
    return m5_gpu::ok_launch("Mistral 5 dsa_topk_nvfp4");
}

extern "C" int ds4_gpu_m5_attn_nope_mqa_nvfp4_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_k, const ds4_gpu_tensor *kv_v, const ds4_gpu_tensor *sel,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    if (!n_tokens || !n_heads || !n_kv_heads || !head_dim || head_dim > 256u) return 0;
    if ((head_dim % M5_NVFP4_QK) != 0u || n_kv_heads != 1u) return 0;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint64_t row_bytes = (uint64_t)(kv_dim / M5_NVFP4_QK) * M5_NVFP4_BLOCK_BYTES;
    const uint32_t seq_len = pos0 + n_tokens;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(kv_k, (uint64_t)seq_len * row_bytes) ||
        !m5_gpu::has_bytes(kv_v, (uint64_t)seq_len * row_bytes) ||
        (sel && !m5_gpu::has_bytes(sel, (uint64_t)n_tokens * dsa_top_k * sizeof(int32_t)))) return 0;
    const dim3 grid(n_heads, n_tokens);
    m5_gpu::attn_nope_mqa_nvfp4_kernel<<<grid, head_dim, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)q->ptr,
        (const uint8_t *)kv_k->ptr, (const uint8_t *)kv_v->ptr,
        sel ? (const int32_t *)sel->ptr : NULL,
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, head_dim, dsa_top_k);
    return m5_gpu::ok_launch("Mistral 5 attn_nope_mqa_nvfp4");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1130-1145. */
extern "C" int ds4_gpu_m5_moe_router_tensor(
        ds4_gpu_tensor *top_idx, ds4_gpu_tensor *top_w, const ds4_gpu_tensor *logits,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        bool bias_logit, float routed_scale) {
    if (!n_tokens || !n_experts || !top_k || top_k > 16u) return 0;
    if (!m5_gpu::has_bytes(top_idx, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(top_w, (uint64_t)n_tokens * top_k * sizeof(float)) ||
        !m5_gpu::has_bytes(logits, (uint64_t)n_tokens * n_experts * sizeof(float))) return 0;
    const float *bias = (const float *)m5_gpu::weight_ptr(model_map, model_size, bias_offset, (uint64_t)n_experts * sizeof(float));
    if (!bias) return 0;
    m5_gpu::moe_router_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (int32_t *)top_idx->ptr, (float *)top_w->ptr, (const float *)logits->ptr, bias,
        n_tokens, n_experts, top_k, bias_logit, routed_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_router");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1147-1200 MXFP4 MMQ paths. The symbols
 * ds4_mmq_mxfp4_moe{,_vec,_down_sum_vec} live in cuda/mmq/ds4_mmq.{h,cu}
 * (pr-1421 cuda/mmq/ds4_mmq.h:487,1128,1288); cuda_use_mxfp4_mmq is ported
 * to ds4_cuda.cu. g_network_tp_rank is not ported yet, so m5_tp_single_rank
 * stays true. With DS4_M5_HAVE_MXFP4_MMQ off, the wrappers return 0 and the
 * in-file MXFP4 kernels run instead. */
#if DS4_M5_HAVE_MXFP4_MMQ
static bool m5_tp_single_rank(void) {
#if DS4_M5_HAVE_NETWORK_TP_RANK
    return g_network_tp_rank < 0;
#else
    return true;
#endif
}

static int m5_try_mxfp4_mmq_up(
        float *h_out, const float *latent, const int32_t *ids, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    if ((latent_dim % 256u) != 0u || !cuda_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = cuda_decode_stream();
    int rc = -1;
    if (n_tokens <= 8u) {
        rc = ds4_mmq_mxfp4_moe_vec(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    } else if (m5_tp_single_rank()) {
        rc = ds4_mmq_mxfp4_moe(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    }
    if (rc != 0) return 0;
    const uint32_t cnt = n_tokens * top_k * ff_exp;
    m5_gpu::sqrelu_kernel<<<(cnt + 255u) / 256u, 256, 0, stream>>>(h_out, cnt, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_up_mmq_sqrelu") ? 1 : -1;
}

static int m5_try_mxfp4_mmq_down(
        float *out, const float *h_in, const int32_t *ids, const float *top_w, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    if ((ff_exp % 256u) != 0u || !cuda_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = cuda_decode_stream();
    const size_t need = (size_t)n_tokens * top_k * latent_dim * sizeof(float);
    float *scratch = m5_gpu::mmq_down_scratch(need, stream);
    if (n_tokens <= 8u) {
        /* Parallel across all n_tokens*top_k expert slots (~6x faster than serial qwarp32)! */
        if (scratch && ds4_mmq_mxfp4_moe_vec(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_vec_sum") ? 1 : -1;
        }
        if (ds4_mmq_mxfp4_moe_down_sum_vec(W, h_in, ids, top_w, out,
                (int)latent_dim, (int)ff_exp, (int)n_tokens, (int)n_experts, (int)top_k, stream) == 0) {
            return 1;
        }
        return 0;
    }
    if (m5_tp_single_rank()) {
        if (scratch && ds4_mmq_mxfp4_moe(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_sum") ? 1 : -1;
        }
    }
    return 0;
}
#else
static int m5_try_mxfp4_mmq_up(
        float *h_out, const float *latent, const int32_t *ids, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    (void)h_out; (void)latent; (void)ids; (void)W; (void)n_tokens;
    (void)n_experts; (void)top_k; (void)latent_dim; (void)ff_exp; (void)clamp_scale;
    return 0;
}

static int m5_try_mxfp4_mmq_down(
        float *out, const float *h_in, const int32_t *ids, const float *top_w, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    (void)out; (void)h_in; (void)ids; (void)top_w; (void)W; (void)n_tokens;
    (void)n_experts; (void)top_k; (void)ff_exp; (void)latent_dim;
    return 0;
}
#endif

/* pr-1421 ds4_mistral5_cuda.cuh:1200-1227. */
extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *top_idx,
        const void *model_map, uint64_t model_size, uint64_t w_up_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_up_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)top_idx->ptr, W, n_tokens, n_experts, top_k, latent_dim, ff_exp, clamp_scale);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, cuda_decode_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1229-1257. */
extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *slot_idx,
        const ds4_gpu_tensor *w_up_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    if (!m5_gpu::has_bytes(w_up_pool, (uint64_t)n_slots * exp_stride)) return 0;
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)slot_idx->ptr, w_up_pool->ptr, n_tokens, n_slots, top_k, latent_dim, ff_exp, clamp_scale);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, cuda_decode_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
            (const char *)w_up_pool->ptr,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
        (const char *)w_up_pool->ptr,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up_buf");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1259-1289. */
extern "C" int ds4_gpu_m5_moe_experts_down_accum_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        const void *model_map, uint64_t model_size, uint64_t w_dn_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_dn_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)top_idx->ptr, (const float *)top_w->ptr, W,
                n_tokens, n_experts, top_k, ff_exp, latent_dim);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
            (const float *)top_w->ptr, W, n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
        (const float *)top_w->ptr, W,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1291-1321. */
extern "C" int ds4_gpu_m5_moe_experts_down_accum_buf_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *slot_idx, const ds4_gpu_tensor *top_w,
        const ds4_gpu_tensor *w_dn_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    if (!m5_gpu::has_bytes(w_dn_pool, (uint64_t)n_slots * exp_stride)) return 0;
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)slot_idx->ptr, (const float *)top_w->ptr, w_dn_pool->ptr,
                n_tokens, n_slots, top_k, ff_exp, latent_dim);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
            (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
            n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
        (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down_buf");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1323-1338. */
extern "C" int ds4_gpu_m5_dense_gemv_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim) {
    const uint64_t stride = m5_gpu::row_bytes(weight_type, in_dim);
    if (!stride || !n_tokens || !in_dim || !out_dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * out_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * in_dim * sizeof(float))) return 0;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_offset, (uint64_t)out_dim * stride);
    if (!W) return 0;
    const m5_gpu::LaunchDense fn{
        (float *)out->ptr, W, (const float *)x->ptr, n_tokens, in_dim, out_dim, stride,
        dim3((out_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 dense_gemv");
}

/* pr-1421 ds4_mistral5_cuda.cuh:1340-1354. */
extern "C" int ds4_gpu_m5_tp_filter_experts_tensor(
        ds4_gpu_tensor *idx_out, ds4_gpu_tensor *w_out,
        const ds4_gpu_tensor *idx_in, const ds4_gpu_tensor *w_in,
        uint32_t count, uint32_t exp_first, uint32_t exp_count) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(idx_out, (uint64_t)count * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(w_out, (uint64_t)count * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_in, (uint64_t)count * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(w_in, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::tp_filter_experts_kernel<<<(count + 63u) / 64u, 64, 0, cuda_decode_stream()>>>(
        (int32_t *)idx_out->ptr, (float *)w_out->ptr,
        (const int32_t *)idx_in->ptr, (const float *)w_in->ptr,
        count, exp_first, exp_count);
    return m5_gpu::ok_launch("Mistral 5 tp_filter_experts");
}
