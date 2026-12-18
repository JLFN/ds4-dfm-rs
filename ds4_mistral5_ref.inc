/* Mistral 5 (Nano / Flash / Mini) CPU reference forward.
 *
 * Mirrors pr-1421 (0454c459) ds4.c:
 *   helpers and state init ........ :73233-73422
 *   GDP scan ....................... :73443-73530
 *   NoPE MQA + DSA top-k ........... :73531-73632
 *   dense FFN and Latent Shortcut MoE                               :73633-73712
 *   forward token .................. :74110-74172
 *   MTP predict .................... :74174-74320
 * The reference uses plain dequantized row dot products and is the parity
 * oracle for the CUDA graph (Phase 3), not an inference path. Weight layouts
 * follow gguf-tools/mistral5_convert.py:787-962 and the GGUF quant formats
 * already decoded in ds4.c (dots3_dequant_q8_0, q2_k_value_f32,
 * dots3_dequant_iq2_xxs_block). MXFP4 decoding is pr-1421 ds4.c:4703-4713,
 * matching gguf-tools/quants.c:1299-1360. */

struct ds4_m5_ref_state {
    uint32_t cap;
    bool kv_nvfp4;
    uint64_t kv_row_bytes;             /* F32: kv_dim*4; NVFP4: blocks*36 */
    uint64_t idx_row_bytes;            /* F32: id*4; NVFP4: padded blocks*36 */
    uint8_t *kv_k[DS4_MAX_LAYER];      /* [cap, kv_row_bytes] */
    uint8_t *kv_v[DS4_MAX_LAYER];      /* [cap, kv_row_bytes] */
    uint8_t *idx_k[DS4_MAX_LAYER];     /* [cap, idx_row_bytes] */
    float *gdp_state[DS4_MAX_LAYER];   /* [v_heads, qk_d, v_d] */
    float *gdp_q_hist[DS4_MAX_LAYER];  /* [ck-1, qk_dim] */
    float *gdp_k_hist[DS4_MAX_LAYER];  /* [ck-1, nh*qk_dim] */
    float *gdp_v_hist[DS4_MAX_LAYER];  /* [ck-1, nh*v_dim] */
    float *last_h;                     /* [E] trunk readout for MTP */
    float *last_h_prev;                /* [E] previous trunk readout */
    uint8_t *mtp_kv_k;                 /* [cap, kv_row_bytes] MTP attention KV */
    uint8_t *mtp_kv_v;                 /* [cap, kv_row_bytes] */
    uint8_t *mtp_idx_k;                /* [cap, idx_row_bytes] */
    uint32_t mtp_pos;
    const ds4_vision_span *vis_spans;
    size_t vis_span_count;
    float *snap_gdp_state[DS4_MAX_LAYER];
    float *snap_gdp_q_hist[DS4_MAX_LAYER];
    float *snap_gdp_k_hist[DS4_MAX_LAYER];
    float *snap_gdp_v_hist[DS4_MAX_LAYER];
};
typedef struct ds4_m5_ref_state mistral5_ref_state;

static inline float m5_e8m0_to_f32(uint8_t e) {
    const uint32_t bits = e == 0 ? 0x00400000u : (uint32_t)e << 23;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static const float m5_mxfp4_values[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/* NVFP4 KV cache reference helpers (JLFN/llama.cpp commit
 * 2b885b18da1864bfde34ae200b8f6569adfabdd0): block layout
 * ggml/src/ggml-common.h:224-230, quantization cpy-utils.cuh:189-208,
 * dequantization cpy.cu:127-141, UE4M3/E2M1 conversion
 * common-float.cuh:23-50,66-139. Values table is the reference doubled
 * LUT (ggml/src/ggml-common.h:1136-1141) paired with half-scale UE4M3. */
#define M5_REF_NVFP4_QK 64u
#define M5_REF_NVFP4_SUB 16u
#define M5_REF_NVFP4_BLK 36u

static const float m5_ref_nvfp4_values[16] = {
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f, 12.0f,
     0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

static uint8_t m5_ref_fp32_to_f8_e4m3(float x) {
    const uint8_t sign = signbit(x) ? 0x80u : 0u;
    x = fabsf(x);
    if (isnan(x)) return (uint8_t)(sign | 0x7Fu);
    if (x == 0.0f) return sign;
    if (isinf(x) || x >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (x < 0.015625f) return (uint8_t)(sign | (uint8_t)lrintf(x * 512.0f));
    int exp = 0;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = (int)lrintf((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) { encoded_man = 0; encoded_exp++; }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | (uint8_t)(encoded_exp << 3) | (uint8_t)encoded_man);
}

static uint8_t m5_ref_fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    return (uint8_t)(m5_ref_fp32_to_f8_e4m3(x) & 0x7Fu);
}

static float m5_ref_ue4m3_to_fp32(uint8_t x) {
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

static uint8_t m5_ref_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x) * e;
    static const float pos_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int best_i = 0;
    float best_err = fabsf(ax - pos_lut[0]);
    for (int i = 1; i < 8; i++) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) { best_err = err; best_i = i; }
    }
    return (uint8_t)(best_i | sign_bit);
}

/* Quantizes `dim` values (zero-padding to whole 64-value blocks) into the
 * reference 36-byte block rows. */
static void m5_ref_nvfp4_quantize_row(const float *src, uint8_t *dst,
                                      uint32_t dim) {
    const uint32_t blocks = (dim + M5_REF_NVFP4_QK - 1u) / M5_REF_NVFP4_QK;
    for (uint32_t b = 0; b < blocks; b++) {
        uint8_t *blk = dst + (uint64_t)b * M5_REF_NVFP4_BLK;
        for (uint32_t s = 0; s < M5_REF_NVFP4_QK / M5_REF_NVFP4_SUB; s++) {
            const uint32_t base = b * M5_REF_NVFP4_QK + s * M5_REF_NVFP4_SUB;
            float amax = 0.0f;
            for (uint32_t j = 0; j < M5_REF_NVFP4_SUB; j++) {
                const uint32_t e = base + j;
                const float v = e < dim ? src[e] : 0.0f;
                amax = fmaxf(amax, fabsf(v));
            }
            const uint8_t ue = m5_ref_fp32_to_ue4m3(amax / 6.0f);
            blk[s] = ue;
            const float d_half = m5_ref_ue4m3_to_fp32(ue);
            const float inv_d = d_half > 0.0f ? (0.5f / d_half) : 0.0f;
            for (uint32_t j = 0; j < M5_REF_NVFP4_SUB / 2; j++) {
                const uint32_t e0 = base + j;
                const uint32_t e1 = base + M5_REF_NVFP4_SUB / 2 + j;
                const float x0 = e0 < dim ? src[e0] : 0.0f;
                const float x1 = e1 < dim ? src[e1] : 0.0f;
                const uint8_t c0 = m5_ref_fp4_e2m1(x0, inv_d);
                const uint8_t c1 = m5_ref_fp4_e2m1(x1, inv_d);
                blk[4u + s * (M5_REF_NVFP4_SUB / 2) + j] = (uint8_t)(c0 | (c1 << 4));
            }
        }
    }
}

static float m5_ref_nvfp4_get(const uint8_t *row, uint32_t elem) {
    const uint32_t blk = elem >> 6;
    const uint32_t rem = elem & 63u;
    const uint32_t sub = rem >> 4;
    const uint32_t in_sub = rem & 15u;
    const uint8_t *b = row + (uint64_t)blk * M5_REF_NVFP4_BLK;
    const uint8_t q = b[4u + sub * (M5_REF_NVFP4_SUB / 2) + (in_sub & 7u)];
    const uint32_t nib = in_sub >= 8u ? (q >> 4) : (q & 0x0Fu);
    return m5_ref_ue4m3_to_fp32(b[sub]) * m5_ref_nvfp4_values[nib];
}

static float m5_ref_cache_get(const uint8_t *row, uint32_t elem, bool nvfp4) {
    return nvfp4 ? m5_ref_nvfp4_get(row, elem) : ((const float *)row)[elem];
}

/* One dequantized row (pr-1421 ds4.c:72229-72310). */
static void m5_ref_row(const ds4_model *m, const ds4_tensor *t,
                       uint64_t row, float *out) {
    const uint64_t n = t->dim[0];
    switch (t->type) {
    case DS4_TENSOR_F32:
        memcpy(out, (const float *)tensor_data(m, t) + row * n,
               n * sizeof(float));
        break;
    case DS4_TENSOR_F16: {
        const uint16_t *p = (const uint16_t *)tensor_data(m, t) + row * n;
        for (uint64_t i = 0; i < n; i++) out[i] = f16_to_f32(p[i]);
        break;
    }
    case DS4_TENSOR_BF16: {
        const uint16_t *p = (const uint16_t *)tensor_data(m, t) + row * n;
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t u = (uint32_t)p[i] << 16;
            memcpy(&out[i], &u, sizeof(float));
        }
        break;
    }
    case DS4_TENSOR_Q8_0: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) +
                           row * blocks * 34u;
        dots3_dequant_q8_0(p, out, n);
        break;
    }
    case DS4_TENSOR_Q4_0: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) +
                           row * blocks * 18u;
        for (uint64_t b = 0; b < blocks; b++, p += 18u) {
            uint16_t dh;
            memcpy(&dh, p, sizeof(dh));
            const float d = f16_to_f32(dh);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * ((float)(p[2 + j] & 0x0fu) - 8.0f);
                out[b * 32u + 16u + j] =
                    d * ((float)(p[2 + j] >> 4) - 8.0f);
            }
        }
        break;
    }
    case DS4_TENSOR_Q4_K: {
        const uint64_t blocks = n / 256u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) +
                           row * blocks * 144u;
        for (uint64_t b = 0; b < blocks; b++, p += 144u) {
            uint16_t dh, mh;
            memcpy(&dh, p, 2);
            memcpy(&mh, p + 2, 2);
            const float d = f16_to_f32(dh), dmin = f16_to_f32(mh);
            const uint8_t *sc = p + 4;
            for (uint32_t g = 0; g < 8u; g++) {
                uint32_t s, mn;
                if (g < 4u) {
                    s = sc[g] & 63u;
                    mn = sc[g + 4] & 63u;
                } else {
                    s = (sc[g + 4] & 0xFu) | ((sc[g - 4] & 0xC0u) >> 2);
                    mn = (sc[g + 4] >> 4) | ((sc[g] & 0xC0u) >> 2);
                }
                const float ds = d * (float)s, dm = dmin * (float)mn;
                const uint8_t *qs = p + 16 + (g >> 1) * 32u;
                const uint32_t shift = (g & 1u) * 4u;
                for (uint32_t j = 0; j < 32u; j++) {
                    out[b * 256u + g * 32u + j] =
                        ds * (float)((qs[j] >> shift) & 0xFu) - dm;
                }
            }
        }
        break;
    }
    case DS4_TENSOR_MXFP4: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) +
                           row * blocks * 17u;
        for (uint64_t b = 0; b < blocks; b++, p += 17u) {
            const float d = m5_e8m0_to_f32(p[0]);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * m5_mxfp4_values[p[1 + j] & 0x0fu];
                out[b * 32u + 16u + j] =
                    d * m5_mxfp4_values[p[1 + j] >> 4];
            }
        }
        break;
    }
    case DS4_TENSOR_Q2_K: {
        const uint64_t blocks = n / 256u;
        const block_q2_K *p = (const block_q2_K *)((const uint8_t *)
            tensor_data(m, t) + row * blocks * 84u);
        for (uint64_t k = 0; k < blocks * 256u; k++) {
            out[k] = q2_k_value_f32(p, (uint32_t)k);
        }
        break;
    }
    case DS4_TENSOR_IQ2_XXS: {
        const uint64_t blocks = n / 256u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) +
                           row * blocks * 66u;
        for (uint64_t b = 0; b < blocks; b++, p += 66u) {
            dots3_dequant_iq2_xxs_block((const block_iq2_xxs *)(const void *)p,
                                        out + b * 256u);
        }
        break;
    }
    default:
        ds4_die("Mistral 5 reference: unsupported tensor type");
    }
}

static void m5_ref_matvec_rows(
        const ds4_model *m, const ds4_tensor *w, uint64_t row0,
        uint64_t n_rows, const float *x, float *out) {
    const uint64_t n = w->dim[0];
    float *row = xmalloc(n * sizeof(float));
    for (uint64_t r = 0; r < n_rows; r++) {
        m5_ref_row(m, w, row0 + r, row);
        double acc = 0.0;
        for (uint64_t i = 0; i < n; i++) acc += (double)row[i] * x[i];
        out[r] = (float)acc;
    }
    free(row);
}

static void m5_ref_matvec(const ds4_model *m, const ds4_tensor *w,
                          const float *x, float *out) {
    m5_ref_matvec_rows(m, w, 0, w->ndim >= 2 ? w->dim[1] : 1u, x, out);
}

static const float *m5_ref_f32(const ds4_model *m, const ds4_tensor *t) {
    if (t->type != DS4_TENSOR_F32) {
        ds4_die("Mistral 5 reference: expected an F32 tensor");
    }
    return (const float *)tensor_data(m, t);
}

static void m5_ref_rms(float *out, const float *x, const float *g,
                       uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * scale * (g ? g[i] : 1.0f);
    }
}

static void m5_ref_grouped_rms(float *out, const float *x, const float *g,
                               uint32_t groups, uint32_t n, float eps) {
    for (uint32_t s = 0; s < groups; s++) {
        m5_ref_rms(out + (uint64_t)s * n, x + (uint64_t)s * n,
                   g ? g + (uint64_t)s * n : NULL, n, eps);
    }
}

static float m5_ref_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

static float m5_sigmoidf(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x))
                     : expf(x) / (1.0f + expf(x));
}

static float m5_siluf(float x) {
    return x * m5_sigmoidf(x);
}

static float m5_logsigmoidf(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : x - log1pf(expf(x));
}

static void m5_layernorm(float *out, const float *x, const float *g,
                         const float *b, uint32_t n, float eps) {
    double mean = 0.0;
    for (uint32_t i = 0; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        const double d = (double)x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / sqrtf((float)(var / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = ((x[i] - (float)mean) * inv) * g[i] + b[i];
    }
}

static void m5_sqrelu_inplace(float *x, uint32_t n, float clamp_scale) {
    for (uint32_t i = 0; i < n; i++) {
        float v = x[i];
        if (clamp_scale > 0.0f) v = clamp_scale * tanhf(v / clamp_scale);
        x[i] = v > 0.0f ? v * v : 0.0f;
    }
}

static void m5_wr_read(float *out, const float *R, const float *read_logits,
                       uint32_t wr, uint32_t E) {
    memset(out, 0, E * sizeof(float));
    for (uint32_t k = 0; k < wr; k++) {
        const float wk = m5_sigmoidf(read_logits[k]);
        const float *Rk = R + (uint64_t)k * E;
        for (uint32_t d = 0; d < E; d++) out[d] += wk * Rk[d];
    }
}

static void m5_wr_write(float *R, const float *u, const float *write_logits,
                        const float *retain_logits, uint32_t wr,
                        uint32_t E, float max_forget) {
    for (uint32_t k = 0; k < wr; k++) {
        const float gamma =
            1.0f - max_forget * m5_sigmoidf(-retain_logits[k]);
        const float wk = 2.0f * m5_sigmoidf(write_logits[k]);
        float *Rk = R + (uint64_t)k * E;
        for (uint32_t d = 0; d < E; d++) Rk[d] = gamma * Rk[d] + wk * u[d];
    }
}

static void mistral5_ref_state_init_kv(mistral5_ref_state *st, uint32_t cap,
                                       bool nvfp4) {
    memset(st, 0, sizeof(*st));
    st->cap = cap;
    st->kv_nvfp4 = nvfp4;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t id = g_ds4_m5.dsa_head_dim;
    const uint64_t id_pad = id ? ((id + 63u) / 64u) * 64u : 0u;
    if (nvfp4 && (DS4_N_HEAD_KV != 1u || (DS4_N_HEAD_DIM % 64u) != 0u)) {
        ds4_die("mistral5 NVFP4 KV cache requires head_count_kv=1 and key_length % 64 == 0");
    }
    st->kv_row_bytes = nvfp4 ? (kv_dim / 64u) * 36u : kv_dim * sizeof(float);
    st->idx_row_bytes = g_ds4_m5.dsa_n_head > 0
        ? (nvfp4 ? (id_pad / 64u) * 36u : id * sizeof(float)) : 0u;
    const uint64_t qk_dim = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t v_dim = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t nh = g_ds4_m5.gdp_num_householder;
    const uint64_t hist_t = g_ds4_m5.gdp_conv_kernel > 1u
        ? g_ds4_m5.gdp_conv_kernel - 1u : 0u;
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
        if (ds4_m5_is_attn(il)) {
            st->kv_k[il] = xcalloc((size_t)cap * st->kv_row_bytes, 1);
            st->kv_v[il] = xcalloc((size_t)cap * st->kv_row_bytes, 1);
            if (g_ds4_m5.dsa_n_head > 0) {
                st->idx_k[il] = xcalloc((size_t)cap * st->idx_row_bytes, 1);
            }
        } else if (ds4_m5_is_gdp(il)) {
            st->gdp_state[il] = xcalloc(
                (size_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_qk_head_dim *
                g_ds4_m5.gdp_v_head_dim, sizeof(float));
            if (hist_t > 0) {
                st->gdp_q_hist[il] = xcalloc((size_t)hist_t * qk_dim,
                                             sizeof(float));
                st->gdp_k_hist[il] = xcalloc((size_t)hist_t * nh * qk_dim,
                                             sizeof(float));
                st->gdp_v_hist[il] = xcalloc((size_t)hist_t * nh * v_dim,
                                             sizeof(float));
            }
            if (DS4_N_NEXTN_PREDICT > 0) {
                st->snap_gdp_state[il] = xcalloc(
                    (size_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_qk_head_dim *
                    g_ds4_m5.gdp_v_head_dim, sizeof(float));
                if (hist_t > 0) {
                    st->snap_gdp_q_hist[il] = xcalloc((size_t)hist_t * qk_dim,
                                                      sizeof(float));
                    st->snap_gdp_k_hist[il] =
                        xcalloc((size_t)hist_t * nh * qk_dim, sizeof(float));
                    st->snap_gdp_v_hist[il] =
                        xcalloc((size_t)hist_t * nh * v_dim, sizeof(float));
                }
            }
        }
    }
    if (DS4_N_NEXTN_PREDICT > 0) {
        st->last_h = xcalloc(DS4_N_EMBD, sizeof(float));
        st->last_h_prev = xcalloc(DS4_N_EMBD, sizeof(float));
        st->mtp_kv_k = xcalloc((size_t)cap * st->kv_row_bytes, 1);
        st->mtp_kv_v = xcalloc((size_t)cap * st->kv_row_bytes, 1);
        if (g_ds4_m5.dsa_n_head > 0) {
            st->mtp_idx_k = xcalloc((size_t)cap * st->idx_row_bytes, 1);
        }
        st->mtp_pos = 0;
    }
}

static void mistral5_ref_state_init(mistral5_ref_state *st, uint32_t cap) {
    mistral5_ref_state_init_kv(st, cap, false);
}

static void mistral5_ref_state_reset(mistral5_ref_state *st) {
    if (!st || st->cap == 0) return;
    const uint64_t qk_dim = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t v_dim = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t nh = g_ds4_m5.gdp_num_householder;
    const uint64_t hist_t = g_ds4_m5.gdp_conv_kernel > 1u
        ? g_ds4_m5.gdp_conv_kernel - 1u : 0u;
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
        if (st->kv_k[il]) memset(st->kv_k[il], 0, (size_t)st->cap * st->kv_row_bytes);
        if (st->kv_v[il]) memset(st->kv_v[il], 0, (size_t)st->cap * st->kv_row_bytes);
        if (st->idx_k[il]) memset(st->idx_k[il], 0, (size_t)st->cap * st->idx_row_bytes);
        if (st->gdp_state[il]) {
            memset(st->gdp_state[il], 0,
                   (size_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_qk_head_dim *
                   g_ds4_m5.gdp_v_head_dim * sizeof(float));
        }
        if (st->gdp_q_hist[il]) memset(st->gdp_q_hist[il], 0, (size_t)hist_t * qk_dim * sizeof(float));
        if (st->gdp_k_hist[il]) memset(st->gdp_k_hist[il], 0, (size_t)hist_t * nh * qk_dim * sizeof(float));
        if (st->gdp_v_hist[il]) memset(st->gdp_v_hist[il], 0, (size_t)hist_t * nh * v_dim * sizeof(float));
    }
    if (st->last_h) memset(st->last_h, 0, DS4_N_EMBD * sizeof(float));
    if (st->last_h_prev) memset(st->last_h_prev, 0, DS4_N_EMBD * sizeof(float));
    if (st->mtp_kv_k) memset(st->mtp_kv_k, 0, (size_t)st->cap * st->kv_row_bytes);
    if (st->mtp_kv_v) memset(st->mtp_kv_v, 0, (size_t)st->cap * st->kv_row_bytes);
    if (st->mtp_idx_k) memset(st->mtp_idx_k, 0, (size_t)st->cap * st->idx_row_bytes);
    st->mtp_pos = 0;
}

static void mistral5_ref_state_free(mistral5_ref_state *st) {
    if (!st) return;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        free(st->kv_k[il]);
        free(st->kv_v[il]);
        free(st->idx_k[il]);
        free(st->gdp_state[il]);
        free(st->gdp_q_hist[il]);
        free(st->gdp_k_hist[il]);
        free(st->gdp_v_hist[il]);
        free(st->snap_gdp_state[il]);
        free(st->snap_gdp_q_hist[il]);
        free(st->snap_gdp_k_hist[il]);
        free(st->snap_gdp_v_hist[il]);
    }
    free(st->last_h);
    free(st->last_h_prev);
    free(st->mtp_kv_k);
    free(st->mtp_kv_v);
    free(st->mtp_idx_k);
    memset(st, 0, sizeof(*st));
}

static void mistral5_ref_snap_save(mistral5_ref_state *st) {
    if (!st) return;
    const uint64_t qk_dim = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t v_dim = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t nh = g_ds4_m5.gdp_num_householder;
    const uint64_t hist_t = g_ds4_m5.gdp_conv_kernel > 1u
        ? g_ds4_m5.gdp_conv_kernel - 1u : 0u;
    const size_t s_bytes = (size_t)g_ds4_m5.gdp_v_head *
                           g_ds4_m5.gdp_qk_head_dim *
                           g_ds4_m5.gdp_v_head_dim * sizeof(float);
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
        if (!ds4_m5_is_gdp(il)) continue;
        if (st->snap_gdp_state[il]) memcpy(st->snap_gdp_state[il], st->gdp_state[il], s_bytes);
        if (hist_t > 0) {
            if (st->snap_gdp_q_hist[il]) memcpy(st->snap_gdp_q_hist[il], st->gdp_q_hist[il], (size_t)hist_t * qk_dim * sizeof(float));
            if (st->snap_gdp_k_hist[il]) memcpy(st->snap_gdp_k_hist[il], st->gdp_k_hist[il], (size_t)hist_t * nh * qk_dim * sizeof(float));
            if (st->snap_gdp_v_hist[il]) memcpy(st->snap_gdp_v_hist[il], st->gdp_v_hist[il], (size_t)hist_t * nh * v_dim * sizeof(float));
        }
    }
}

static void mistral5_ref_snap_restore(mistral5_ref_state *st) {
    if (!st) return;
    const uint64_t qk_dim = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t v_dim = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t nh = g_ds4_m5.gdp_num_householder;
    const uint64_t hist_t = g_ds4_m5.gdp_conv_kernel > 1u
        ? g_ds4_m5.gdp_conv_kernel - 1u : 0u;
    const size_t s_bytes = (size_t)g_ds4_m5.gdp_v_head *
                           g_ds4_m5.gdp_qk_head_dim *
                           g_ds4_m5.gdp_v_head_dim * sizeof(float);
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
        if (!ds4_m5_is_gdp(il)) continue;
        if (st->snap_gdp_state[il]) memcpy(st->gdp_state[il], st->snap_gdp_state[il], s_bytes);
        if (hist_t > 0) {
            if (st->snap_gdp_q_hist[il]) memcpy(st->gdp_q_hist[il], st->snap_gdp_q_hist[il], (size_t)hist_t * qk_dim * sizeof(float));
            if (st->snap_gdp_k_hist[il]) memcpy(st->gdp_k_hist[il], st->snap_gdp_k_hist[il], (size_t)hist_t * nh * qk_dim * sizeof(float));
            if (st->snap_gdp_v_hist[il]) memcpy(st->gdp_v_hist[il], st->snap_gdp_v_hist[il], (size_t)hist_t * nh * v_dim * sizeof(float));
        }
    }
}

static void m5_conv_silu_step(float *hist, const float *x, const float *cw,
                              float *out, uint32_t C, uint32_t ck) {
    const uint32_t hist_t = ck > 1u ? ck - 1u : 0u;
    for (uint32_t c = 0; c < C; c++) {
        const float *wc = cw + (uint64_t)c * ck;
        float s = 0.0f;
        for (uint32_t t = 0; t < hist_t; t++) {
            s += wc[t] * hist[(uint64_t)t * C + c];
        }
        s += wc[hist_t] * x[c];
        out[c] = m5_siluf(s);
    }
    if (hist_t > 0) {
        if (hist_t > 1u) {
            memmove(hist, hist + C, (size_t)(hist_t - 1u) * C * sizeof(float));
        }
        memcpy(hist + (uint64_t)(hist_t - 1u) * C, x, (size_t)C * sizeof(float));
    }
}

static void mistral5_ref_gdp(const ds4_model *m, const ds4_layer_weights *l,
                             uint32_t il, mistral5_ref_state *st,
                             const float *x, float *out) {
    const uint32_t qk_h = g_ds4_m5.gdp_qk_head, v_h = g_ds4_m5.gdp_v_head;
    const uint32_t qk_d = g_ds4_m5.gdp_qk_head_dim, v_d = g_ds4_m5.gdp_v_head_dim;
    const uint32_t qk_dim = qk_h * qk_d, v_dim = v_h * v_d;
    const uint32_t nh = g_ds4_m5.gdp_num_householder, ck = g_ds4_m5.gdp_conv_kernel;
    const uint32_t group_rep = v_h / qk_h;

    float *q_raw = xmalloc(qk_dim * sizeof(float));
    float *k_raw = xmalloc((size_t)nh * qk_dim * sizeof(float));
    float *v_raw = xmalloc((size_t)nh * v_dim * sizeof(float));
    float *q = xmalloc(qk_dim * sizeof(float));
    float *k = xmalloc((size_t)nh * qk_dim * sizeof(float));
    float *v = xmalloc((size_t)nh * v_dim * sizeof(float));
    float *dec_raw = xmalloc(v_h * sizeof(float));
    float *beta_raw = xmalloc((size_t)nh * v_h * sizeof(float));
    float *gate_raw = xmalloc(v_dim * sizeof(float));
    float *o = xcalloc(v_dim, sizeof(float));
    float *gated = xmalloc(v_dim * sizeof(float));
    float *normed_o = xmalloc(v_dim * sizeof(float));

    m5_ref_matvec(m, l->m5_gdp_q, x, q_raw);
    m5_ref_matvec(m, l->m5_gdp_k, x, k_raw);
    m5_ref_matvec(m, l->m5_gdp_v, x, v_raw);
    m5_ref_matvec(m, l->m5_gdp_decay, x, dec_raw);
    m5_ref_matvec(m, l->m5_gdp_beta, x, beta_raw);
    m5_ref_matvec(m, l->m5_gdp_gate, x, gate_raw);

    m5_conv_silu_step(st->gdp_q_hist[il], q_raw,
                      m5_ref_f32(m, l->m5_gdp_q_conv), q, qk_dim, ck);
    m5_conv_silu_step(st->gdp_k_hist[il], k_raw,
                      m5_ref_f32(m, l->m5_gdp_k_conv), k, nh * qk_dim, ck);
    m5_conv_silu_step(st->gdp_v_hist[il], v_raw,
                      m5_ref_f32(m, l->m5_gdp_v_conv), v, nh * v_dim, ck);

    const float q_scale = 1.0f / sqrtf((float)qk_d);
    for (uint32_t h = 0; h < qk_h; h++) {
        float *qh = q + (uint64_t)h * qk_d;
        double ss = 0.0;
        for (uint32_t d = 0; d < qk_d; d++) ss += (double)qh[d] * qh[d];
        const float inv = (1.0f / sqrtf((float)ss + 1e-6f)) * q_scale;
        for (uint32_t d = 0; d < qk_d; d++) qh[d] *= inv;
        for (uint32_t u = 0; u < nh; u++) {
            float *khu = k + (uint64_t)(h * nh + u) * qk_d;
            double kss = 0.0;
            for (uint32_t d = 0; d < qk_d; d++) kss += (double)khu[d] * khu[d];
            const float kinv = 1.0f / sqrtf((float)kss + 1e-6f);
            for (uint32_t d = 0; d < qk_d; d++) khu[d] *= kinv;
        }
    }

    const float *a_log = m5_ref_f32(m, l->m5_gdp_a_log);
    const float *dt_b = m5_ref_f32(m, l->m5_gdp_dt_bias);
    const float lb = g_ds4_m5.gdp_decay_lower_bound;

    for (uint32_t h = 0; h < v_h; h++) {
        const uint32_t qkh = h / group_rep;
        float ld = -expf(a_log[h]) * m5_ref_softplus(dec_raw[h] + dt_b[h]);
        if (lb < 0.0f && ld < lb) ld = lb;
        const float g_decay = expf(ld);
        float *S = st->gdp_state[il] + (uint64_t)h * qk_d * v_d;
        for (uint32_t idx = 0; idx < qk_d * v_d; idx++) S[idx] *= g_decay;
        for (uint32_t u = 0; u < nh; u++) {
            const float beta = m5_sigmoidf(beta_raw[h * nh + u]);
            const float *ku = k + (uint64_t)(qkh * nh + u) * qk_d;
            const float *vu = v + (uint64_t)(h * nh + u) * v_d;
            for (uint32_t j = 0; j < v_d; j++) {
                float v_pred = 0.0f;
                for (uint32_t i = 0; i < qk_d; i++) v_pred += S[i * v_d + j] * ku[i];
                const float diff = (vu[j] - v_pred) * beta;
                for (uint32_t i = 0; i < qk_d; i++) S[i * v_d + j] += ku[i] * diff;
            }
        }
        const float *qh = q + (uint64_t)qkh * qk_d;
        float *oh = o + (uint64_t)h * v_d;
        for (uint32_t j = 0; j < v_d; j++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < qk_d; i++) acc += S[i * v_d + j] * qh[i];
            oh[j] = acc;
        }
    }

    for (uint32_t i = 0; i < v_dim; i++) gated[i] = o[i] * m5_siluf(gate_raw[i]);
    m5_ref_grouped_rms(normed_o, gated, m5_ref_f32(m, l->m5_gdp_o_norm),
                       qk_h, v_dim / qk_h, DS4_RMS_EPS);
    m5_ref_matvec(m, l->m5_gdp_out, normed_o, out);

    free(normed_o); free(gated); free(o); free(gate_raw); free(beta_raw); free(dec_raw);
    free(v); free(k); free(q); free(v_raw); free(k_raw); free(q_raw);
}

static void mistral5_ref_attention(const ds4_model *m,
                                   const ds4_layer_weights *l, uint32_t il,
                                   mistral5_ref_state *st, const float *x,
                                   uint32_t pos, float *out) {
    const uint32_t E = DS4_N_EMBD, H = DS4_N_HEAD, HD = DS4_N_HEAD_DIM;
    const uint32_t KV_H = DS4_N_HEAD_KV, KV_DIM = KV_H * HD;
    if (pos >= st->cap) ds4_die("mistral5 CPU state capacity exceeded");

    float *q = xmalloc((size_t)H * HD * sizeof(float));
    uint8_t *krow = st->kv_k[il] + (uint64_t)pos * st->kv_row_bytes;
    uint8_t *vrow = st->kv_v[il] + (uint64_t)pos * st->kv_row_bytes;
    m5_ref_matvec(m, l->attn_q, x, q);
    if (st->kv_nvfp4) {
        float *kraw = xmalloc((size_t)KV_DIM * sizeof(float));
        float *vraw = xmalloc((size_t)KV_DIM * sizeof(float));
        m5_ref_matvec(m, l->attn_k, x, kraw);
        m5_ref_matvec(m, l->attn_v, x, vraw);
        m5_ref_nvfp4_quantize_row(kraw, krow, KV_DIM);
        m5_ref_nvfp4_quantize_row(vraw, vrow, KV_DIM);
        free(vraw);
        free(kraw);
    } else {
        m5_ref_matvec(m, l->attn_k, x, (float *)krow);
        m5_ref_matvec(m, l->attn_v, x, (float *)vrow);
    }

    uint32_t n_sel = pos + 1u;
    uint32_t *sel = xmalloc((size_t)(pos + 1u) * sizeof(uint32_t));
    if (g_ds4_m5.dsa_n_head > 0) {
        const uint32_t ih = g_ds4_m5.dsa_n_head, id = g_ds4_m5.dsa_head_dim;
        float *qin = xmalloc(E * sizeof(float));
        float *qi = xmalloc((size_t)ih * id * sizeof(float));
        float *ki_raw = xmalloc(id * sizeof(float));
        float *wi = xmalloc(ih * sizeof(float));
        m5_layernorm(qin, x, m5_ref_f32(m, l->m5_idx_q_norm),
                     m5_ref_f32(m, l->m5_idx_q_norm_bias), E, 1e-6f);
        m5_ref_matvec(m, l->m5_idx_wq_b, qin, qi);
        m5_ref_matvec(m, l->m5_idx_wk, x, ki_raw);
        uint8_t *idx_row = st->idx_k[il] + (uint64_t)pos * st->idx_row_bytes;
        if (st->kv_nvfp4) {
            float *ki_norm = xmalloc(id * sizeof(float));
            m5_layernorm(ki_norm, ki_raw,
                         m5_ref_f32(m, l->m5_idx_k_norm),
                         m5_ref_f32(m, l->m5_idx_k_norm_bias), id, 1e-6f);
            m5_ref_nvfp4_quantize_row(ki_norm, idx_row, id);
            free(ki_norm);
        } else {
            m5_layernorm((float *)idx_row, ki_raw,
                         m5_ref_f32(m, l->m5_idx_k_norm),
                         m5_ref_f32(m, l->m5_idx_k_norm_bias), id, 1e-6f);
        }
        m5_ref_matvec(m, l->m5_idx_weights, x, wi);
        const float w_scale = 1.0f / sqrtf((float)(id * ih));
        for (uint32_t h = 0; h < ih; h++) wi[h] *= w_scale;

        if (pos + 1u > g_ds4_m5.dsa_top_k) {
            const uint32_t topk = g_ds4_m5.dsa_top_k;
            float *best_sc = xmalloc(topk * sizeof(float));
            uint32_t *best_idx = xmalloc(topk * sizeof(uint32_t));
            for (uint32_t t = 0; t < topk; t++) {
                best_sc[t] = -FLT_MAX;
                best_idx[t] = UINT32_MAX;
            }
            for (uint32_t j = 0; j <= pos; j++) {
                const uint8_t *kj = st->idx_k[il] + (uint64_t)j * st->idx_row_bytes;
                float sc = 0.0f;
                for (uint32_t h = 0; h < ih; h++) {
                    const float *qih = qi + (uint64_t)h * id;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < id; d++) {
                        dot += qih[d] * m5_ref_cache_get(kj, d, st->kv_nvfp4);
                    }
                    if (dot > 0.0f) sc += wi[h] * dot;
                }
                uint32_t ins = topk;
                while (ins > 0 && (sc > best_sc[ins - 1u] ||
                       (sc == best_sc[ins - 1u] && j < best_idx[ins - 1u]))) {
                    ins--;
                }
                if (ins < topk) {
                    for (uint32_t t = topk - 1u; t > ins; t--) {
                        best_sc[t] = best_sc[t - 1u];
                        best_idx[t] = best_idx[t - 1u];
                    }
                    best_sc[ins] = sc;
                    best_idx[ins] = j;
                }
            }
            memcpy(sel, best_idx, topk * sizeof(uint32_t));
            n_sel = topk;
            free(best_idx); free(best_sc);
        } else {
            for (uint32_t j = 0; j <= pos; j++) sel[j] = j;
        }
        free(wi); free(ki_raw); free(qi); free(qin);
    } else {
        for (uint32_t j = 0; j <= pos; j++) sel[j] = j;
    }

    const float scale = 1.0f / sqrtf((float)HD);
    float *attn_o = xcalloc((size_t)H * HD, sizeof(float));
    float *scores = xmalloc((size_t)n_sel * sizeof(float));
    const uint32_t kv_rep = H / KV_H;
    for (uint32_t h = 0; h < H; h++) {
        const float *qh = q + (uint64_t)h * HD;
        const uint32_t kvh = h / kv_rep;
        float mx = -FLT_MAX;
        for (uint32_t s = 0; s < n_sel; s++) {
            const uint8_t *kj = st->kv_k[il] + (uint64_t)sel[s] * st->kv_row_bytes;
            float dot = 0.0f;
            for (uint32_t d = 0; d < HD; d++) {
                dot += qh[d] * m5_ref_cache_get(kj, kvh * HD + d, st->kv_nvfp4);
            }
            scores[s] = dot * scale;
            if (scores[s] > mx) mx = scores[s];
        }
        double denom = 0.0;
        for (uint32_t s = 0; s < n_sel; s++) {
            scores[s] = expf(scores[s] - mx);
            denom += (double)scores[s];
        }
        float *oh = attn_o + (uint64_t)h * HD;
        for (uint32_t s = 0; s < n_sel; s++) {
            const float p = (float)((double)scores[s] / denom);
            const uint8_t *vj = st->kv_v[il] + (uint64_t)sel[s] * st->kv_row_bytes;
            for (uint32_t d = 0; d < HD; d++) {
                oh[d] += p * m5_ref_cache_get(vj, kvh * HD + d, st->kv_nvfp4);
            }
        }
    }
    m5_ref_matvec(m, l->attn_output, attn_o, out);
    free(scores); free(attn_o); free(sel); free(q);
}

static void mistral5_ref_dense_ffn(const ds4_model *m,
                                   const ds4_layer_weights *l,
                                   const float *x, float *out) {
    const uint32_t FD = DS4_N_FF_DENSE;
    float *h = xmalloc(FD * sizeof(float));
    m5_ref_matvec(m, l->ffn_up, x, h);
    m5_sqrelu_inplace(h, FD, g_ds4_m5.sqrelu_clamp);
    m5_ref_matvec(m, l->ffn_down, h, out);
    free(h);
}

static void mistral5_ref_moe(const ds4_model *m, const ds4_layer_weights *l,
                             const float *rx, const float *sx, float *out) {
    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    const uint32_t LD = g_ds4_m5.expert_latent_dim, FE = DS4_N_FF_EXP;
    float *logits = xmalloc(NE * sizeof(float));
    m5_ref_matvec(m, l->ffn_gate_inp, rx, logits);
    const float *biases = m5_ref_f32(m, l->ffn_exp_probs_b);

    uint32_t top_idx[DS4_MAX_EXPERT_USED];
    float top_sc[DS4_MAX_EXPERT_USED];
    for (uint32_t k = 0; k < K; k++) {
        top_idx[k] = UINT32_MAX;
        top_sc[k] = -FLT_MAX;
    }
    for (uint32_t e = 0; e < NE; e++) {
        const float sc = (g_ds4_m5.router_bias_logit ? logits[e]
                                                     : m5_sigmoidf(logits[e])) +
                         biases[e];
        uint32_t ins = K;
        while (ins > 0 && (sc > top_sc[ins - 1u] ||
               (sc == top_sc[ins - 1u] && e < top_idx[ins - 1u]))) {
            ins--;
        }
        if (ins < K) {
            for (uint32_t k = K - 1u; k > ins; k--) {
                top_sc[k] = top_sc[k - 1u];
                top_idx[k] = top_idx[k - 1u];
            }
            top_sc[ins] = sc;
            top_idx[ins] = e;
        }
    }

    float ls[DS4_MAX_EXPERT_USED], wts[DS4_MAX_EXPERT_USED];
    float mx = -FLT_MAX;
    for (uint32_t k = 0; k < K; k++) {
        ls[k] = m5_logsigmoidf(logits[top_idx[k]]);
        if (ls[k] > mx) mx = ls[k];
    }
    double denom = 0.0;
    for (uint32_t k = 0; k < K; k++) {
        wts[k] = expf(ls[k] - mx);
        denom += (double)wts[k];
    }
    for (uint32_t k = 0; k < K; k++) {
        wts[k] = (float)((double)g_ds4_m5.routed_scale *
                         (double)wts[k] / denom);
    }

    float *latent = xmalloc(LD * sizeof(float));
    float *routed_acc = xcalloc(LD, sizeof(float));
    float *routed_norm = xmalloc(LD * sizeof(float));
    float *h_e = xmalloc(FE * sizeof(float));
    float *y_e = xmalloc(LD * sizeof(float));
    float *sh_out = xmalloc(E * sizeof(float));

    m5_ref_matvec(m, l->m5_moe_down_proj, rx, latent);
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t e = top_idx[k];
        m5_ref_matvec_rows(m, l->ffn_up_exps, (uint64_t)e * FE, FE,
                           latent, h_e);
        m5_sqrelu_inplace(h_e, FE, g_ds4_m5.sqrelu_clamp);
        m5_ref_matvec_rows(m, l->ffn_down_exps, (uint64_t)e * LD, LD,
                           h_e, y_e);
        const float wk = wts[k];
        for (uint32_t d = 0; d < LD; d++) routed_acc[d] += wk * y_e[d];
    }
    m5_ref_rms(routed_norm, routed_acc,
               m5_ref_f32(m, l->m5_moe_up_norm), LD, DS4_RMS_EPS);
    m5_ref_matvec(m, l->m5_moe_up_proj, routed_norm, out);

    m5_ref_matvec(m, l->ffn_up_shexp, sx, h_e);
    m5_sqrelu_inplace(h_e, FE, g_ds4_m5.sqrelu_clamp);
    m5_ref_matvec(m, l->ffn_down_shexp, h_e, sh_out);
    for (uint32_t d = 0; d < E; d++) out[d] += sh_out[d];

    free(sh_out); free(y_e); free(h_e); free(routed_norm); free(routed_acc);
    free(latent); free(logits);
}

static const float *m5_vision_row_at(const ds4_vision_span *spans,
                                     size_t n_spans, uint32_t pos) {
    if (!spans || n_spans == 0) return NULL;
    for (size_t i = 0; i < n_spans; i++) {
        const ds4_vision_span *sp = &spans[i];
        if (!sp->embedding.data || sp->embedding.token_count == 0) continue;
        if (pos >= sp->token_start &&
            pos < sp->token_start + sp->embedding.token_count) {
            return sp->embedding.data +
                   (size_t)(pos - sp->token_start) * DS4_N_EMBD;
        }
    }
    return NULL;
}

static void mistral5_ref_forward_token(const ds4_model *m,
                                       const ds4_weights *w,
                                       mistral5_ref_state *st, int token,
                                       uint32_t pos, float *logits) {
    const uint32_t E = DS4_N_EMBD, WR = g_ds4_m5.wide_residual_count;
    const uint32_t wr_dim = E * WR;
    float *R = xmalloc(wr_dim * sizeof(float));
    float *R_in = xmalloc(wr_dim * sizeof(float));
    float *tmp = xmalloc(E * sizeof(float));
    float *normed = xmalloc(E * sizeof(float));
    float *rx = xmalloc(E * sizeof(float));
    float *u = xmalloc(E * sizeof(float));

    const float *vrow = m5_vision_row_at(st->vis_spans, st->vis_span_count, pos);
    if (vrow) {
        memcpy(R, vrow, E * sizeof(float));
    } else {
        m5_ref_row(m, w->token_embd, (uint64_t)token, R);
    }
    for (uint32_t k = 1; k < WR; k++) memcpy(R + (uint64_t)k * E, R, E * sizeof(float));

    for (uint32_t il = 0; il < g_ds4_m5.n_blocks; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        memcpy(R_in, R, wr_dim * sizeof(float));

        if (ds4_m5_has_mixer(il)) {
            m5_wr_read(tmp, R, m5_ref_f32(m, l->m5_attn_read), WR, E);
            m5_ref_rms(normed, tmp, m5_ref_f32(m, l->attn_norm), E, DS4_RMS_EPS);
            if (ds4_m5_is_gdp(il)) {
                mistral5_ref_gdp(m, l, il, st, normed, u);
            } else {
                mistral5_ref_attention(m, l, il, st, normed, pos, u);
            }
            m5_wr_write(R, u, m5_ref_f32(m, l->m5_attn_write),
                        m5_ref_f32(m, l->m5_attn_retain), WR, E,
                        g_ds4_m5.wide_residual_max_forget);
        }

        if (ds4_m5_is_dense_ffn(il)) {
            m5_wr_read(tmp, R, m5_ref_f32(m, l->m5_ffn_read), WR, E);
            m5_ref_rms(normed, tmp, m5_ref_f32(m, l->ffn_norm), E, DS4_RMS_EPS);
            mistral5_ref_dense_ffn(m, l, normed, u);
            m5_wr_write(R, u, m5_ref_f32(m, l->m5_ffn_write),
                        m5_ref_f32(m, l->m5_ffn_retain), WR, E,
                        g_ds4_m5.wide_residual_max_forget);
        } else if (ds4_m5_is_moe(il)) {
            m5_wr_read(tmp, R_in, m5_ref_f32(m, l->m5_moe_sc_read), WR, E);
            m5_ref_rms(rx, tmp, m5_ref_f32(m, l->m5_moe_sc_norm), E, DS4_RMS_EPS);
            m5_wr_read(tmp, R, m5_ref_f32(m, l->m5_ffn_read), WR, E);
            m5_ref_rms(normed, tmp, m5_ref_f32(m, l->ffn_norm), E, DS4_RMS_EPS);
            mistral5_ref_moe(m, l, rx, normed, u);
            m5_wr_write(R, u, m5_ref_f32(m, l->m5_ffn_write),
                        m5_ref_f32(m, l->m5_ffn_retain), WR, E,
                        g_ds4_m5.wide_residual_max_forget);
        }
    }

    if (logits || st->last_h) {
        m5_wr_read(tmp, R, m5_ref_f32(m, w->output_wide_read), WR, E);
        m5_ref_rms(normed, tmp, m5_ref_f32(m, w->output_norm), E, DS4_RMS_EPS);
        if (st->last_h_prev && st->last_h) {
            memcpy(st->last_h_prev, st->last_h, E * sizeof(float));
        }
        if (st->last_h) memcpy(st->last_h, normed, E * sizeof(float));
        if (logits) m5_ref_matvec(m, w->output, normed, logits);
    }

    free(u); free(rx); free(normed); free(tmp); free(R_in); free(R);
}

static void mistral5_ref_mtp_predict(const ds4_model *m,
                                     const ds4_weights *w,
                                     mistral5_ref_state *st, const float *h,
                                     int tok, float *logits_out) {
    const uint32_t E = DS4_N_EMBD, FD = DS4_N_FF_DENSE;
    float *e_raw = xmalloc(E * sizeof(float));
    float *cat = xmalloc(2u * E * sizeof(float));
    float *x = xmalloc(E * sizeof(float));
    float *xn = xmalloc(E * sizeof(float));
    float *rx = w->m5_mtp_moe_sc_norm ? xmalloc(E * sizeof(float)) : NULL;
    float *y = xmalloc(E * sizeof(float));

    m5_ref_row(m, w->token_embd, (uint64_t)tok, e_raw);
    m5_ref_rms(cat, e_raw, m5_ref_f32(m, w->m5_mtp_enorm), E, DS4_RMS_EPS);
    m5_ref_rms(cat + E, h, m5_ref_f32(m, w->m5_mtp_hnorm), E, DS4_RMS_EPS);
    m5_ref_matvec(m, w->m5_mtp_eh_proj, cat, x);
    if (rx) m5_ref_rms(rx, x, m5_ref_f32(m, w->m5_mtp_moe_sc_norm), E, DS4_RMS_EPS);

    /* Optional MTP layer-0 NoPE MQA attention (+ optional DSA indexer). */
    if (w->m5_mtp_attn_q && st && st->mtp_kv_k && st->mtp_kv_v &&
        st->mtp_pos < st->cap) {
        const uint32_t H = DS4_N_HEAD, KV_H = DS4_N_HEAD_KV, HD = DS4_N_HEAD_DIM;
        const uint32_t Q_DIM = H * HD, KV_DIM = KV_H * HD;
        const uint32_t mpos = st->mtp_pos;
        const uint32_t seq_len = mpos + 1u;
        const bool has_mtp_dsa = (g_ds4_m5.dsa_n_head > 0 &&
                                  w->m5_mtp_idx_wq_b && st->mtp_idx_k);
        m5_ref_rms(xn, x, m5_ref_f32(m, w->m5_mtp_attn_norm), E, DS4_RMS_EPS);
        uint8_t *mkrow = st->mtp_kv_k + (uint64_t)mpos * st->kv_row_bytes;
        uint8_t *mvrow = st->mtp_kv_v + (uint64_t)mpos * st->kv_row_bytes;
        if (st->kv_nvfp4) {
            float *kraw = xmalloc((size_t)KV_DIM * sizeof(float));
            float *vraw = xmalloc((size_t)KV_DIM * sizeof(float));
            m5_ref_matvec(m, w->m5_mtp_attn_k, xn, kraw);
            m5_ref_matvec(m, w->m5_mtp_attn_v, xn, vraw);
            m5_ref_nvfp4_quantize_row(kraw, mkrow, KV_DIM);
            m5_ref_nvfp4_quantize_row(vraw, mvrow, KV_DIM);
            free(vraw);
            free(kraw);
        } else {
            m5_ref_matvec(m, w->m5_mtp_attn_k, xn, (float *)mkrow);
            m5_ref_matvec(m, w->m5_mtp_attn_v, xn, (float *)mvrow);
        }
        if (has_mtp_dsa) {
            const uint32_t id = g_ds4_m5.dsa_head_dim;
            float *ki_raw = xmalloc(id * sizeof(float));
            m5_ref_matvec(m, w->m5_mtp_idx_wk, xn, ki_raw);
            uint8_t *mirow = st->mtp_idx_k + (uint64_t)mpos * st->idx_row_bytes;
            if (st->kv_nvfp4) {
                float *ki_norm = xmalloc(id * sizeof(float));
                m5_layernorm(ki_norm, ki_raw,
                             m5_ref_f32(m, w->m5_mtp_idx_k_norm),
                             m5_ref_f32(m, w->m5_mtp_idx_k_norm_bias), id, 1e-6f);
                m5_ref_nvfp4_quantize_row(ki_norm, mirow, id);
                free(ki_norm);
            } else {
                m5_layernorm((float *)mirow, ki_raw,
                             m5_ref_f32(m, w->m5_mtp_idx_k_norm),
                             m5_ref_f32(m, w->m5_mtp_idx_k_norm_bias), id, 1e-6f);
            }
            free(ki_raw);
        }
        if (logits_out) {
            float *q = xmalloc(Q_DIM * sizeof(float));
            m5_ref_matvec(m, w->m5_mtp_attn_q, xn, q);
            uint32_t n_sel = seq_len;
            uint32_t *sel = xmalloc((size_t)seq_len * sizeof(uint32_t));
            if (has_mtp_dsa && seq_len > g_ds4_m5.dsa_top_k) {
                const uint32_t ih = g_ds4_m5.dsa_n_head, id = g_ds4_m5.dsa_head_dim;
                const uint32_t topk = g_ds4_m5.dsa_top_k;
                float *qin = xmalloc(E * sizeof(float));
                float *qi = xmalloc((size_t)ih * id * sizeof(float));
                float *wi = xmalloc(ih * sizeof(float));
                m5_layernorm(qin, xn, m5_ref_f32(m, w->m5_mtp_idx_q_norm),
                             m5_ref_f32(m, w->m5_mtp_idx_q_norm_bias), E, 1e-6f);
                m5_ref_matvec(m, w->m5_mtp_idx_wq_b, qin, qi);
                m5_ref_matvec(m, w->m5_mtp_idx_weights, xn, wi);
                const float w_scale = 1.0f / sqrtf((float)(id * ih));
                for (uint32_t h = 0; h < ih; h++) wi[h] *= w_scale;
                float *best_sc = xmalloc(topk * sizeof(float));
                uint32_t *best_idx = xmalloc(topk * sizeof(uint32_t));
                for (uint32_t t = 0; t < topk; t++) {
                    best_sc[t] = -FLT_MAX;
                    best_idx[t] = UINT32_MAX;
                }
                for (uint32_t j = 0; j < seq_len; j++) {
                    const uint8_t *kj = st->mtp_idx_k + (uint64_t)j * st->idx_row_bytes;
                    float sc = 0.0f;
                    for (uint32_t h = 0; h < ih; h++) {
                        const float *qih = qi + (uint64_t)h * id;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < id; d++) {
                            dot += qih[d] * m5_ref_cache_get(kj, d, st->kv_nvfp4);
                        }
                        if (dot > 0.0f) sc += wi[h] * dot;
                    }
                    uint32_t ins = topk;
                    while (ins > 0 && (sc > best_sc[ins - 1u] ||
                           (sc == best_sc[ins - 1u] && j < best_idx[ins - 1u]))) {
                        ins--;
                    }
                    if (ins < topk) {
                        for (uint32_t t = topk - 1u; t > ins; t--) {
                            best_sc[t] = best_sc[t - 1u];
                            best_idx[t] = best_idx[t - 1u];
                        }
                        best_sc[ins] = sc;
                        best_idx[ins] = j;
                    }
                }
                memcpy(sel, best_idx, topk * sizeof(uint32_t));
                n_sel = topk;
                free(best_idx); free(best_sc); free(wi); free(qi); free(qin);
            } else {
                for (uint32_t j = 0; j < seq_len; j++) sel[j] = j;
            }
            float *attn_o = xcalloc(Q_DIM, sizeof(float));
            float *scores = xmalloc((size_t)n_sel * sizeof(float));
            const float scale = 1.0f / sqrtf((float)HD);
            const uint32_t kv_rep = H / KV_H;
            for (uint32_t head = 0; head < H; head++) {
                const float *qh = q + (uint64_t)head * HD;
                const uint32_t kvh = head / kv_rep;
                float mx = -FLT_MAX;
                for (uint32_t s = 0; s < n_sel; s++) {
                    const uint8_t *kj = st->mtp_kv_k + (uint64_t)sel[s] * st->kv_row_bytes;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) {
                        dot += qh[d] * m5_ref_cache_get(kj, kvh * HD + d, st->kv_nvfp4);
                    }
                    scores[s] = dot * scale;
                    if (scores[s] > mx) mx = scores[s];
                }
                double denom = 0.0;
                for (uint32_t s = 0; s < n_sel; s++) {
                    scores[s] = expf(scores[s] - mx);
                    denom += (double)scores[s];
                }
                float *oh = attn_o + (uint64_t)head * HD;
                for (uint32_t s = 0; s < n_sel; s++) {
                    const float p = (float)((double)scores[s] / denom);
                    const uint8_t *vj = st->mtp_kv_v + (uint64_t)sel[s] * st->kv_row_bytes;
                    for (uint32_t d = 0; d < HD; d++) {
                        oh[d] += p * m5_ref_cache_get(vj, kvh * HD + d, st->kv_nvfp4);
                    }
                }
            }
            m5_ref_matvec(m, w->m5_mtp_attn_output, attn_o, y);
            for (uint32_t d = 0; d < E; d++) x[d] += y[d];
            free(scores); free(attn_o); free(sel); free(q);
        }
        st->mtp_pos++;
    }

    if (logits_out) {
        m5_ref_rms(xn, x, m5_ref_f32(m, w->m5_mtp_ffn_norm), E, DS4_RMS_EPS);
        if (w->m5_mtp_gate_inp) {
            /* Real MoE MTP FFN: both routed and shared experts read xn. */
            ds4_layer_weights mtp_l;
            memset(&mtp_l, 0, sizeof(mtp_l));
            mtp_l.ffn_gate_inp     = w->m5_mtp_gate_inp;
            mtp_l.ffn_exp_probs_b  = w->m5_mtp_exp_probs_b;
            mtp_l.m5_moe_down_proj = w->m5_mtp_moe_down_proj;
            mtp_l.m5_moe_up_norm   = w->m5_mtp_moe_up_norm;
            mtp_l.m5_moe_up_proj   = w->m5_mtp_moe_up_proj;
            mtp_l.ffn_up_exps      = w->m5_mtp_up_exps;
            mtp_l.ffn_down_exps    = w->m5_mtp_down_exps;
            mtp_l.ffn_up_shexp     = w->m5_mtp_up_shexp;
            mtp_l.ffn_down_shexp   = w->m5_mtp_down_shexp;
            mistral5_ref_moe(m, &mtp_l, rx ? rx : xn, xn, y);
        } else {
            float *ffh = xmalloc(FD * sizeof(float));
            m5_ref_matvec(m, w->m5_mtp_ffn_up, xn, ffh);
            m5_sqrelu_inplace(ffh, FD, g_ds4_m5.sqrelu_clamp);
            m5_ref_matvec(m, w->m5_mtp_ffn_down, ffh, y);
            free(ffh);
        }
        for (uint32_t d = 0; d < E; d++) x[d] += y[d];
        m5_ref_rms(xn, x, m5_ref_f32(m, w->m5_mtp_shared_head_norm), E, DS4_RMS_EPS);
        m5_ref_matvec(m, w->output, xn, logits_out);
    }

    free(y); free(rx); free(xn); free(x); free(cat); free(e_raw);
}

/* Public wrappers declared in ds4_mistral5.h (used by ds4.c sessions and the
 * native reference test). */
ds4_m5_ref_state *ds4_m5_ref_state_new(const void *model, const void *weights,
                                       uint32_t ctx_cap) {
    (void)model;
    (void)weights;
    ds4_m5_ref_state *st = xcalloc(1, sizeof(*st));
    mistral5_ref_state_init(st, ctx_cap);
    return st;
}

void ds4_m5_ref_state_free(ds4_m5_ref_state *st) {
    if (!st) return;
    mistral5_ref_state_free(st);
    free(st);
}

void ds4_m5_ref_state_reset(ds4_m5_ref_state *st) {
    if (!st) return;
    mistral5_ref_state_reset(st);
}

int ds4_m5_ref_forward_token(ds4_m5_ref_state *st, const void *model,
                             const void *weights, int token, uint32_t pos,
                             float *logits, uint32_t logits_cap) {
    if (!st || !model || !weights || pos >= st->cap) return 1;
    if (logits && logits_cap < DS4_N_VOCAB) return 1;
    mistral5_ref_forward_token((const ds4_model *)model,
                               (const ds4_weights *)weights, st, token, pos,
                               logits);
    return 0;
}

int ds4_m5_ref_mtp_predict(ds4_m5_ref_state *st, const void *model,
                           const void *weights, int tok, const float *h,
                           float *logits, uint32_t logits_cap) {
    if (!st || !model || !weights || !h || !logits) return 1;
    if (logits_cap < DS4_N_VOCAB || DS4_N_NEXTN_PREDICT == 0) return 1;
    mistral5_ref_mtp_predict((const ds4_model *)model,
                             (const ds4_weights *)weights, st, h, tok,
                             logits);
    return 0;
}
