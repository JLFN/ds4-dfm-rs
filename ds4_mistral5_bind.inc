/* Mistral 5 (Nano / Flash / Mini) config validation, tensor binding and
 * layout validation. Included once by ds4.c before config_validate_model
 * (tree family bind includes sit at ds4.c:10219; the validator must precede
 * config_validate_model at ds4.c:9465).
 *
 * Reference: pr-1421 (0454c459) ds4.c:1141-1194 (cfg and predicates),
 * :6182-6376 (required/layout), :7895-8011 (config validate), :8528-8576
 * (output/MTP bind), :8802-8862 (per-layer bind). Tensor names follow
 * gguf-tools/mistral5_convert.py:787-962. */

ds4_mistral5_cfg g_ds4_m5;

static bool ds4_model_is_mistral5(void) {
    return DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_MISTRAL5;
}

static bool ds4_m5_has_mixer(uint32_t il) {
    return ds4_model_is_mistral5() && il < g_ds4_m5.n_blocks &&
           g_ds4_m5.block[il].mixer != 0;
}

static bool ds4_m5_is_gdp(uint32_t il) {
    return ds4_model_is_mistral5() && il < g_ds4_m5.n_blocks &&
           g_ds4_m5.block[il].mixer == 'M';
}

static bool ds4_m5_is_attn(uint32_t il) {
    return ds4_model_is_mistral5() && il < g_ds4_m5.n_blocks &&
           g_ds4_m5.block[il].mixer == '*';
}

static bool ds4_m5_is_dense_ffn(uint32_t il) {
    return ds4_model_is_mistral5() && il < g_ds4_m5.n_blocks &&
           g_ds4_m5.block[il].ffn == '-';
}

static bool ds4_m5_is_moe(uint32_t il) {
    return ds4_model_is_mistral5() && il < g_ds4_m5.n_blocks &&
           g_ds4_m5.block[il].ffn == 'E';
}

/* Metadata contract (pr-1421 ds4.c:7895-8011). Shapes are selected by
 * embedding_length because the metadata fixes every other dimension; the
 * hybrid pattern decides per-block mixer and FFN kinds. */
static void config_validate_mistral5_model(const ds4_model *m) {
    const uint32_t n_embd = required_u32(m, "mistral5.embedding_length");
    if (n_embd == DS4_SHAPE_MISTRAL5_NANO.n_embd) {
        g_ds4_shape = DS4_SHAPE_MISTRAL5_NANO;
    } else if (n_embd == DS4_SHAPE_MISTRAL5_FLASH.n_embd) {
        g_ds4_shape = DS4_SHAPE_MISTRAL5_FLASH;
    } else if (n_embd == DS4_SHAPE_MISTRAL5_MINI.n_embd) {
        g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    } else {
        fprintf(stderr, "ds4: unsupported mistral5 embedding_length %u\n",
                n_embd);
        exit(1);
    }

    memset(&g_ds4_m5, 0, sizeof(g_ds4_m5));

    ds4_str pat = {0};
    if (!model_get_string(m, "mistral5.hybrid_layer_pattern", &pat) ||
        pat.len == 0) {
        ds4_die("mistral5.hybrid_layer_pattern is missing or empty");
    }
    uint32_t n_blocks = 0;
    for (size_t pos = 0; pos < pat.len;) {
        if (n_blocks >= DS4_M5_MAX_LAYER) {
            ds4_die("mistral5.hybrid_layer_pattern exceeds DS4_M5_MAX_LAYER");
        }
        const char ch = pat.ptr[pos];
        if (ch == 'M' || ch == '*') {
            g_ds4_m5.block[n_blocks].mixer = ch;
            if (pos + 1 < pat.len && pat.ptr[pos + 1] == 'E') {
                g_ds4_m5.block[n_blocks].ffn = 'E';
                pos += 2;
            } else {
                g_ds4_m5.block[n_blocks].ffn = 0;
                pos += 1;
            }
            n_blocks++;
        } else if (ch == '-') {
            g_ds4_m5.block[n_blocks].mixer = 0;
            g_ds4_m5.block[n_blocks].ffn = '-';
            n_blocks++;
            pos += 1;
        } else {
            fprintf(stderr, "ds4: invalid char '%c' in mistral5.hybrid_layer_pattern\n",
                    ch);
            exit(1);
        }
    }
    g_ds4_m5.n_blocks = n_blocks;

    config_expect_u32("block_count",
                      required_u32(m, "mistral5.block_count"), DS4_N_LAYER);
    if (n_blocks != DS4_N_LAYER) {
        fprintf(stderr, "ds4: mistral5 pattern produced %u blocks, expected %u\n",
                n_blocks, DS4_N_LAYER);
        exit(1);
    }
    config_expect_u32("feed_forward_length",
                      required_u32(m, "mistral5.feed_forward_length"),
                      DS4_N_FF_DENSE);
    config_expect_u32("attention.head_count",
                      required_u32(m, "mistral5.attention.head_count"),
                      DS4_N_HEAD);
    config_expect_u32("attention.head_count_kv",
                      required_u32(m, "mistral5.attention.head_count_kv"),
                      DS4_N_HEAD_KV);
    config_expect_u32("attention.key_length",
                      required_u32(m, "mistral5.attention.key_length"),
                      DS4_N_HEAD_DIM);
    config_expect_u32("attention.value_length",
                      required_u32(m, "mistral5.attention.value_length"),
                      DS4_N_VALUE_DIM);
    config_expect_f32("attention.layer_norm_rms_epsilon",
                      required_f32(m, "mistral5.attention.layer_norm_rms_epsilon"),
                      DS4_RMS_EPS);

    g_ds4_m5.wide_residual_count = required_u32(m, "mistral5.wide_residual.count");
    config_expect_u32("wide_residual.count", g_ds4_m5.wide_residual_count,
                      DS4_N_HC);
    g_ds4_m5.wide_residual_max_forget =
        required_f32(m, "mistral5.wide_residual.max_forget");

    g_ds4_m5.gdp_qk_head = required_u32(m, "mistral5.gdp.qk_head_count");
    g_ds4_m5.gdp_v_head = required_u32(m, "mistral5.gdp.v_head_count");
    g_ds4_m5.gdp_qk_head_dim = required_u32(m, "mistral5.gdp.qk_head_dim");
    g_ds4_m5.gdp_v_head_dim = required_u32(m, "mistral5.gdp.v_head_dim");
    g_ds4_m5.gdp_conv_kernel = required_u32(m, "mistral5.gdp.conv_kernel");
    g_ds4_m5.gdp_num_householder = required_u32(m, "mistral5.gdp.num_householder");
    g_ds4_m5.gdp_decay_lower_bound = required_f32(m, "mistral5.gdp.decay_lower_bound");
    if (g_ds4_m5.gdp_qk_head == 0 || g_ds4_m5.gdp_v_head == 0 ||
        (g_ds4_m5.gdp_v_head % g_ds4_m5.gdp_qk_head) != 0 ||
        g_ds4_m5.gdp_conv_kernel == 0 || g_ds4_m5.gdp_num_householder == 0) {
        ds4_die("invalid mistral5.gdp dimensions");
    }

    config_expect_u32("expert_count",
                      required_u32(m, "mistral5.expert_count"), DS4_N_EXPERT);
    config_expect_u32("expert_used_count",
                      required_u32(m, "mistral5.expert_used_count"),
                      DS4_N_EXPERT_USED);
    config_expect_u32("expert_shared_count",
                      required_u32(m, "mistral5.expert_shared_count"),
                      DS4_N_EXPERT_SHARED);
    g_ds4_m5.expert_latent_dim =
        required_u32(m, "mistral5.expert_latent_dim");
    config_expect_u32("expert_feed_forward_length",
                      required_u32(m, "mistral5.expert_feed_forward_length"),
                      DS4_N_FF_EXP);
    g_ds4_m5.routed_scale = required_f32(m, "mistral5.expert_weight_scale");
    g_ds4_m5.sqrelu_clamp =
        required_f32(m, "mistral5.squared_relu_tanh_clamp_scale");

    ds4_str bs = {0};
    if (!model_get_string(m, "mistral5.router_bias_space", &bs)) {
        ds4_die("mistral5.router_bias_space is missing");
    }
    if (ds4_streq(bs, "logit")) {
        g_ds4_m5.router_bias_logit = true;
    } else if (ds4_streq(bs, "score")) {
        g_ds4_m5.router_bias_logit = false;
    } else {
        ds4_die("mistral5.router_bias_space must be 'score' or 'logit'");
    }

    uint32_t dsa_h = 0, dsa_d = 0, dsa_k = 0;
    (void)model_get_u32(m, "mistral5.dsa.head_count", &dsa_h);
    (void)model_get_u32(m, "mistral5.dsa.head_dim", &dsa_d);
    (void)model_get_u32(m, "mistral5.dsa.top_k", &dsa_k);
    if (dsa_h > 0 && (dsa_d == 0 || dsa_k == 0)) {
        ds4_die("mistral5.dsa metadata is incomplete");
    }
    g_ds4_m5.dsa_n_head = dsa_h;
    g_ds4_m5.dsa_head_dim = dsa_d;
    g_ds4_m5.dsa_top_k = dsa_k;

    uint32_t nextn = 0;
    (void)model_get_u32(m, "mistral5.nextn_predict_layers", &nextn);
    g_ds4_shape.n_nextn_predict = nextn > 0 ? 1u : 0u;

    ds4_array_ref tokens = {0};
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) ||
        tokens.len != DS4_N_VOCAB) {
        fprintf(stderr, "ds4: mistral5 vocab size %" PRIu64 " != expected %u\n",
                tokens.len, DS4_N_VOCAB);
        exit(1);
    }
}

/* Matrix types accepted by the Mistral 5 dense/expert weights
 * (pr-1421 ds4.c:6218-6233; Q4_1 is absent from this tree's tensor enum). */
static bool tensor_type_is_m5_matrix(uint32_t type) {
    return type == DS4_TENSOR_F32 || type == DS4_TENSOR_F16 ||
           type == DS4_TENSOR_BF16 || type == DS4_TENSOR_Q8_0 ||
           type == DS4_TENSOR_Q4_0 || type == DS4_TENSOR_Q4_K ||
           type == DS4_TENSOR_MXFP4 || type == DS4_TENSOR_Q2_K ||
           type == DS4_TENSOR_IQ2_XXS;
}

static void tensor_expect_m5_matrix(const ds4_tensor *t, uint32_t ndim,
                                    uint64_t d0, uint64_t d1, uint64_t d2) {
    if (!t || !tensor_type_is_m5_matrix(t->type)) {
        fprintf(stderr, "ds4: Mistral 5 tensor %.*s has unsupported type %s\n",
                t ? (int)t->name.len : 6, t ? t->name.ptr : "(null)",
                t ? tensor_type_name(t->type) : "none");
        exit(1);
    }
    tensor_expect_layout(t, t->type, ndim, d0, d1, d2);
}

static bool weights_mistral5_layer_has_required(
        const ds4_layer_weights *l, uint32_t il) {
    if (!l) return false;
    if (ds4_m5_has_mixer(il)) {
        if (!l->m5_attn_read || !l->m5_attn_write || !l->m5_attn_retain ||
            !l->attn_norm) {
            return false;
        }
        if (ds4_m5_is_attn(il)) {
            if (!l->attn_q || !l->attn_k || !l->attn_v || !l->attn_output) {
                return false;
            }
            if (g_ds4_m5.dsa_n_head > 0 &&
                (!l->m5_idx_q_norm || !l->m5_idx_q_norm_bias ||
                 !l->m5_idx_wq_b || !l->m5_idx_wk || !l->m5_idx_k_norm ||
                 !l->m5_idx_k_norm_bias || !l->m5_idx_weights)) {
                return false;
            }
        } else if (ds4_m5_is_gdp(il)) {
            if (!l->m5_gdp_q || !l->m5_gdp_k || !l->m5_gdp_v ||
                !l->m5_gdp_decay || !l->m5_gdp_beta || !l->m5_gdp_gate ||
                !l->m5_gdp_out || !l->m5_gdp_q_conv || !l->m5_gdp_k_conv ||
                !l->m5_gdp_v_conv || !l->m5_gdp_a_log ||
                !l->m5_gdp_dt_bias || !l->m5_gdp_o_norm) {
                return false;
            }
        }
    }
    if (ds4_m5_is_dense_ffn(il)) {
        if (!l->m5_ffn_read || !l->m5_ffn_write || !l->m5_ffn_retain ||
            !l->ffn_norm || !l->ffn_up || !l->ffn_down) {
            return false;
        }
    } else if (ds4_m5_is_moe(il)) {
        if (!l->m5_ffn_read || !l->m5_ffn_write || !l->m5_ffn_retain ||
            !l->ffn_norm || !l->m5_moe_sc_read || !l->m5_moe_sc_norm ||
            !l->ffn_gate_inp || !l->ffn_exp_probs_b ||
            !l->m5_moe_down_proj || !l->m5_moe_up_norm ||
            !l->m5_moe_up_proj || !l->ffn_up_exps || !l->ffn_down_exps ||
            !l->ffn_up_shexp || !l->ffn_down_shexp) {
            return false;
        }
    }
    return true;
}

/* Full shape/type check (pr-1421 ds4.c:6235-6370). */
static void weights_validate_mistral5_layout(
        const ds4_weights *w,
        uint32_t           layer_start,
        uint32_t           layer_end,
        bool               require_token_embd,
        bool               require_output) {
    const uint64_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    const uint64_t WR = g_ds4_m5.wide_residual_count;
    const uint64_t Q_DIM = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t KV_DIM = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t QK_DIM = (uint64_t)g_ds4_m5.gdp_qk_head * g_ds4_m5.gdp_qk_head_dim;
    const uint64_t V_DIM = (uint64_t)g_ds4_m5.gdp_v_head * g_ds4_m5.gdp_v_head_dim;
    const uint64_t NH = g_ds4_m5.gdp_num_householder;
    const uint64_t CK = g_ds4_m5.gdp_conv_kernel;
    const uint64_t LD = g_ds4_m5.expert_latent_dim;
    const uint64_t FE = DS4_N_FF_EXP;
    const uint64_t NE = DS4_N_EXPERT;
    const uint64_t FD = DS4_N_FF_DENSE;

    if (require_token_embd || w->token_embd) {
        tensor_expect_m5_matrix(w->token_embd, 2, E, V, 0);
    }
    if (require_output || weights_have_output_head(w)) {
        tensor_expect_layout(w->output_wide_read, DS4_TENSOR_F32, 1, WR, 0, 0);
        tensor_expect_layout(w->output_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_m5_matrix(w->output, 2, E, V, 0);
        if (DS4_N_NEXTN_PREDICT > 0) {
            tensor_expect_layout(w->m5_mtp_enorm, DS4_TENSOR_F32, 1, E, 0, 0);
            tensor_expect_layout(w->m5_mtp_hnorm, DS4_TENSOR_F32, 1, E, 0, 0);
            tensor_expect_m5_matrix(w->m5_mtp_eh_proj, 2, 2u * E, E, 0);
            if (w->m5_mtp_attn_q) {
                tensor_expect_layout(w->m5_mtp_attn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
                tensor_expect_m5_matrix(w->m5_mtp_attn_q, 2, E, Q_DIM, 0);
                tensor_expect_m5_matrix(w->m5_mtp_attn_k, 2, E, KV_DIM, 0);
                tensor_expect_m5_matrix(w->m5_mtp_attn_v, 2, E, KV_DIM, 0);
                tensor_expect_m5_matrix(w->m5_mtp_attn_output, 2, Q_DIM, E, 0);
                if (w->m5_mtp_idx_wq_b && g_ds4_m5.dsa_n_head > 0) {
                    const uint64_t IH = g_ds4_m5.dsa_n_head;
                    const uint64_t ID = g_ds4_m5.dsa_head_dim;
                    tensor_expect_layout(w->m5_mtp_idx_q_norm, DS4_TENSOR_F32, 1, E, 0, 0);
                    tensor_expect_layout(w->m5_mtp_idx_q_norm_bias, DS4_TENSOR_F32, 1, E, 0, 0);
                    tensor_expect_m5_matrix(w->m5_mtp_idx_wq_b, 2, E, IH * ID, 0);
                    tensor_expect_m5_matrix(w->m5_mtp_idx_wk, 2, E, ID, 0);
                    tensor_expect_layout(w->m5_mtp_idx_k_norm, DS4_TENSOR_F32, 1, ID, 0, 0);
                    tensor_expect_layout(w->m5_mtp_idx_k_norm_bias, DS4_TENSOR_F32, 1, ID, 0, 0);
                    tensor_expect_m5_matrix(w->m5_mtp_idx_weights, 2, E, IH, 0);
                }
            }
            tensor_expect_layout(w->m5_mtp_ffn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            if (w->m5_mtp_moe_sc_norm) {
                tensor_expect_layout(w->m5_mtp_moe_sc_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            }
            if (w->m5_mtp_gate_inp) {
                tensor_expect_m5_matrix(w->m5_mtp_gate_inp, 2, E, NE, 0);
                tensor_expect_layout(w->m5_mtp_exp_probs_b, DS4_TENSOR_F32, 1, NE, 0, 0);
                tensor_expect_m5_matrix(w->m5_mtp_moe_down_proj, 2, E, LD, 0);
                tensor_expect_layout(w->m5_mtp_moe_up_norm, DS4_TENSOR_F32, 1, LD, 0, 0);
                tensor_expect_m5_matrix(w->m5_mtp_moe_up_proj, 2, LD, E, 0);
                tensor_expect_m5_matrix(w->m5_mtp_up_exps, 3, LD, FE, NE);
                tensor_expect_m5_matrix(w->m5_mtp_down_exps, 3, FE, LD, NE);
                tensor_expect_m5_matrix(w->m5_mtp_up_shexp, 2, E, FE, 0);
                tensor_expect_m5_matrix(w->m5_mtp_down_shexp, 2, FE, E, 0);
            } else {
                tensor_expect_m5_matrix(w->m5_mtp_ffn_up, 2, E, FD, 0);
                tensor_expect_m5_matrix(w->m5_mtp_ffn_down, 2, FD, E, 0);
            }
            tensor_expect_layout(w->m5_mtp_shared_head_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        }
    }

    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!weights_mistral5_layer_has_required(l, il)) {
            fprintf(stderr, "ds4: Mistral 5 block %u is missing required tensors\n", il);
            exit(1);
        }
        if (ds4_m5_has_mixer(il)) {
            tensor_expect_layout(l->m5_attn_read, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_attn_write, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_attn_retain, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->attn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            if (ds4_m5_is_attn(il)) {
                tensor_expect_m5_matrix(l->attn_q, 2, E, Q_DIM, 0);
                tensor_expect_m5_matrix(l->attn_k, 2, E, KV_DIM, 0);
                tensor_expect_m5_matrix(l->attn_v, 2, E, KV_DIM, 0);
                tensor_expect_m5_matrix(l->attn_output, 2, Q_DIM, E, 0);
                if (g_ds4_m5.dsa_n_head > 0) {
                    const uint64_t IH = g_ds4_m5.dsa_n_head;
                    const uint64_t ID = g_ds4_m5.dsa_head_dim;
                    tensor_expect_layout(l->m5_idx_q_norm, DS4_TENSOR_F32, 1, E, 0, 0);
                    tensor_expect_layout(l->m5_idx_q_norm_bias, DS4_TENSOR_F32, 1, E, 0, 0);
                    tensor_expect_m5_matrix(l->m5_idx_wq_b, 2, E, IH * ID, 0);
                    tensor_expect_m5_matrix(l->m5_idx_wk, 2, E, ID, 0);
                    tensor_expect_layout(l->m5_idx_k_norm, DS4_TENSOR_F32, 1, ID, 0, 0);
                    tensor_expect_layout(l->m5_idx_k_norm_bias, DS4_TENSOR_F32, 1, ID, 0, 0);
                    tensor_expect_m5_matrix(l->m5_idx_weights, 2, E, IH, 0);
                }
            } else if (ds4_m5_is_gdp(il)) {
                tensor_expect_m5_matrix(l->m5_gdp_q, 2, E, QK_DIM, 0);
                tensor_expect_m5_matrix(l->m5_gdp_k, 2, E, NH * QK_DIM, 0);
                tensor_expect_m5_matrix(l->m5_gdp_v, 2, E, NH * V_DIM, 0);
                tensor_expect_m5_matrix(l->m5_gdp_decay, 2, E, g_ds4_m5.gdp_v_head, 0);
                tensor_expect_m5_matrix(l->m5_gdp_beta, 2, E, NH * g_ds4_m5.gdp_v_head, 0);
                tensor_expect_m5_matrix(l->m5_gdp_gate, 2, E, V_DIM, 0);
                tensor_expect_m5_matrix(l->m5_gdp_out, 2, V_DIM, E, 0);
                tensor_expect_layout(l->m5_gdp_q_conv, DS4_TENSOR_F32, 2, CK, QK_DIM, 0);
                tensor_expect_layout(l->m5_gdp_k_conv, DS4_TENSOR_F32, 2, CK, NH * QK_DIM, 0);
                tensor_expect_layout(l->m5_gdp_v_conv, DS4_TENSOR_F32, 2, CK, NH * V_DIM, 0);
                tensor_expect_layout(l->m5_gdp_a_log, DS4_TENSOR_F32, 1, g_ds4_m5.gdp_v_head, 0, 0);
                tensor_expect_layout(l->m5_gdp_dt_bias, DS4_TENSOR_F32, 1, g_ds4_m5.gdp_v_head, 0, 0);
                tensor_expect_layout(l->m5_gdp_o_norm, DS4_TENSOR_F32, 1, V_DIM, 0, 0);
            }
        }
        if (ds4_m5_is_dense_ffn(il)) {
            tensor_expect_layout(l->m5_ffn_read, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_ffn_write, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_ffn_retain, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->ffn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            tensor_expect_m5_matrix(l->ffn_up, 2, E, FD, 0);
            tensor_expect_m5_matrix(l->ffn_down, 2, FD, E, 0);
        } else if (ds4_m5_is_moe(il)) {
            tensor_expect_layout(l->m5_ffn_read, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_ffn_write, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_ffn_retain, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->ffn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            tensor_expect_layout(l->m5_moe_sc_read, DS4_TENSOR_F32, 1, WR, 0, 0);
            tensor_expect_layout(l->m5_moe_sc_norm, DS4_TENSOR_F32, 1, E, 0, 0);
            tensor_expect_m5_matrix(l->ffn_gate_inp, 2, E, NE, 0);
            tensor_expect_layout(l->ffn_exp_probs_b, DS4_TENSOR_F32, 1, NE, 0, 0);
            tensor_expect_m5_matrix(l->m5_moe_down_proj, 2, E, LD, 0);
            tensor_expect_layout(l->m5_moe_up_norm, DS4_TENSOR_F32, 1, LD, 0, 0);
            tensor_expect_m5_matrix(l->m5_moe_up_proj, 2, LD, E, 0);
            tensor_expect_m5_matrix(l->ffn_up_exps, 3, LD, FE, NE);
            tensor_expect_m5_matrix(l->ffn_down_exps, 3, FE, LD, NE);
            tensor_expect_m5_matrix(l->ffn_up_shexp, 2, E, FE, 0);
            tensor_expect_m5_matrix(l->ffn_down_shexp, 2, FE, E, 0);
        }
    }
}

/* Per-block binder (pr-1421 ds4.c:8802-8862). */
static void weights_bind_mistral5_layer(ds4_layer_weights *l,
                                        const ds4_model *m, uint32_t il) {
    if (ds4_m5_has_mixer(il)) {
        l->m5_attn_read   = required_tensorf(m, "blk.%u.attn_read.weight", il);
        l->m5_attn_write  = required_tensorf(m, "blk.%u.attn_write.weight", il);
        l->m5_attn_retain = required_tensorf(m, "blk.%u.attn_retain.weight", il);
        l->attn_norm      = required_tensorf(m, "blk.%u.attn_norm.weight", il);
        if (ds4_m5_is_attn(il)) {
            l->attn_q      = required_tensorf(m, "blk.%u.attn_q.weight", il);
            l->attn_k      = required_tensorf(m, "blk.%u.attn_k.weight", il);
            l->attn_v      = required_tensorf(m, "blk.%u.attn_v.weight", il);
            l->attn_output = required_tensorf(m, "blk.%u.attn_output.weight", il);
            if (g_ds4_m5.dsa_n_head > 0) {
                l->m5_idx_q_norm      = required_tensorf(m, "blk.%u.idx_q_norm.weight", il);
                l->m5_idx_q_norm_bias = required_tensorf(m, "blk.%u.idx_q_norm.bias", il);
                l->m5_idx_wq_b        = required_tensorf(m, "blk.%u.idx_wq_b.weight", il);
                l->m5_idx_wk          = required_tensorf(m, "blk.%u.idx_wk.weight", il);
                l->m5_idx_k_norm      = required_tensorf(m, "blk.%u.idx_k_norm.weight", il);
                l->m5_idx_k_norm_bias = required_tensorf(m, "blk.%u.idx_k_norm.bias", il);
                l->m5_idx_weights     = required_tensorf(m, "blk.%u.idx_weights.weight", il);
            }
        } else if (ds4_m5_is_gdp(il)) {
            l->m5_gdp_q       = required_tensorf(m, "blk.%u.gdp_q.weight", il);
            l->m5_gdp_k       = required_tensorf(m, "blk.%u.gdp_k.weight", il);
            l->m5_gdp_v       = required_tensorf(m, "blk.%u.gdp_v.weight", il);
            l->m5_gdp_decay   = required_tensorf(m, "blk.%u.gdp_decay.weight", il);
            l->m5_gdp_beta    = required_tensorf(m, "blk.%u.gdp_beta.weight", il);
            l->m5_gdp_gate    = required_tensorf(m, "blk.%u.gdp_gate.weight", il);
            l->m5_gdp_out     = required_tensorf(m, "blk.%u.gdp_out.weight", il);
            l->m5_gdp_q_conv  = required_tensorf(m, "blk.%u.gdp_q_conv.weight", il);
            l->m5_gdp_k_conv  = required_tensorf(m, "blk.%u.gdp_k_conv.weight", il);
            l->m5_gdp_v_conv  = required_tensorf(m, "blk.%u.gdp_v_conv.weight", il);
            l->m5_gdp_a_log   = required_tensorf(m, "blk.%u.gdp_a_log.weight", il);
            l->m5_gdp_dt_bias = required_tensorf(m, "blk.%u.gdp_dt_bias.weight", il);
            l->m5_gdp_o_norm  = required_tensorf(m, "blk.%u.gdp_o_norm.weight", il);
        }
    }
    if (ds4_m5_is_dense_ffn(il)) {
        l->m5_ffn_read   = required_tensorf(m, "blk.%u.ffn_read.weight", il);
        l->m5_ffn_write  = required_tensorf(m, "blk.%u.ffn_write.weight", il);
        l->m5_ffn_retain = required_tensorf(m, "blk.%u.ffn_retain.weight", il);
        l->ffn_norm      = required_tensorf(m, "blk.%u.ffn_norm.weight", il);
        l->ffn_up        = required_tensorf(m, "blk.%u.ffn_up.weight", il);
        l->ffn_down      = required_tensorf(m, "blk.%u.ffn_down.weight", il);
    } else if (ds4_m5_is_moe(il)) {
        l->m5_ffn_read      = required_tensorf(m, "blk.%u.ffn_read.weight", il);
        l->m5_ffn_write     = required_tensorf(m, "blk.%u.ffn_write.weight", il);
        l->m5_ffn_retain    = required_tensorf(m, "blk.%u.ffn_retain.weight", il);
        l->ffn_norm         = required_tensorf(m, "blk.%u.ffn_norm.weight", il);
        l->m5_moe_sc_read   = required_tensorf(m, "blk.%u.moe_sc_read.weight", il);
        l->m5_moe_sc_norm   = required_tensorf(m, "blk.%u.moe_sc_norm.weight", il);
        l->ffn_gate_inp     = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
        l->ffn_exp_probs_b  = required_tensorf(m, "blk.%u.ffn_exp_probs_b", il);
        l->m5_moe_down_proj = required_tensorf(m, "blk.%u.moe_down_proj.weight", il);
        l->m5_moe_up_norm   = required_tensorf(m, "blk.%u.moe_up_norm.weight", il);
        l->m5_moe_up_proj   = required_tensorf(m, "blk.%u.moe_up_proj.weight", il);
        l->ffn_up_exps      = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
        l->ffn_down_exps    = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
        l->ffn_up_shexp     = required_tensorf(m, "blk.%u.ffn_up_shexp.weight", il);
        l->ffn_down_shexp   = required_tensorf(m, "blk.%u.ffn_down_shexp.weight", il);
    }
}

/* Top-level binder: output head and the embedded MTP predictor when the
 * metadata sets nextn_predict_layers (pr-1421 ds4.c:8528-8576). */
static void weights_bind_mistral5(ds4_weights *w, const ds4_model *m) {
    w->token_embd       = required_tensor(m, "token_embd.weight");
    w->output_wide_read = required_tensor(m, "output_wide_read.weight");
    w->output_norm      = required_tensor(m, "output_norm.weight");
    w->output           = required_tensor(m, "output.weight");
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        weights_bind_mistral5_layer(&w->layer[il], m, il);
    }
    if (DS4_N_NEXTN_PREDICT > 0) {
        w->m5_mtp_enorm            = required_tensor(m, "mtp.enorm.weight");
        w->m5_mtp_hnorm            = required_tensor(m, "mtp.hnorm.weight");
        w->m5_mtp_eh_proj          = required_tensor(m, "mtp.eh_proj.weight");
        w->m5_mtp_ffn_norm         = required_tensor(m, "mtp.ffn_norm.weight");
        w->m5_mtp_moe_sc_norm      = model_find_tensor(m, "mtp.moe_sc_norm.weight");
        w->m5_mtp_shared_head_norm = required_tensor(m, "mtp.shared_head_norm.weight");
        if (model_find_tensor(m, "mtp.attn_q.weight")) {
            w->m5_mtp_attn_norm   = required_tensor(m, "mtp.attn_norm.weight");
            w->m5_mtp_attn_q      = required_tensor(m, "mtp.attn_q.weight");
            w->m5_mtp_attn_k      = required_tensor(m, "mtp.attn_k.weight");
            w->m5_mtp_attn_v      = required_tensor(m, "mtp.attn_v.weight");
            w->m5_mtp_attn_output = required_tensor(m, "mtp.attn_output.weight");
            if (g_ds4_m5.dsa_n_head > 0 &&
                model_find_tensor(m, "mtp.idx_wq_b.weight")) {
                w->m5_mtp_idx_q_norm      = required_tensor(m, "mtp.idx_q_norm.weight");
                w->m5_mtp_idx_q_norm_bias = required_tensor(m, "mtp.idx_q_norm.bias");
                w->m5_mtp_idx_wq_b        = required_tensor(m, "mtp.idx_wq_b.weight");
                w->m5_mtp_idx_wk          = required_tensor(m, "mtp.idx_wk.weight");
                w->m5_mtp_idx_k_norm      = required_tensor(m, "mtp.idx_k_norm.weight");
                w->m5_mtp_idx_k_norm_bias = required_tensor(m, "mtp.idx_k_norm.bias");
                w->m5_mtp_idx_weights     = required_tensor(m, "mtp.idx_weights.weight");
            }
        }
        if (model_find_tensor(m, "mtp.ffn_gate_inp.weight")) {
            w->m5_mtp_gate_inp      = required_tensor(m, "mtp.ffn_gate_inp.weight");
            w->m5_mtp_exp_probs_b   = required_tensor(m, "mtp.ffn_exp_probs_b");
            w->m5_mtp_moe_down_proj = required_tensor(m, "mtp.moe_down_proj.weight");
            w->m5_mtp_moe_up_norm   = required_tensor(m, "mtp.moe_up_norm.weight");
            w->m5_mtp_moe_up_proj   = required_tensor(m, "mtp.moe_up_proj.weight");
            w->m5_mtp_up_exps       = required_tensor(m, "mtp.ffn_up_exps.weight");
            w->m5_mtp_down_exps     = required_tensor(m, "mtp.ffn_down_exps.weight");
            w->m5_mtp_up_shexp      = required_tensor(m, "mtp.ffn_up_shexp.weight");
            w->m5_mtp_down_shexp    = required_tensor(m, "mtp.ffn_down_shexp.weight");
        } else {
            w->m5_mtp_ffn_up   = required_tensor(m, "mtp.ffn_up.weight");
            w->m5_mtp_ffn_down = required_tensor(m, "mtp.ffn_down.weight");
        }
    }
    if (!g_host_bind_map) {
        weights_validate_mistral5_layout(w, 0, DS4_N_LAYER - 1u, true, true);
    }
}
