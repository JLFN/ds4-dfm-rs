//! Mistral 5 (NemoChonk) GGUF contract.
//!
//! Mirrors `config_validate_mistral5_model` and
//! `weights_validate_mistral5_layout` from antirez/ds4#1421 (`0454c459`).
//! The converter `gguf-tools/mistral5_convert.py` writes the metadata keys,
//! hybrid block pattern and tensor names validated here.

use std::collections::HashMap;

use crate::gguf::GgufFile;
use crate::layout::{LayoutSpec, TypeClass};
use crate::shape::Shape;
use crate::tensors::{parse_gfile, TensorInfo};
use crate::validate::ValidateError;
use crate::Variant;

const MAX_LAYER: usize = 79;
const F32: u32 = 0;
const F16: u32 = 1;
const Q4_0: u32 = 2;
const Q4_1: u32 = 3;
const Q8_0: u32 = 8;
const Q2_K: u32 = 10;
const Q4_K: u32 = 12;
const IQ2_XXS: u32 = 16;
const BF16: u32 = 30;
const MXFP4: u32 = 39;

pub(crate) const NANO_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
pub(crate) const FLASH_PATTERN: &str = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
pub(crate) const MINI_PATTERN: &str = "M-M*EMEM-";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mixer {
    Gdp,
    Attn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ffn {
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub mixer: Option<Mixer>,
    pub ffn: Option<Ffn>,
}

/// Parsed `mistral5.hybrid_layer_pattern`: `M` GDP, `*` NoPE MQA, a following
/// `E` fuses a Shortcut MoE FFN, `-` is a dense FFN block.
pub(crate) fn parse_hybrid_pattern(pattern: &[u8]) -> Result<Vec<Block>, ValidateError> {
    let mut blocks = Vec::new();
    let mut pos = 0;
    while pos < pattern.len() {
        if blocks.len() >= MAX_LAYER {
            return Err(ValidateError::TokenKey(
                "mistral5.hybrid_layer_pattern",
                format!("exceeds {MAX_LAYER} layers"),
            ));
        }
        let ch = pattern[pos];
        let (block, step) = match ch {
            b'M' | b'*' => {
                let mixer = if ch == b'M' { Mixer::Gdp } else { Mixer::Attn };
                if pattern.get(pos + 1) == Some(&b'E') {
                    (
                        Block {
                            mixer: Some(mixer),
                            ffn: Some(Ffn::Moe),
                        },
                        2,
                    )
                } else {
                    (
                        Block {
                            mixer: Some(mixer),
                            ffn: None,
                        },
                        1,
                    )
                }
            }
            b'-' => (
                Block {
                    mixer: None,
                    ffn: Some(Ffn::Dense),
                },
                1,
            ),
            other => {
                return Err(ValidateError::TokenKey(
                    "mistral5.hybrid_layer_pattern",
                    format!("invalid char '{}' at {pos}", other as char),
                ));
            }
        };
        blocks.push(block);
        pos += step;
    }
    if blocks.is_empty() {
        return Err(ValidateError::TokenKey(
            "mistral5.hybrid_layer_pattern",
            "empty pattern".into(),
        ));
    }
    Ok(blocks)
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Config {
    pub blocks: Vec<Block>,
    pub wide_residual_max_forget: f32,
    pub gdp_qk_head: u32,
    pub gdp_v_head: u32,
    pub gdp_qk_head_dim: u32,
    pub gdp_v_head_dim: u32,
    pub gdp_conv_kernel: u32,
    pub gdp_num_householder: u32,
    pub gdp_decay_lower_bound: f32,
    pub expert_latent_dim: u32,
    pub routed_scale: f32,
    pub router_bias_logit: bool,
    pub sqrelu_clamp: f32,
    pub dsa_n_head: u32,
    pub dsa_head_dim: u32,
    pub dsa_top_k: u32,
    pub nextn_predict: u32,
}

impl Config {
    /// Converter defaults (`mistral5_convert.py:645-690`) for the tensors
    /// whose geometry is not carried by `Shape`.
    pub(crate) fn defaults_for(shape: Shape) -> Self {
        let (pattern, latent, gdp_head, qk_dim, v_dim) = match shape.variant {
            Variant::Mistral5Mini => (MINI_PATTERN, 64, 4, 32, 32),
            Variant::Mistral5Flash => (FLASH_PATTERN, 1536, 40, 128, 64),
            _ => (NANO_PATTERN, 768, 24, 128, 64),
        };
        Self {
            blocks: parse_hybrid_pattern(pattern.as_bytes()).expect("pinned pattern"),
            wide_residual_max_forget: 0.1,
            gdp_qk_head: gdp_head,
            gdp_v_head: gdp_head,
            gdp_qk_head_dim: qk_dim,
            gdp_v_head_dim: v_dim,
            gdp_conv_kernel: 4,
            gdp_num_householder: 3,
            gdp_decay_lower_bound: -20.0,
            expert_latent_dim: latent,
            routed_scale: shape.expert_weight_scale,
            router_bias_logit: shape.variant == Variant::Mistral5Flash,
            sqrelu_clamp: 16.0,
            dsa_n_head: shape.n_indexer_head,
            dsa_head_dim: shape.n_indexer_head_dim,
            dsa_top_k: shape.n_indexer_top_k,
            nextn_predict: shape.n_nextn_predict,
        }
    }
}

fn missing(key: &str) -> ValidateError {
    ValidateError::TokenKey("missing-key", key.into())
}

fn mismatch(key: &str) -> ValidateError {
    ValidateError::TokenKey("mistral5", key.into())
}

fn req_u32(g: &GgufFile, key: &str) -> Result<u32, ValidateError> {
    g.get_u32(key).ok_or_else(|| missing(key))
}

fn req_f32(g: &GgufFile, key: &str) -> Result<f32, ValidateError> {
    g.get_f32_compat(key).ok_or_else(|| missing(key))
}

fn expect_u32(g: &GgufFile, key: &str, want: u32) -> Result<u32, ValidateError> {
    let got = req_u32(g, key)?;
    if got != want {
        return Err(mismatch(key));
    }
    Ok(got)
}

fn f32_matches(got: f32, want: f32) -> bool {
    let scale = if want.abs() > 1.0 { want.abs() } else { 1.0 };
    (got - want).abs() <= scale * 1.0e-6
}

/// Metadata half of `config_validate_mistral5_model`.
pub(crate) fn validate_metadata(g: &GgufFile, shape: &Shape) -> Result<Config, ValidateError> {
    expect_u32(g, "mistral5.embedding_length", shape.n_embd)?;

    let pattern = g
        .get_string("mistral5.hybrid_layer_pattern")
        .filter(|p| !p.is_empty())
        .ok_or_else(|| missing("mistral5.hybrid_layer_pattern"))?;
    let blocks = parse_hybrid_pattern(pattern)?;
    if blocks.len() as u32 != shape.n_layer {
        return Err(ValidateError::TokenKey(
            "mistral5.hybrid_layer_pattern",
            format!("produced {} blocks, expected {}", blocks.len(), shape.n_layer),
        ));
    }
    expect_u32(g, "mistral5.block_count", shape.n_layer)?;
    expect_u32(g, "mistral5.feed_forward_length", shape.n_ff_dense)?;
    expect_u32(g, "mistral5.attention.head_count", shape.n_head)?;
    expect_u32(g, "mistral5.attention.head_count_kv", shape.n_head_kv)?;
    expect_u32(g, "mistral5.attention.key_length", shape.n_head_dim)?;
    expect_u32(g, "mistral5.attention.value_length", shape.n_value_dim)?;
    let rms = req_f32(g, "mistral5.attention.layer_norm_rms_epsilon")?;
    if !f32_matches(rms, shape.rms_eps) {
        return Err(mismatch("mistral5.attention.layer_norm_rms_epsilon"));
    }

    expect_u32(g, "mistral5.wide_residual.count", shape.n_hc)?;
    let wide_residual_max_forget = req_f32(g, "mistral5.wide_residual.max_forget")?;

    let gdp_qk_head = req_u32(g, "mistral5.gdp.qk_head_count")?;
    let gdp_v_head = req_u32(g, "mistral5.gdp.v_head_count")?;
    let gdp_qk_head_dim = req_u32(g, "mistral5.gdp.qk_head_dim")?;
    let gdp_v_head_dim = req_u32(g, "mistral5.gdp.v_head_dim")?;
    let gdp_conv_kernel = req_u32(g, "mistral5.gdp.conv_kernel")?;
    let gdp_num_householder = req_u32(g, "mistral5.gdp.num_householder")?;
    let gdp_decay_lower_bound = req_f32(g, "mistral5.gdp.decay_lower_bound")?;
    if gdp_qk_head == 0
        || gdp_v_head == 0
        || gdp_v_head % gdp_qk_head != 0
        || gdp_conv_kernel == 0
        || gdp_num_householder == 0
    {
        return Err(mismatch("mistral5.gdp dimensions"));
    }

    expect_u32(g, "mistral5.expert_count", shape.n_expert)?;
    expect_u32(g, "mistral5.expert_used_count", shape.n_expert_used)?;
    expect_u32(g, "mistral5.expert_shared_count", shape.n_expert_shared)?;
    let expert_latent_dim = req_u32(g, "mistral5.expert_latent_dim")?;
    expect_u32(g, "mistral5.expert_feed_forward_length", shape.n_ff_exp)?;
    let routed_scale = req_f32(g, "mistral5.expert_weight_scale")?;
    if !f32_matches(routed_scale, shape.expert_weight_scale) {
        return Err(mismatch("mistral5.expert_weight_scale"));
    }
    let sqrelu_clamp = req_f32(g, "mistral5.squared_relu_tanh_clamp_scale")?;

    let router_bias_logit = match g.get_string("mistral5.router_bias_space") {
        Some(b"logit") => true,
        Some(b"score") => false,
        Some(_) => return Err(mismatch("mistral5.router_bias_space")),
        None => return Err(missing("mistral5.router_bias_space")),
    };

    let dsa_n_head = g.get_u32("mistral5.dsa.head_count").unwrap_or(0);
    let dsa_head_dim = g.get_u32("mistral5.dsa.head_dim").unwrap_or(0);
    let dsa_top_k = g.get_u32("mistral5.dsa.top_k").unwrap_or(0);
    if dsa_n_head > 0 && (dsa_head_dim == 0 || dsa_top_k == 0) {
        return Err(mismatch("mistral5.dsa metadata"));
    }
    let nextn_predict = g.get_u32("mistral5.nextn_predict_layers").unwrap_or(0);

    let tokens = g
        .get_array("tokenizer.ggml.tokens")
        .ok_or_else(|| missing("tokenizer.ggml.tokens"))?;
    if tokens.len != u64::from(shape.n_vocab) {
        return Err(mismatch("tokenizer.ggml.tokens"));
    }

    Ok(Config {
        blocks,
        wide_residual_max_forget,
        gdp_qk_head,
        gdp_v_head,
        gdp_qk_head_dim,
        gdp_v_head_dim,
        gdp_conv_kernel,
        gdp_num_householder,
        gdp_decay_lower_bound,
        expert_latent_dim,
        routed_scale,
        router_bias_logit,
        sqrelu_clamp,
        dsa_n_head,
        dsa_head_dim,
        dsa_top_k,
        nextn_predict,
    })
}

/// Mirror C's dynamic shape updates: `n_nextn_predict` becomes 1 when the
/// artifact carries an MTP layer, and DSA geometry rides the indexer fields.
pub(crate) fn apply_shape(shape: &mut Shape, cfg: &Config) {
    shape.n_nextn_predict = u32::from(cfg.nextn_predict > 0);
    shape.n_indexer_head = cfg.dsa_n_head;
    shape.n_indexer_head_dim = cfg.dsa_head_dim;
    shape.n_indexer_top_k = cfg.dsa_top_k;
}

/// Validate an artifact's tensor directory against the metadata config,
/// mirroring `weights_validate_mistral5_layout`.
pub(crate) fn validate_tensors(g: &GgufFile, shape: Shape) -> Result<(), ValidateError> {
    let cfg = validate_metadata(g, &shape)?;
    let tensors =
        parse_gfile(g).map_err(|e| ValidateError::TokenKey("mistral5 tensor directory", e.token()))?;
    validate_tensor_list(&tensors, shape, &cfg)
}

enum TensorKind {
    F32,
    Matrix,
}

fn is_matrix_type(typ: u32) -> bool {
    matches!(
        typ,
        F32 | F16 | BF16 | Q8_0 | Q4_0 | Q4_1 | Q4_K | MXFP4 | Q2_K | IQ2_XXS
    )
}

fn expect_tensor(
    by_name: &HashMap<&str, &TensorInfo>,
    name: &str,
    kind: TensorKind,
    dims: &[u64],
) -> Result<(), ValidateError> {
    let Some(t) = by_name.get(name).copied() else {
        return Err(mismatch(&format!("missing tensor {name}")));
    };
    let typ_ok = match kind {
        TensorKind::F32 => t.typ == F32,
        TensorKind::Matrix => is_matrix_type(t.typ),
    };
    if !typ_ok {
        return Err(mismatch(&format!("tensor type {name}")));
    }
    if t.ndim as usize != dims.len() || t.dim[..dims.len()] != dims[..] {
        return Err(mismatch(&format!("tensor shape {name}")));
    }
    Ok(())
}

fn present(by_name: &HashMap<&str, &TensorInfo>, name: &str) -> bool {
    by_name.contains_key(name)
}

pub(crate) fn validate_tensor_list(
    tensors: &[TensorInfo],
    shape: Shape,
    cfg: &Config,
) -> Result<(), ValidateError> {
    let by_name: HashMap<&str, &TensorInfo> =
        tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let e = u64::from(shape.n_embd);
    let v = u64::from(shape.n_vocab);
    let wr = u64::from(shape.n_hc);
    let hd = u64::from(shape.n_head_dim);
    let q_dim = u64::from(shape.n_head) * hd;
    let kv_dim = u64::from(shape.n_head_kv) * hd;
    let qk_dim = u64::from(cfg.gdp_qk_head) * u64::from(cfg.gdp_qk_head_dim);
    let v_dim = u64::from(cfg.gdp_v_head) * u64::from(cfg.gdp_v_head_dim);
    let nh = u64::from(cfg.gdp_num_householder);
    let ck = u64::from(cfg.gdp_conv_kernel);
    let ld = u64::from(cfg.expert_latent_dim);
    let fe = u64::from(shape.n_ff_exp);
    let ne = u64::from(shape.n_expert);
    let fd = u64::from(shape.n_ff_dense);
    let ih = u64::from(cfg.dsa_n_head);
    let id = u64::from(cfg.dsa_head_dim);

    for (name, kind, dims) in [
        ("token_embd.weight", TensorKind::Matrix, vec![e, v]),
        ("output_wide_read.weight", TensorKind::F32, vec![wr]),
        ("output_norm.weight", TensorKind::F32, vec![e]),
        ("output.weight", TensorKind::Matrix, vec![e, v]),
    ] {
        expect_tensor(&by_name, name, kind, &dims)?;
    }

    for (il, block) in cfg.blocks.iter().enumerate() {
        let p = format!("blk.{il}");
        if let Some(mixer) = block.mixer {
            expect_tensor(
                &by_name,
                &format!("{p}.attn_read.weight"),
                TensorKind::F32,
                &[wr],
            )?;
            expect_tensor(
                &by_name,
                &format!("{p}.attn_write.weight"),
                TensorKind::F32,
                &[wr],
            )?;
            expect_tensor(
                &by_name,
                &format!("{p}.attn_retain.weight"),
                TensorKind::F32,
                &[wr],
            )?;
            expect_tensor(
                &by_name,
                &format!("{p}.attn_norm.weight"),
                TensorKind::F32,
                &[e],
            )?;
            match mixer {
                Mixer::Attn => {
                    for (suffix, dims) in [
                        ("attn_q.weight", vec![e, q_dim]),
                        ("attn_k.weight", vec![e, kv_dim]),
                        ("attn_v.weight", vec![e, kv_dim]),
                        ("attn_output.weight", vec![q_dim, e]),
                    ] {
                        expect_tensor(
                            &by_name,
                            &format!("{p}.{suffix}"),
                            TensorKind::Matrix,
                            &dims,
                        )?;
                    }
                    if cfg.dsa_n_head > 0 {
                        for (suffix, kind, dims) in [
                            ("idx_q_norm.weight", TensorKind::F32, vec![e]),
                            ("idx_q_norm.bias", TensorKind::F32, vec![e]),
                            ("idx_wq_b.weight", TensorKind::Matrix, vec![e, ih * id]),
                            ("idx_wk.weight", TensorKind::Matrix, vec![e, id]),
                            ("idx_k_norm.weight", TensorKind::F32, vec![id]),
                            ("idx_k_norm.bias", TensorKind::F32, vec![id]),
                            ("idx_weights.weight", TensorKind::Matrix, vec![e, ih]),
                        ] {
                            expect_tensor(
                                &by_name,
                                &format!("{p}.{suffix}"),
                                kind,
                                &dims,
                            )?;
                        }
                    }
                }
                Mixer::Gdp => {
                    let vh = u64::from(cfg.gdp_v_head);
                    for (suffix, kind, dims) in [
                        ("gdp_q.weight", TensorKind::Matrix, vec![e, qk_dim]),
                        ("gdp_k.weight", TensorKind::Matrix, vec![e, nh * qk_dim]),
                        ("gdp_v.weight", TensorKind::Matrix, vec![e, nh * v_dim]),
                        ("gdp_beta.weight", TensorKind::Matrix, vec![e, nh * vh]),
                        ("gdp_gate.weight", TensorKind::Matrix, vec![e, v_dim]),
                        ("gdp_out.weight", TensorKind::Matrix, vec![v_dim, e]),
                        ("gdp_q_conv.weight", TensorKind::F32, vec![ck, qk_dim]),
                        ("gdp_k_conv.weight", TensorKind::F32, vec![ck, nh * qk_dim]),
                        ("gdp_v_conv.weight", TensorKind::F32, vec![ck, nh * v_dim]),
                        ("gdp_a_log.weight", TensorKind::F32, vec![vh]),
                        ("gdp_dt_bias.weight", TensorKind::F32, vec![vh]),
                        ("gdp_o_norm.weight", TensorKind::F32, vec![v_dim]),
                    ] {
                        expect_tensor(
                            &by_name,
                            &format!("{p}.{suffix}"),
                            kind,
                            &dims,
                        )?;
                    }
                    // `gdp_decay` is a matrix (E x v_heads), checked apart
                    // from the small F32 vectors above.
                    expect_tensor(
                        &by_name,
                        &format!("{p}.gdp_decay.weight"),
                        TensorKind::Matrix,
                        &[e, u64::from(cfg.gdp_v_head)],
                    )?;
                }
            }
        }
        match block.ffn {
            Some(Ffn::Dense) => {
                for suffix in ["ffn_read.weight", "ffn_write.weight", "ffn_retain.weight"] {
                    expect_tensor(&by_name, &format!("{p}.{suffix}"), TensorKind::F32, &[wr])?;
                }
                expect_tensor(
                    &by_name,
                    &format!("{p}.ffn_norm.weight"),
                    TensorKind::F32,
                    &[e],
                )?;
                expect_tensor(
                    &by_name,
                    &format!("{p}.ffn_up.weight"),
                    TensorKind::Matrix,
                    &[e, fd],
                )?;
                expect_tensor(
                    &by_name,
                    &format!("{p}.ffn_down.weight"),
                    TensorKind::Matrix,
                    &[fd, e],
                )?;
            }
            Some(Ffn::Moe) => {
                for suffix in ["ffn_read.weight", "ffn_write.weight", "ffn_retain.weight"] {
                    expect_tensor(&by_name, &format!("{p}.{suffix}"), TensorKind::F32, &[wr])?;
                }
                for (suffix, dims) in [
                    ("ffn_norm.weight", vec![e]),
                    ("moe_sc_norm.weight", vec![e]),
                    ("moe_up_norm.weight", vec![ld]),
                    ("ffn_exp_probs_b", vec![ne]),
                ] {
                    expect_tensor(
                        &by_name,
                        &format!("{p}.{suffix}"),
                        TensorKind::F32,
                        &dims,
                    )?;
                }
                expect_tensor(
                    &by_name,
                    &format!("{p}.moe_sc_read.weight"),
                    TensorKind::F32,
                    &[wr],
                )?;
                for (suffix, dims) in [
                    ("ffn_gate_inp.weight", vec![e, ne]),
                    ("moe_down_proj.weight", vec![e, ld]),
                    ("moe_up_proj.weight", vec![ld, e]),
                    ("ffn_up_exps.weight", vec![ld, fe, ne]),
                    ("ffn_down_exps.weight", vec![fe, ld, ne]),
                    ("ffn_up_shexp.weight", vec![e, fe]),
                    ("ffn_down_shexp.weight", vec![fe, e]),
                ] {
                    expect_tensor(
                        &by_name,
                        &format!("{p}.{suffix}"),
                        TensorKind::Matrix,
                        &dims,
                    )?;
                }
            }
            None => {}
        }
    }

    if cfg.nextn_predict > 0 {
        validate_mtp(&by_name, shape, cfg)?;
    }
    Ok(())
}

fn validate_mtp(
    by_name: &HashMap<&str, &TensorInfo>,
    shape: Shape,
    cfg: &Config,
) -> Result<(), ValidateError> {
    let e = u64::from(shape.n_embd);
    let hd = u64::from(shape.n_head_dim);
    let q_dim = u64::from(shape.n_head) * hd;
    let kv_dim = u64::from(shape.n_head_kv) * hd;
    let ld = u64::from(cfg.expert_latent_dim);
    let fe = u64::from(shape.n_ff_exp);
    let ne = u64::from(shape.n_expert);
    let fd = u64::from(shape.n_ff_dense);

    for (name, kind, dims) in [
        ("mtp.enorm.weight", TensorKind::F32, vec![e]),
        ("mtp.hnorm.weight", TensorKind::F32, vec![e]),
        ("mtp.eh_proj.weight", TensorKind::Matrix, vec![2 * e, e]),
        ("mtp.ffn_norm.weight", TensorKind::F32, vec![e]),
        ("mtp.shared_head_norm.weight", TensorKind::F32, vec![e]),
    ] {
        expect_tensor(by_name, name, kind, &dims)?;
    }
    if present(by_name, "mtp.moe_sc_norm.weight") {
        expect_tensor(by_name, "mtp.moe_sc_norm.weight", TensorKind::F32, &[e])?;
    }
    if present(by_name, "mtp.attn_q.weight") {
        for (name, kind, dims) in [
            ("mtp.attn_norm.weight", TensorKind::F32, vec![e]),
            ("mtp.attn_q.weight", TensorKind::Matrix, vec![e, q_dim]),
            ("mtp.attn_k.weight", TensorKind::Matrix, vec![e, kv_dim]),
            ("mtp.attn_v.weight", TensorKind::Matrix, vec![e, kv_dim]),
            ("mtp.attn_output.weight", TensorKind::Matrix, vec![q_dim, e]),
        ] {
            expect_tensor(by_name, name, kind, &dims)?;
        }
        if cfg.dsa_n_head > 0 && present(by_name, "mtp.idx_wq_b.weight") {
            let ih = u64::from(cfg.dsa_n_head);
            let id = u64::from(cfg.dsa_head_dim);
            for (name, kind, dims) in [
                ("mtp.idx_q_norm.weight", TensorKind::F32, vec![e]),
                ("mtp.idx_q_norm.bias", TensorKind::F32, vec![e]),
                ("mtp.idx_wq_b.weight", TensorKind::Matrix, vec![e, ih * id]),
                ("mtp.idx_wk.weight", TensorKind::Matrix, vec![e, id]),
                ("mtp.idx_k_norm.weight", TensorKind::F32, vec![id]),
                ("mtp.idx_k_norm.bias", TensorKind::F32, vec![id]),
                ("mtp.idx_weights.weight", TensorKind::Matrix, vec![e, ih]),
            ] {
                expect_tensor(by_name, name, kind, &dims)?;
            }
        }
    }
    if present(by_name, "mtp.ffn_gate_inp.weight") {
        for (name, kind, dims) in [
            ("mtp.ffn_gate_inp.weight", TensorKind::Matrix, vec![e, ne]),
            ("mtp.ffn_exp_probs_b", TensorKind::F32, vec![ne]),
            ("mtp.moe_down_proj.weight", TensorKind::Matrix, vec![e, ld]),
            ("mtp.moe_up_norm.weight", TensorKind::F32, vec![ld]),
            ("mtp.moe_up_proj.weight", TensorKind::Matrix, vec![ld, e]),
            ("mtp.ffn_up_exps.weight", TensorKind::Matrix, vec![ld, fe, ne]),
            ("mtp.ffn_down_exps.weight", TensorKind::Matrix, vec![fe, ld, ne]),
            ("mtp.ffn_up_shexp.weight", TensorKind::Matrix, vec![e, fe]),
            ("mtp.ffn_down_shexp.weight", TensorKind::Matrix, vec![fe, e]),
        ] {
            expect_tensor(by_name, name, kind, &dims)?;
        }
    } else {
        expect_tensor(
            by_name,
            "mtp.ffn_up.weight",
            TensorKind::Matrix,
            &[e, fd],
        )?;
        expect_tensor(
            by_name,
            "mtp.ffn_down.weight",
            TensorKind::Matrix,
            &[fd, e],
        )?;
    }
    Ok(())
}

/// Expected layout table for the base artifact (DSA included when the
/// identified shape carries indexer geometry; dense MTP when nextn is set).
pub(crate) fn layouts(shape: Shape) -> Vec<LayoutSpec> {
    let cfg = Config::defaults_for(shape);
    let mut out = Vec::new();
    let mut add = |name: String, class: TypeClass, dims: &[u64]| {
        let mut dim = [0u64; 8];
        dim[..dims.len()].copy_from_slice(dims);
        out.push(LayoutSpec {
            name,
            class,
            ndim: dims.len() as u32,
            dim,
        });
    };
    let f32c = TypeClass::Exact(F32);
    let mat = TypeClass::MistralMatrix;
    let e = u64::from(shape.n_embd);
    let v = u64::from(shape.n_vocab);
    let wr = u64::from(shape.n_hc);
    let hd = u64::from(shape.n_head_dim);
    let q_dim = u64::from(shape.n_head) * hd;
    let kv_dim = u64::from(shape.n_head_kv) * hd;
    let qk_dim = u64::from(cfg.gdp_qk_head) * u64::from(cfg.gdp_qk_head_dim);
    let v_dim = u64::from(cfg.gdp_v_head) * u64::from(cfg.gdp_v_head_dim);
    let nh = u64::from(cfg.gdp_num_householder);
    let ck = u64::from(cfg.gdp_conv_kernel);
    let ld = u64::from(cfg.expert_latent_dim);
    let fe = u64::from(shape.n_ff_exp);
    let ne = u64::from(shape.n_expert);
    let fd = u64::from(shape.n_ff_dense);

    for (name, class, dims) in [
        ("token_embd.weight", mat, vec![e, v]),
        ("output_wide_read.weight", f32c, vec![wr]),
        ("output_norm.weight", f32c, vec![e]),
        ("output.weight", mat, vec![e, v]),
    ] {
        add(name.into(), class, &dims);
    }

    for (il, block) in cfg.blocks.iter().enumerate() {
        let p = format!("blk.{il}");
        if let Some(mixer) = block.mixer {
            for (suffix, dims) in [
                ("attn_read.weight", vec![wr]),
                ("attn_write.weight", vec![wr]),
                ("attn_retain.weight", vec![wr]),
                ("attn_norm.weight", vec![e]),
            ] {
                add(format!("{p}.{suffix}"), f32c, &dims);
            }
            match mixer {
                Mixer::Attn => {
                    for (suffix, dims) in [
                        ("attn_q.weight", vec![e, q_dim]),
                        ("attn_k.weight", vec![e, kv_dim]),
                        ("attn_v.weight", vec![e, kv_dim]),
                        ("attn_output.weight", vec![q_dim, e]),
                    ] {
                        add(format!("{p}.{suffix}"), mat, &dims);
                    }
                    if cfg.dsa_n_head > 0 {
                        let ih = u64::from(cfg.dsa_n_head);
                        let id = u64::from(cfg.dsa_head_dim);
                        for (suffix, class, dims) in [
                            ("idx_q_norm.weight", f32c, vec![e]),
                            ("idx_q_norm.bias", f32c, vec![e]),
                            ("idx_wq_b.weight", mat, vec![e, ih * id]),
                            ("idx_wk.weight", mat, vec![e, id]),
                            ("idx_k_norm.weight", f32c, vec![id]),
                            ("idx_k_norm.bias", f32c, vec![id]),
                            ("idx_weights.weight", mat, vec![e, ih]),
                        ] {
                            add(format!("{p}.{suffix}"), class, &dims);
                        }
                    }
                }
                Mixer::Gdp => {
                    let vh = u64::from(cfg.gdp_v_head);
                    for (suffix, class, dims) in [
                        ("gdp_q.weight", mat, vec![e, qk_dim]),
                        ("gdp_k.weight", mat, vec![e, nh * qk_dim]),
                        ("gdp_v.weight", mat, vec![e, nh * v_dim]),
                        ("gdp_decay.weight", mat, vec![e, vh]),
                        ("gdp_beta.weight", mat, vec![e, nh * vh]),
                        ("gdp_gate.weight", mat, vec![e, v_dim]),
                        ("gdp_out.weight", mat, vec![v_dim, e]),
                        ("gdp_q_conv.weight", f32c, vec![ck, qk_dim]),
                        ("gdp_k_conv.weight", f32c, vec![ck, nh * qk_dim]),
                        ("gdp_v_conv.weight", f32c, vec![ck, nh * v_dim]),
                        ("gdp_a_log.weight", f32c, vec![vh]),
                        ("gdp_dt_bias.weight", f32c, vec![vh]),
                        ("gdp_o_norm.weight", f32c, vec![v_dim]),
                    ] {
                        add(format!("{p}.{suffix}"), class, &dims);
                    }
                }
            }
        }
        match block.ffn {
            Some(Ffn::Dense) => {
                for suffix in ["ffn_read.weight", "ffn_write.weight", "ffn_retain.weight"] {
                    add(format!("{p}.{suffix}"), f32c, &[wr]);
                }
                add(format!("{p}.ffn_norm.weight"), f32c, &[e]);
                add(format!("{p}.ffn_up.weight"), mat, &[e, fd]);
                add(format!("{p}.ffn_down.weight"), mat, &[fd, e]);
            }
            Some(Ffn::Moe) => {
                for suffix in ["ffn_read.weight", "ffn_write.weight", "ffn_retain.weight"] {
                    add(format!("{p}.{suffix}"), f32c, &[wr]);
                }
                add(format!("{p}.ffn_norm.weight"), f32c, &[e]);
                add(format!("{p}.moe_sc_read.weight"), f32c, &[wr]);
                add(format!("{p}.moe_sc_norm.weight"), f32c, &[e]);
                add(format!("{p}.ffn_gate_inp.weight"), mat, &[e, ne]);
                add(format!("{p}.ffn_exp_probs_b"), f32c, &[ne]);
                add(format!("{p}.moe_down_proj.weight"), mat, &[e, ld]);
                add(format!("{p}.moe_up_norm.weight"), f32c, &[ld]);
                add(format!("{p}.moe_up_proj.weight"), mat, &[ld, e]);
                add(format!("{p}.ffn_up_exps.weight"), mat, &[ld, fe, ne]);
                add(format!("{p}.ffn_down_exps.weight"), mat, &[fe, ld, ne]);
                add(format!("{p}.ffn_up_shexp.weight"), mat, &[e, fe]);
                add(format!("{p}.ffn_down_shexp.weight"), mat, &[fe, e]);
            }
            None => {}
        }
    }

    if shape.n_nextn_predict > 0 {
        let f32o = TypeClass::OptionalExact(F32);
        let mato = TypeClass::MistralMtpMatrix;
        for (name, class, dims) in [
            ("mtp.enorm.weight", f32c, vec![e]),
            ("mtp.hnorm.weight", f32c, vec![e]),
            ("mtp.eh_proj.weight", mat, vec![2 * e, e]),
            ("mtp.ffn_norm.weight", f32c, vec![e]),
            ("mtp.shared_head_norm.weight", f32c, vec![e]),
            // Dense MTP predictor (optional: the artifact may carry a MoE MTP).
            ("mtp.ffn_up.weight", mato, vec![e, fd]),
            ("mtp.ffn_down.weight", mato, vec![fd, e]),
            // Attention + MoE MTP predictor (optional: the artifact may carry
            // the dense predictor instead).
            ("mtp.attn_norm.weight", f32o, vec![e]),
            ("mtp.attn_q.weight", mato, vec![e, q_dim]),
            ("mtp.attn_k.weight", mato, vec![e, kv_dim]),
            ("mtp.attn_v.weight", mato, vec![e, kv_dim]),
            ("mtp.attn_output.weight", mato, vec![q_dim, e]),
            ("mtp.ffn_gate_inp.weight", mato, vec![e, ne]),
            ("mtp.ffn_exp_probs_b", f32o, vec![ne]),
            ("mtp.moe_sc_norm.weight", f32o, vec![e]),
            ("mtp.moe_down_proj.weight", mato, vec![e, ld]),
            ("mtp.moe_up_norm.weight", f32o, vec![ld]),
            ("mtp.moe_up_proj.weight", mato, vec![ld, e]),
            ("mtp.ffn_up_exps.weight", mato, vec![ld, fe, ne]),
            ("mtp.ffn_down_exps.weight", mato, vec![fe, ld, ne]),
            ("mtp.ffn_up_shexp.weight", mato, vec![e, fe]),
            ("mtp.ffn_down_shexp.weight", mato, vec![fe, e]),
        ] {
            add(name.into(), class, &dims);
        }
        if cfg.dsa_n_head > 0 {
            let ih = u64::from(cfg.dsa_n_head);
            let id = u64::from(cfg.dsa_head_dim);
            for (name, class, dims) in [
                ("mtp.idx_q_norm.weight", f32o, vec![e]),
                ("mtp.idx_q_norm.bias", f32o, vec![e]),
                ("mtp.idx_wq_b.weight", mato, vec![e, ih * id]),
                ("mtp.idx_wk.weight", mato, vec![e, id]),
                ("mtp.idx_k_norm.weight", f32o, vec![id]),
                ("mtp.idx_k_norm.bias", f32o, vec![id]),
                ("mtp.idx_weights.weight", mato, vec![e, ih]),
            ] {
                add(name.into(), class, &dims);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::shape::{
        route_architecture, select_mistral5_shape, ArchRoute, ModelFamily, SHAPE_MISTRAL5_FLASH,
        SHAPE_MISTRAL5_MINI, SHAPE_MISTRAL5_NANO,
    };

    fn put_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(buf: &mut Vec<u8>, s: &[u8]) {
        put_u64(buf, s.len() as u64);
        buf.extend_from_slice(s);
    }
    fn put_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        put_str(buf, key.as_bytes());
        put_u32(buf, 8);
        put_str(buf, val.as_bytes());
    }
    fn put_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        put_str(buf, key.as_bytes());
        put_u32(buf, 4);
        put_u32(buf, val);
    }
    fn put_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        put_str(buf, key.as_bytes());
        put_u32(buf, 6);
        buf.extend_from_slice(&val.to_le_bytes());
    }
    fn put_kv_tokens(buf: &mut Vec<u8>, count: u64) {
        put_str(buf, b"tokenizer.ggml.tokens");
        put_u32(buf, 9);
        put_u32(buf, 8);
        put_u64(buf, count);
        for _ in 0..count {
            put_str(buf, b"");
        }
    }

    fn mini_metadata() -> Vec<(String, Meta)> {
        vec![
            ("general.architecture".into(), Meta::Str("mistral5".into())),
            ("mistral5.hybrid_layer_pattern".into(), Meta::Str(MINI_PATTERN.into())),
            ("mistral5.block_count".into(), Meta::U32(7)),
            ("mistral5.embedding_length".into(), Meta::U32(128)),
            ("mistral5.feed_forward_length".into(), Meta::U32(256)),
            ("mistral5.context_length".into(), Meta::U32(4096)),
            ("mistral5.attention.head_count".into(), Meta::U32(4)),
            ("mistral5.attention.head_count_kv".into(), Meta::U32(1)),
            ("mistral5.attention.key_length".into(), Meta::U32(64)),
            ("mistral5.attention.value_length".into(), Meta::U32(64)),
            ("mistral5.attention.layer_norm_rms_epsilon".into(), Meta::F32(1e-5)),
            ("mistral5.wide_residual.count".into(), Meta::U32(3)),
            ("mistral5.wide_residual.max_forget".into(), Meta::F32(0.1)),
            ("mistral5.gdp.qk_head_count".into(), Meta::U32(4)),
            ("mistral5.gdp.v_head_count".into(), Meta::U32(4)),
            ("mistral5.gdp.qk_head_dim".into(), Meta::U32(32)),
            ("mistral5.gdp.v_head_dim".into(), Meta::U32(32)),
            ("mistral5.gdp.conv_kernel".into(), Meta::U32(4)),
            ("mistral5.gdp.num_householder".into(), Meta::U32(3)),
            ("mistral5.gdp.decay_lower_bound".into(), Meta::F32(-20.0)),
            ("mistral5.expert_count".into(), Meta::U32(16)),
            ("mistral5.expert_used_count".into(), Meta::U32(4)),
            ("mistral5.expert_shared_count".into(), Meta::U32(1)),
            ("mistral5.expert_latent_dim".into(), Meta::U32(64)),
            ("mistral5.expert_feed_forward_length".into(), Meta::U32(128)),
            ("mistral5.expert_weight_scale".into(), Meta::F32(3.16)),
            ("mistral5.router_bias_space".into(), Meta::Str("score".into())),
            ("mistral5.squared_relu_tanh_clamp_scale".into(), Meta::F32(16.0)),
            ("mistral5.dsa.head_count".into(), Meta::U32(0)),
            ("mistral5.dsa.head_dim".into(), Meta::U32(0)),
            ("mistral5.dsa.top_k".into(), Meta::U32(0)),
            ("mistral5.nextn_predict_layers".into(), Meta::U32(0)),
        ]
    }

    #[derive(Clone)]
    enum Meta {
        Str(String),
        U32(u32),
        F32(f32),
    }

    fn write_gguf(kvs: &[(String, Meta)], tensors: &[(&str, &[u64], u32)], tag: &str) -> std::path::PathBuf {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        put_u32(&mut buf, 3);
        put_u64(&mut buf, tensors.len() as u64);
        put_u64(&mut buf, kvs.len() as u64 + 1);
        for (key, val) in kvs {
            match val {
                Meta::Str(s) => put_kv_str(&mut buf, key, s),
                Meta::U32(v) => put_kv_u32(&mut buf, key, *v),
                Meta::F32(v) => put_kv_f32(&mut buf, key, *v),
            }
        }
        put_kv_tokens(&mut buf, 1024);
        let mut rel = 0u64;
        let mut spans = Vec::new();
        for (name, dims, typ) in tensors {
            put_str(&mut buf, name.as_bytes());
            put_u32(&mut buf, dims.len() as u32);
            for d in *dims {
                put_u64(&mut buf, *d);
            }
            put_u32(&mut buf, *typ);
            put_u64(&mut buf, rel);
            let elems: u64 = dims.iter().product();
            let bytes = crate::tensors::tensor_nbytes(*typ, elems).unwrap_or(0);
            spans.push((rel, bytes));
            rel += bytes;
        }
        let align = 32u64;
        let rem = (buf.len() as u64) % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem) as usize, 0);
        }
        let data_pos = buf.len() as u64;
        let mut end = data_pos;
        for (off, bytes) in spans {
            end = end.max(data_pos + off + bytes);
        }
        buf.resize(end as usize, 0);
        let path = std::env::temp_dir().join(format!("ds4-mistral5-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&path, buf).unwrap();
        path
    }

    fn mini_tensors() -> Vec<(String, Vec<u64>, u32)> {
        let s = SHAPE_MISTRAL5_MINI;
        let cfg = Config::defaults_for(s);
        let e = s.n_embd as u64;
        let v = s.n_vocab as u64;
        let wr = s.n_hc as u64;
        let hd = s.n_head_dim as u64;
        let q_dim = s.n_head as u64 * hd;
        let kv_dim = s.n_head_kv as u64 * hd;
        let qk_dim = cfg.gdp_qk_head as u64 * cfg.gdp_qk_head_dim as u64;
        let v_dim = cfg.gdp_v_head as u64 * cfg.gdp_v_head_dim as u64;
        let nh = cfg.gdp_num_householder as u64;
        let ck = cfg.gdp_conv_kernel as u64;
        let ld = cfg.expert_latent_dim as u64;
        let fe = s.n_ff_exp as u64;
        let ne = s.n_expert as u64;
        let fd = s.n_ff_dense as u64;
        let mut out: Vec<(String, Vec<u64>, u32)> = Vec::new();
        let f = |out: &mut Vec<(String, Vec<u64>, u32)>, name: String, dims: Vec<u64>, typ: u32| {
            out.push((name, dims, typ));
        };
        f(&mut out, "token_embd.weight".into(), vec![e, v], F32);
        f(&mut out, "output_wide_read.weight".into(), vec![wr], F32);
        f(&mut out, "output_norm.weight".into(), vec![e], F32);
        f(&mut out, "output.weight".into(), vec![e, v], F32);
        for (il, block) in cfg.blocks.iter().enumerate() {
            let p = format!("blk.{il}");
            if let Some(mixer) = block.mixer {
                for suffix in ["attn_read.weight", "attn_write.weight", "attn_retain.weight"] {
                    f(&mut out, format!("{p}.{suffix}"), vec![wr], F32);
                }
                f(&mut out, format!("{p}.attn_norm.weight"), vec![e], F32);
                match mixer {
                    Mixer::Attn => {
                        f(&mut out, format!("{p}.attn_q.weight"), vec![e, q_dim], Q8_0);
                        f(&mut out, format!("{p}.attn_k.weight"), vec![e, kv_dim], Q8_0);
                        f(&mut out, format!("{p}.attn_v.weight"), vec![e, kv_dim], Q8_0);
                        f(&mut out, format!("{p}.attn_output.weight"), vec![q_dim, e], Q8_0);
                    }
                    Mixer::Gdp => {
                        let vh = cfg.gdp_v_head as u64;
                        for (suffix, dims) in [
                            ("gdp_q.weight", vec![e, qk_dim]),
                            ("gdp_k.weight", vec![e, nh * qk_dim]),
                            ("gdp_v.weight", vec![e, nh * v_dim]),
                            ("gdp_decay.weight", vec![e, vh]),
                            ("gdp_beta.weight", vec![e, nh * vh]),
                            ("gdp_gate.weight", vec![e, v_dim]),
                            ("gdp_out.weight", vec![v_dim, e]),
                        ] {
                            f(&mut out, format!("{p}.{suffix}"), dims, Q8_0);
                        }
                        for (suffix, dims) in [
                            ("gdp_q_conv.weight", vec![ck, qk_dim]),
                            ("gdp_k_conv.weight", vec![ck, nh * qk_dim]),
                            ("gdp_v_conv.weight", vec![ck, nh * v_dim]),
                            ("gdp_a_log.weight", vec![vh]),
                            ("gdp_dt_bias.weight", vec![vh]),
                            ("gdp_o_norm.weight", vec![v_dim]),
                        ] {
                            f(&mut out, format!("{p}.{suffix}"), dims, F32);
                        }
                    }
                }
            }
            match block.ffn {
                Some(Ffn::Dense) => {
                    for suffix in ["ffn_read.weight", "ffn_write.weight", "ffn_retain.weight"] {
                        f(&mut out, format!("{p}.{suffix}"), vec![wr], F32);
                    }
                    f(&mut out, format!("{p}.ffn_norm.weight"), vec![e], F32);
                    f(&mut out, format!("{p}.ffn_up.weight"), vec![e, fd], Q8_0);
                    f(&mut out, format!("{p}.ffn_down.weight"), vec![fd, e], Q8_0);
                }
                Some(Ffn::Moe) => {
                    for suffix in ["ffn_read.weight", "ffn_write.weight", "ffn_retain.weight"] {
                        f(&mut out, format!("{p}.{suffix}"), vec![wr], F32);
                    }
                    f(&mut out, format!("{p}.ffn_norm.weight"), vec![e], F32);
                    f(&mut out, format!("{p}.moe_sc_read.weight"), vec![wr], F32);
                    f(&mut out, format!("{p}.moe_sc_norm.weight"), vec![e], F32);
                    f(&mut out, format!("{p}.ffn_gate_inp.weight"), vec![e, ne], F32);
                    f(&mut out, format!("{p}.ffn_exp_probs_b"), vec![ne], F32);
                    f(&mut out, format!("{p}.moe_down_proj.weight"), vec![e, ld], Q8_0);
                    f(&mut out, format!("{p}.moe_up_norm.weight"), vec![ld], F32);
                    f(&mut out, format!("{p}.moe_up_proj.weight"), vec![ld, e], Q8_0);
                    f(&mut out, format!("{p}.ffn_up_exps.weight"), vec![ld, fe, ne], MXFP4);
                    f(&mut out, format!("{p}.ffn_down_exps.weight"), vec![fe, ld, ne], MXFP4);
                    f(&mut out, format!("{p}.ffn_up_shexp.weight"), vec![e, fe], Q8_0);
                    f(&mut out, format!("{p}.ffn_down_shexp.weight"), vec![fe, e], Q8_0);
                }
                None => {}
            }
        }
        out
    }

    #[test]
    fn routes_by_embedding_width() {
        assert_eq!(
            route_architecture(Some(b"mistral5")),
            ArchRoute::Mistral5Select
        );
        assert_eq!(
            ModelFamily::from_oracle_name("mistral5"),
            Some(ModelFamily::Mistral5)
        );
        assert_eq!(SHAPE_MISTRAL5_MINI.n_embd, 128);
        assert_eq!(SHAPE_MISTRAL5_NANO.n_embd, 3072);
        assert_eq!(SHAPE_MISTRAL5_FLASH.n_embd, 5632);
        assert_eq!(select_mistral5_shape(128), Some(SHAPE_MISTRAL5_MINI));
        assert_eq!(select_mistral5_shape(3072), Some(SHAPE_MISTRAL5_NANO));
        assert_eq!(select_mistral5_shape(5632), Some(SHAPE_MISTRAL5_FLASH));
        assert_eq!(select_mistral5_shape(129), None);
        assert_eq!(SHAPE_MISTRAL5_MINI.family.oracle_name(), "mistral5");
        assert_eq!(SHAPE_MISTRAL5_MINI.variant as i32, 32);
    }

    #[test]
    fn parses_hybrid_patterns() {
        let nano = parse_hybrid_pattern(NANO_PATTERN.as_bytes()).unwrap();
        assert_eq!(nano.len(), 44);
        assert_eq!(nano[5], Block { mixer: Some(Mixer::Attn), ffn: Some(Ffn::Moe) });
        assert_eq!(nano[1], Block { mixer: None, ffn: Some(Ffn::Dense) });
        let flash = parse_hybrid_pattern(FLASH_PATTERN.as_bytes()).unwrap();
        assert_eq!(flash.len(), 56);
        let mini = parse_hybrid_pattern(MINI_PATTERN.as_bytes()).unwrap();
        assert_eq!(mini.len(), 7);
        assert_eq!(mini[0], Block { mixer: Some(Mixer::Gdp), ffn: None });
        assert_eq!(mini[3], Block { mixer: Some(Mixer::Attn), ffn: Some(Ffn::Moe) });
        assert!(parse_hybrid_pattern(b"M-MX").is_err());
        assert!(parse_hybrid_pattern(b"").is_err());
    }

    #[test]
    fn metadata_accepts_and_rejects_mutations() {
        let shape = SHAPE_MISTRAL5_MINI;
        let base = mini_metadata();
        let path = write_gguf(&base, &[], "meta");
        let g = GgufFile::open(&path).unwrap();
        let cfg = validate_metadata(&g, &shape).unwrap();
        assert_eq!(cfg.blocks.len(), 7);
        assert_eq!(cfg.expert_latent_dim, 64);
        assert_eq!(cfg.nextn_predict, 0);
        drop(g);
        std::fs::remove_file(&path).unwrap();

        let mutations: [(&str, Meta); 12] = [
            ("mistral5.hybrid_layer_pattern", Meta::Str("M-M*EMEM".into())),
            ("mistral5.embedding_length", Meta::U32(129)),
            ("mistral5.attention.head_count", Meta::U32(8)),
            ("mistral5.attention.layer_norm_rms_epsilon", Meta::F32(1e-6)),
            ("mistral5.wide_residual.count", Meta::U32(2)),
            ("mistral5.gdp.v_head_count", Meta::U32(3)),
            ("mistral5.gdp.conv_kernel", Meta::U32(0)),
            ("mistral5.expert_used_count", Meta::U32(2)),
            ("mistral5.expert_weight_scale", Meta::F32(2.0)),
            ("mistral5.router_bias_space", Meta::Str("linear".into())),
            ("mistral5.dsa.head_count", Meta::U32(2)),
            ("mistral5.nextn_predict_layers", Meta::U32(2)),
        ];
        for (i, (key, value)) in mutations.into_iter().enumerate() {
            if key == "mistral5.nextn_predict_layers" {
                // Accepted as a count: only the shape flag tracks it.
                let mut kvs = base.clone();
                for (k, v) in &mut kvs {
                    if k == key {
                        *v = value.clone();
                    }
                }
                let path = write_gguf(&kvs, &[], &format!("mut-ok-{i}"));
                let g = GgufFile::open(&path).unwrap();
                let cfg = validate_metadata(&g, &shape).unwrap();
                assert_eq!(cfg.nextn_predict, 2);
                drop(g);
                std::fs::remove_file(&path).unwrap();
                continue;
            }
            let mut kvs = base.clone();
            for (k, v) in &mut kvs {
                if k == key {
                    *v = value.clone();
                }
            }
            let path = write_gguf(&kvs, &[], &format!("mut-{i}"));
            let g = GgufFile::open(&path).unwrap();
            assert!(
                validate_metadata(&g, &shape).is_err(),
                "accepted mutation {key}"
            );
            drop(g);
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn tensor_plan_accepts_mini_and_rejects_layout_change() {
        let shape = SHAPE_MISTRAL5_MINI;
        let cfg = Config::defaults_for(shape);
        let tensors = mini_tensors();
        let refs: Vec<(&str, Vec<u64>, u32)> = tensors
            .iter()
            .map(|(n, d, t)| (n.as_str(), d.clone(), *t))
            .collect();
        let refs_slices: Vec<(&str, &[u64], u32)> = refs
            .iter()
            .map(|(n, d, t)| (*n, d.as_slice(), *t))
            .collect();
        let meta = mini_metadata();
        let path = write_gguf(&meta, &refs_slices, "full");
        let g = GgufFile::open(&path).unwrap();
        let parsed = parse_gfile(&g).unwrap();
        validate_tensor_list(&parsed, shape, &cfg).unwrap();
        // Layout table and the validated tensor names agree for the base set.
        let specs = layouts(shape);
        assert_eq!(specs.len(), tensors.len());
        for (name, _dims, _typ) in &tensors {
            assert!(specs.iter().any(|s| s.name == *name), "layout missing {name}");
        }
        // Mutation: wrong expert stack dimension is rejected.
        let mut bad = tensors.clone();
        if let Some(t) = bad.iter_mut().find(|(n, _, _)| n.ends_with("ffn_up_exps.weight")) {
            t.1[2] = 8;
        }
        let bad_refs: Vec<(&str, Vec<u64>, u32)> = bad
            .iter()
            .map(|(n, d, t)| (n.as_str(), d.clone(), *t))
            .collect();
        let bad_slices: Vec<(&str, &[u64], u32)> = bad_refs
            .iter()
            .map(|(n, d, t)| (*n, d.as_slice(), *t))
            .collect();
        let bad_path = write_gguf(&meta, &bad_slices, "bad-tensors");
        let gb = GgufFile::open(&bad_path).unwrap();
        let parsed_bad = parse_gfile(&gb).unwrap();
        assert!(validate_tensor_list(&parsed_bad, shape, &cfg).is_err());
        drop(gb);
        drop(g);
        std::fs::remove_file(&bad_path).unwrap();
        std::fs::remove_file(&path).unwrap();
    }
}
