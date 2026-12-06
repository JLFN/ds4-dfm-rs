//! Qwen4-35B-A3B tensor layout.
//!
//! Names and shapes follow the UD-IQ4_XS GGUF exactly; the reference is
//! llama.cpp b12992 `src/models/qwen4exp.cpp` (`load_arch_tensors`), where
//! each `create_tensor` brace list is the ggml `ne` order used here.
//!
//! Differences from the 3.8 layout that live in this file alone:
//! - hyper-connection mixers are `hc_attn_*` / `hc_ffn_*` with a merged
//!   `down_inject` of `[hc_dim, hc_lr + hc]` (qwen4exp.cpp:258-264);
//! - a linear block writes one `attn_qkv_gate` merge and `ssm_*` tensors
//!   (qwen4exp.cpp:281-289), not `linear_attn.*`;
//! - a full block writes separate `attn_q/k/v` plus `indexer.*`
//!   (qwen4exp.cpp:269-279);
//! - `ffn_down_exps` is one tensor, with no 512/128 main/tail split;
//! - PLE tensors are `ple_*` and live on block 1 (qwen4exp.cpp:292-298);
//! - the embedded nextn block is `blk.40.nextn.*` (qwen4exp.cpp:327-333).

use crate::bind::qwen4exp_layer_is_full_attention;
use crate::layout::{LayoutSpec, TypeClass};
use crate::shape::{Shape, Variant};
use crate::ModelFamily;

fn spec(
    out: &mut Vec<LayoutSpec>,
    name: impl Into<String>,
    class: TypeClass,
    ndim: u32,
    dim: [u64; 8],
) {
    out.push(LayoutSpec {
        name: name.into(),
        class,
        ndim,
        dim,
    });
}

/// One entry in the per-layer name/shape script. Keeping the table in one
/// place is what lets the layout and the bind catalog stay identical.
fn block_layouts(shape: &Shape, il: u32) -> Vec<LayoutSpec> {
    let e = shape.n_embd as u64;
    let hc = shape.n_hc as u64;
    let hc_dim = e * hc;
    let hc_lr = shape.hc_lowrank as u64;
    let head_dim = shape.n_head_dim as u64;
    let kv_dim = shape.n_head_kv as u64 * head_dim;
    let q_dim = 2 * shape.n_head as u64 * head_dim;
    let out_dim = shape.n_head as u64 * head_dim;
    let idx_dim = shape.n_indexer_head_dim as u64;
    let idx_q_dim = shape.n_indexer_head as u64 * idx_dim;
    let experts = shape.n_expert as u64;
    let ff = shape.n_ff_exp as u64;
    let shexp = shape.n_ff_shexp as u64;
    let key_dim = shape.linear_key_head_count as u64 * shape.n_kda_head_dim as u64;
    let lin_value_dim = shape.linear_value_head_count as u64 * shape.n_kda_head_dim as u64;
    let conv_dim = 2 * key_dim + lin_value_dim;
    let qkv_gate_dim = key_dim * 2 + lin_value_dim + lin_value_dim;

    let p = format!("blk.{il}");
    let plain = TypeClass::Qwen4Plain;
    let matrix = TypeClass::Qwen4Matrix;
    let mut out = Vec::new();

    // Two hyper-connection mixers per block.
    spec(
        &mut out,
        format!("{p}.hc_attn_norm.weight"),
        plain,
        2,
        [e, hc, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.hc_attn_up.weight"),
        matrix,
        2,
        [hc_lr, hc_dim, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.hc_attn_down_inject.weight"),
        matrix,
        2,
        [hc_dim, hc_lr + hc, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.hc_ffn_norm.weight"),
        plain,
        2,
        [e, hc, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.hc_ffn_up.weight"),
        matrix,
        2,
        [hc_lr, hc_dim, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.hc_ffn_down_inject.weight"),
        matrix,
        2,
        [hc_dim, hc_lr + hc, 0, 0, 0, 0, 0, 0],
    );

    if il < shape.n_layer && qwen4exp_layer_is_full_attention(shape, il) || il >= shape.n_layer {
        spec(
            &mut out,
            format!("{p}.attn_q.weight"),
            matrix,
            2,
            [e, q_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.attn_k.weight"),
            matrix,
            2,
            [e, kv_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.attn_v.weight"),
            matrix,
            2,
            [e, kv_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.attn_output.weight"),
            matrix,
            2,
            [out_dim, e, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.attn_q_norm.weight"),
            plain,
            1,
            [head_dim, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.attn_k_norm.weight"),
            plain,
            1,
            [head_dim, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.indexer.q_proj.weight"),
            matrix,
            2,
            [e, idx_q_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.indexer.k_proj.weight"),
            matrix,
            2,
            [e, idx_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.indexer.q_norm.weight"),
            plain,
            1,
            [idx_dim, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.indexer.k_norm.weight"),
            plain,
            1,
            [idx_dim, 0, 0, 0, 0, 0, 0, 0],
        );
    } else {
        spec(
            &mut out,
            format!("{p}.attn_qkv_gate.weight"),
            matrix,
            2,
            [e, qkv_gate_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ssm_conv1d.weight"),
            plain,
            2,
            [shape.n_ssm_conv as u64, conv_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ssm_dt.bias"),
            plain,
            1,
            [shape.linear_value_head_count as u64, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ssm_a"),
            plain,
            1,
            [shape.linear_value_head_count as u64, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ssm_beta_alpha.weight"),
            matrix,
            2,
            [
                e,
                2 * shape.linear_value_head_count as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
        );
        spec(
            &mut out,
            format!("{p}.ssm_norm.weight"),
            plain,
            1,
            [shape.n_kda_head_dim as u64, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ssm_out.weight"),
            matrix,
            2,
            [lin_value_dim, e, 0, 0, 0, 0, 0, 0],
        );
    }

    // Routed and shared-expert FFN.
    spec(
        &mut out,
        format!("{p}.ffn_gate_inp.weight"),
        plain,
        2,
        [e, experts, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_gate_inp_shexp.weight"),
        plain,
        1,
        [e, 0, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_gate_exps.weight"),
        matrix,
        3,
        [e, ff, experts, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_up_exps.weight"),
        matrix,
        3,
        [e, ff, experts, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_down_exps.weight"),
        matrix,
        3,
        [ff, e, experts, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_gate_shexp.weight"),
        matrix,
        2,
        [e, shexp, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_up_shexp.weight"),
        matrix,
        2,
        [e, shexp, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        format!("{p}.ffn_down_shexp.weight"),
        matrix,
        2,
        [shexp, e, 0, 0, 0, 0, 0, 0],
    );

    // PLE lives on one block only; the zero-based id comes from
    // `qwen4exp.ple.layers`.
    if il as u32 == crate::qwen4_35b::PLE_LAYER_ZERO_BASED {
        spec(
            &mut out,
            format!("{p}.ple_key.weight"),
            matrix,
            2,
            [e, hc_dim, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ple_value.weight"),
            matrix,
            2,
            [e, e, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ple_norm_key.weight"),
            plain,
            2,
            [e, hc, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ple_norm_query.weight"),
            plain,
            2,
            [e, hc, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ple_norm_conv.weight"),
            plain,
            2,
            [e, hc, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.ple_conv1d.weight"),
            matrix,
            3,
            [
                crate::qwen4_35b::PLE_CONV_KERNEL as u64,
                1,
                hc_dim,
                0,
                0,
                0,
                0,
                0,
            ],
        );
    }

    // The embedded nextn block carries its own head mixer.
    if il == shape.n_layer {
        spec(
            &mut out,
            format!("{p}.nextn.eh_proj.weight"),
            matrix,
            2,
            [2 * e, e, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.nextn.enorm.weight"),
            plain,
            1,
            [e, 0, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.nextn.hnorm.weight"),
            plain,
            2,
            [e, hc, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.nextn.hc_head_norm.weight"),
            plain,
            2,
            [e, hc, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.nextn.hc_head_down.weight"),
            matrix,
            2,
            [hc_dim, hc_lr, 0, 0, 0, 0, 0, 0],
        );
        spec(
            &mut out,
            format!("{p}.nextn.hc_head_up.weight"),
            matrix,
            2,
            [hc_lr, hc_dim, 0, 0, 0, 0, 0, 0],
        );
    }

    out
}

/// The 35B main-GGUF layout. This is the Unsloth form: the nextn block is
/// embedded at `blk.<n_layer>`.
pub fn layouts(shape: &Shape) -> Vec<LayoutSpec> {
    let mut out = Vec::new();
    debug_assert_eq!(shape.family, ModelFamily::Qwen4);
    debug_assert_eq!(shape.variant, Variant::Qwen4_35B);
    let e = shape.n_embd as u64;
    let hc = shape.n_hc as u64;
    let hc_dim = e * hc;
    let hc_lr = shape.hc_lowrank as u64;

    spec(
        &mut out,
        "token_embd.weight",
        TypeClass::Qwen4Matrix,
        2,
        [e, shape.n_vocab as u64, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        "output.weight",
        TypeClass::Qwen4Matrix,
        2,
        [e, shape.n_vocab as u64, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        "output_hc_norm.weight",
        TypeClass::Qwen4Plain,
        2,
        [e, hc, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        "output_hc_down.weight",
        TypeClass::Qwen4Matrix,
        2,
        [hc_dim, hc_lr, 0, 0, 0, 0, 0, 0],
    );
    spec(
        &mut out,
        "output_hc_up.weight",
        TypeClass::Qwen4Matrix,
        2,
        [hc_lr, hc_dim, 0, 0, 0, 0, 0, 0],
    );

    for il in 0..=shape.n_layer {
        out.extend(block_layouts(shape, il));
    }
    out
}
