//! Qwen4-35B-A3B bind catalog.
//!
//! Every name the 35B GGUF carries is required: the artifact is one
//! self-contained file (embedded nextn block), so a missing tensor means the
//! file is not the model the shape describes. Names mirror
//! `qwen4_35b::layout::layouts` exactly.

use crate::bind::{BindName, BindNeed};
use crate::shape::Shape;

fn req(out: &mut Vec<BindName>, name: impl Into<String>) {
    out.push(BindName {
        name: name.into(),
        need: BindNeed::Required,
    });
}

pub fn bind_names(shape: &Shape) -> Vec<BindName> {
    let mut out = Vec::new();
    req(&mut out, "token_embd.weight");
    req(&mut out, "output.weight");
    req(&mut out, "output_hc_norm.weight");
    req(&mut out, "output_hc_down.weight");
    req(&mut out, "output_hc_up.weight");

    for il in 0..=shape.n_layer {
        let p = format!("blk.{il}");
        req(&mut out, format!("{p}.hc_attn_norm.weight"));
        req(&mut out, format!("{p}.hc_attn_up.weight"));
        req(&mut out, format!("{p}.hc_attn_down_inject.weight"));
        req(&mut out, format!("{p}.hc_ffn_norm.weight"));
        req(&mut out, format!("{p}.hc_ffn_up.weight"));
        req(&mut out, format!("{p}.hc_ffn_down_inject.weight"));

        let full = il >= shape.n_layer || crate::bind::qwen4exp_layer_is_full_attention(shape, il);
        if full {
            req(&mut out, format!("{p}.attn_q.weight"));
            req(&mut out, format!("{p}.attn_k.weight"));
            req(&mut out, format!("{p}.attn_v.weight"));
            req(&mut out, format!("{p}.attn_output.weight"));
            req(&mut out, format!("{p}.attn_q_norm.weight"));
            req(&mut out, format!("{p}.attn_k_norm.weight"));
            req(&mut out, format!("{p}.indexer.q_proj.weight"));
            req(&mut out, format!("{p}.indexer.k_proj.weight"));
            req(&mut out, format!("{p}.indexer.q_norm.weight"));
            req(&mut out, format!("{p}.indexer.k_norm.weight"));
        } else {
            req(&mut out, format!("{p}.attn_qkv_gate.weight"));
            req(&mut out, format!("{p}.ssm_conv1d.weight"));
            req(&mut out, format!("{p}.ssm_dt.bias"));
            req(&mut out, format!("{p}.ssm_a"));
            req(&mut out, format!("{p}.ssm_beta_alpha.weight"));
            req(&mut out, format!("{p}.ssm_norm.weight"));
            req(&mut out, format!("{p}.ssm_out.weight"));
        }

        req(&mut out, format!("{p}.ffn_gate_inp.weight"));
        req(&mut out, format!("{p}.ffn_gate_inp_shexp.weight"));
        req(&mut out, format!("{p}.ffn_gate_exps.weight"));
        req(&mut out, format!("{p}.ffn_up_exps.weight"));
        req(&mut out, format!("{p}.ffn_down_exps.weight"));
        req(&mut out, format!("{p}.ffn_gate_shexp.weight"));
        req(&mut out, format!("{p}.ffn_up_shexp.weight"));
        req(&mut out, format!("{p}.ffn_down_shexp.weight"));

        if il == crate::qwen4_35b::PLE_LAYER_ZERO_BASED {
            req(&mut out, format!("{p}.ple_key.weight"));
            req(&mut out, format!("{p}.ple_value.weight"));
            req(&mut out, format!("{p}.ple_norm_key.weight"));
            req(&mut out, format!("{p}.ple_norm_query.weight"));
            req(&mut out, format!("{p}.ple_norm_conv.weight"));
            req(&mut out, format!("{p}.ple_conv1d.weight"));
        }

        if il == shape.n_layer {
            req(&mut out, format!("{p}.nextn.eh_proj.weight"));
            req(&mut out, format!("{p}.nextn.enorm.weight"));
            req(&mut out, format!("{p}.nextn.hnorm.weight"));
            req(&mut out, format!("{p}.nextn.hc_head_norm.weight"));
            req(&mut out, format!("{p}.nextn.hc_head_down.weight"));
            req(&mut out, format!("{p}.nextn.hc_head_up.weight"));
        }
    }
    out
}
