//! YoungAi `qwen4` bind catalog.
//!
//! The 975 names of `Qwen4-35B-A3B-1bit.gguf`, mirroring
//! `src/core/core_bind_qwen4.c:64-236`. The skeleton keeps the published
//! `blk.N.*` spelling; the routed experts are one `ffn_exps_vq.blob` per
//! block, and the MTP block lives under `mtp.0.*` rather than `blk.40.nextn`.

use crate::bind::{BindName, BindNeed};
use crate::bind::qwen4exp_layer_is_full_attention;
use crate::qwen4_35b_1bit::PLE_LAYER_ZERO_BASED;
use crate::shape::Shape;

fn req(out: &mut Vec<BindName>, name: impl Into<String>) {
    out.push(BindName {
        name: name.into(),
        need: BindNeed::Required,
    });
}

/// One trunk or MTP block. `is_full` selects the QSA block (q/k/v + indexer)
/// or the gated delta-net block (`attn_qkv` plus `attn_gate` and `ssm_*`),
/// exactly as `q4_bind_layer_block` dispatches.
fn block(out: &mut Vec<BindName>, p: &str, is_full: bool) {
    for hc in ["hc_attn", "hc_ffn"] {
        req(out, format!("{p}.{hc}_norm.weight"));
        req(out, format!("{p}.{hc}_down.weight"));
        req(out, format!("{p}.{hc}_up.weight"));
        req(out, format!("{p}.{hc}_inject.weight"));
    }

    if is_full {
        for t in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
            "indexer.q_norm.weight",
            "indexer.k_norm.weight",
        ] {
            req(out, format!("{p}.{t}"));
        }
    } else {
        for t in [
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_a",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_norm.weight",
            "ssm_out.weight",
        ] {
            req(out, format!("{p}.{t}"));
        }
    }

    for t in [
        "ffn_gate_inp.weight",
        "ffn_gate_inp_shexp.weight",
        "ffn_exps_vq.blob",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    ] {
        req(out, format!("{p}.{t}"));
    }
}

pub fn bind_names(shape: &Shape) -> Vec<BindName> {
    let mut out = Vec::new();
    req(&mut out, "token_embd.weight");
    req(&mut out, "output.weight");
    req(&mut out, "output_hc_norm.weight");
    req(&mut out, "output_hc_down.weight");
    req(&mut out, "output_hc_up.weight");
    req(&mut out, "ple.layer_multipliers");
    req(&mut out, "ple.ngram_heads_offsets");
    req(&mut out, "ple.ngram_heads_vocab_sizes");

    for il in 0..shape.n_layer {
        let p = format!("blk.{il}");
        block(&mut out, &p, qwen4exp_layer_is_full_attention(shape, il));
        if il == PLE_LAYER_ZERO_BASED {
            for t in [
                "ple.key_proj.weight",
                "ple.value_proj.weight",
                "ple.norm_key.weight",
                "ple.norm_query.weight",
                "ple.norm_conv.weight",
                "ple.conv1d.weight",
            ] {
                req(&mut out, format!("{p}.{t}"));
            }
        }
    }

    // MTP: seven top-level tensors plus one full block under `mtp.0`.
    for t in [
        "mtp.pre_fc_norm_embd.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.fc_embd.weight",
        "mtp.fc_hidden.weight",
        "mtp.out_hc_norm.weight",
        "mtp.out_hc_down.weight",
        "mtp.out_hc_up.weight",
    ] {
        req(&mut out, t);
    }
    block(&mut out, "mtp.0", true);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::SHAPE_QWEN4_35B_1BIT;

    #[test]
    fn the_catalog_is_the_published_975_names() {
        let names = bind_names(&SHAPE_QWEN4_35B_1BIT);
        assert_eq!(names.len(), 975);
        assert!(names.iter().any(|b| b.name == "blk.3.attn_q.weight"));
        assert!(names.iter().any(|b| b.name == "blk.0.attn_qkv.weight"));
        assert!(names.iter().any(|b| b.name == "blk.1.ple.key_proj.weight"));
        assert!(names.iter().any(|b| b.name == "mtp.0.ffn_exps_vq.blob"));
    }
}
