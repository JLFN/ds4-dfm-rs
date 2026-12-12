//! YoungAi `qwen4` tensor layout.
//!
//! Names, shapes and type classes are read from the published artifact's
//! tensor directory; the semantic reference is
//! `src/core/core_bind_qwen4.c:64-236`. `dim[0]` is the fastest axis, the
//! ggml `ne` order the repository's layout checker uses.

use crate::layout::{LayoutSpec, TypeClass};
use crate::bind::qwen4exp_layer_is_full_attention;
use crate::qwen4_35b_1bit::{INDEXER_KV_HEAD_COUNT, PLE_LAYER_ZERO_BASED};
use crate::shape::Shape;

/// `GGML_TYPE_I64`: the three PLE control tensors are 64-bit
/// (`core_bind_qwen4.c:177-190`).
const T_I64: u32 = 27;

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

fn row2(n0: u64, n1: u64) -> [u64; 8] {
    [n0, n1, 0, 0, 0, 0, 0, 0]
}

fn row1(n0: u64) -> [u64; 8] {
    [n0, 0, 0, 0, 0, 0, 0, 0]
}

fn block(out: &mut Vec<LayoutSpec>, shape: &Shape, p: &str, is_full: bool) {
    let e = u64::from(shape.n_embd);
    let hc_dim = e * u64::from(shape.n_hc);
    let hc_lr = u64::from(shape.hc_lowrank);
    let head_dim = u64::from(shape.n_head_dim);
    let kv_dim = u64::from(shape.n_head_kv) * head_dim;
    let q_dim = 2 * u64::from(shape.n_head) * head_dim;
    let out_dim = u64::from(shape.n_head) * head_dim;
    let idx_dim = u64::from(shape.n_indexer_head_dim);
    let idx_q_dim = u64::from(shape.n_indexer_head) * idx_dim;
    let idx_k_dim = u64::from(INDEXER_KV_HEAD_COUNT) * idx_dim;
    let key_dim = u64::from(shape.linear_key_head_count) * u64::from(shape.n_kda_head_dim);
    let value_dim = u64::from(shape.linear_value_head_count) * u64::from(shape.n_kda_head_dim);
    let conv_dim = 2 * key_dim + value_dim;
    let qkv_dim = 2 * key_dim + value_dim;
    let experts = u64::from(shape.n_expert);
    let ff = u64::from(shape.n_ff_exp);
    let shexp = u64::from(shape.n_ff_shexp);

    let matrix = TypeClass::Qwen4Matrix;
    let plain = TypeClass::Qwen4Plain;

    for hc in ["hc_attn", "hc_ffn"] {
        spec(out, format!("{p}.{hc}_norm.weight"), plain, 1, row1(hc_dim));
        spec(out, format!("{p}.{hc}_down.weight"), matrix, 2, row2(hc_dim, hc_lr));
        spec(out, format!("{p}.{hc}_up.weight"), matrix, 2, row2(hc_lr, hc_dim));
        spec(out, format!("{p}.{hc}_inject.weight"), plain, 2, row2(hc_dim, u64::from(shape.n_hc)));
    }

    if is_full {
        spec(out, format!("{p}.attn_q.weight"), matrix, 2, row2(e, q_dim));
        spec(out, format!("{p}.attn_k.weight"), matrix, 2, row2(e, kv_dim));
        spec(out, format!("{p}.attn_v.weight"), matrix, 2, row2(e, kv_dim));
        spec(out, format!("{p}.attn_output.weight"), matrix, 2, row2(out_dim, e));
        spec(out, format!("{p}.attn_q_norm.weight"), plain, 1, row1(head_dim));
        spec(out, format!("{p}.attn_k_norm.weight"), plain, 1, row1(head_dim));
        spec(out, format!("{p}.indexer.q_proj.weight"), matrix, 2, row2(e, idx_q_dim));
        spec(out, format!("{p}.indexer.k_proj.weight"), matrix, 2, row2(e, idx_k_dim));
        spec(out, format!("{p}.indexer.q_norm.weight"), plain, 1, row1(idx_dim));
        spec(out, format!("{p}.indexer.k_norm.weight"), plain, 1, row1(idx_dim));
    } else {
        // The linear block keeps the qkv stack and the z gate as two
        // matrices (`core_bind_qwen4.c:78-95`); the llama.cpp artifact
        // fuses them, this one does not.
        spec(out, format!("{p}.attn_qkv.weight"), matrix, 2, row2(e, qkv_dim));
        spec(out, format!("{p}.attn_gate.weight"), matrix, 2, row2(e, value_dim));
        spec(out, format!("{p}.ssm_conv1d.weight"), plain, 2, row2(u64::from(shape.n_ssm_conv), conv_dim));
        spec(out, format!("{p}.ssm_dt.bias"), plain, 1, row1(u64::from(shape.linear_value_head_count)));
        spec(out, format!("{p}.ssm_a"), plain, 1, row1(u64::from(shape.linear_value_head_count)));
        spec(out, format!("{p}.ssm_alpha.weight"), plain, 2, row2(e, u64::from(shape.linear_value_head_count)));
        spec(out, format!("{p}.ssm_beta.weight"), plain, 2, row2(e, u64::from(shape.linear_value_head_count)));
        spec(out, format!("{p}.ssm_norm.weight"), plain, 1, row1(u64::from(shape.n_kda_head_dim)));
        spec(out, format!("{p}.ssm_out.weight"), matrix, 2, row2(value_dim, e));
    }

    spec(out, format!("{p}.ffn_gate_inp.weight"), plain, 2, row2(e, experts));
    spec(out, format!("{p}.ffn_gate_inp_shexp.weight"), plain, 2, row2(e, 1));
    spec(out, format!("{p}.ffn_exps_vq.blob"), TypeClass::V41Blob, 1, row1(0));
    spec(out, format!("{p}.ffn_gate_shexp.weight"), matrix, 2, row2(e, shexp));
    spec(out, format!("{p}.ffn_up_shexp.weight"), matrix, 2, row2(e, shexp));
    spec(out, format!("{p}.ffn_down_shexp.weight"), matrix, 2, row2(shexp, e));
    let _ = ff;
}

fn ple(out: &mut Vec<LayoutSpec>, shape: &Shape, p: &str) {
    let e = u64::from(shape.n_embd);
    let hc_dim = e * u64::from(shape.n_hc);
    let matrix = TypeClass::Qwen4Matrix;
    let plain = TypeClass::Qwen4Plain;
    spec(out, format!("{p}.ple.key_proj.weight"), matrix, 2, row2(e, hc_dim));
    spec(out, format!("{p}.ple.value_proj.weight"), matrix, 2, row2(e, e));
    spec(out, format!("{p}.ple.norm_key.weight"), plain, 1, row1(hc_dim));
    spec(out, format!("{p}.ple.norm_query.weight"), plain, 1, row1(hc_dim));
    spec(out, format!("{p}.ple.norm_conv.weight"), plain, 1, row1(hc_dim));
    spec(out, format!("{p}.ple.conv1d.weight"), plain, 2, row2(4, hc_dim));
}

pub fn layouts(shape: &Shape) -> Vec<LayoutSpec> {
    let e = u64::from(shape.n_embd);
    let v = u64::from(shape.n_vocab);
    let hc_dim = e * u64::from(shape.n_hc);
    let hc_lr = u64::from(shape.hc_lowrank);
    let matrix = TypeClass::Qwen4Matrix;
    let plain = TypeClass::Qwen4Plain;

    let mut out = Vec::new();
    spec(&mut out, "token_embd.weight", matrix, 2, row2(e, v));
    spec(&mut out, "output.weight", matrix, 2, row2(e, v));
    spec(&mut out, "output_hc_norm.weight", plain, 1, row1(hc_dim));
    spec(&mut out, "output_hc_down.weight", matrix, 2, row2(hc_dim, hc_lr));
    spec(&mut out, "output_hc_up.weight", matrix, 2, row2(hc_lr, hc_dim));
    spec(&mut out, "ple.layer_multipliers", TypeClass::Exact(T_I64), 1, row1(3));
    spec(&mut out, "ple.ngram_heads_offsets", TypeClass::Exact(T_I64), 1, row1(16));
    spec(&mut out, "ple.ngram_heads_vocab_sizes", TypeClass::Exact(T_I64), 1, row1(16));

    for il in 0..shape.n_layer {
        let p = format!("blk.{il}");
        block(&mut out, shape, &p, qwen4exp_layer_is_full_attention(shape, il));
        if il == PLE_LAYER_ZERO_BASED {
            ple(&mut out, shape, &p);
        }
    }

    spec(&mut out, "mtp.pre_fc_norm_embd.weight", plain, 1, row1(e));
    spec(&mut out, "mtp.pre_fc_norm_hidden.weight", plain, 1, row1(hc_dim));
    spec(&mut out, "mtp.fc_embd.weight", matrix, 2, row2(e, e));
    spec(&mut out, "mtp.fc_hidden.weight", matrix, 2, row2(e, e));
    spec(&mut out, "mtp.out_hc_norm.weight", plain, 1, row1(hc_dim));
    spec(&mut out, "mtp.out_hc_down.weight", matrix, 2, row2(hc_dim, hc_lr));
    spec(&mut out, "mtp.out_hc_up.weight", matrix, 2, row2(hc_lr, hc_dim));
    block(&mut out, shape, "mtp.0", true);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::SHAPE_QWEN4_35B_1BIT;

    #[test]
    fn the_layout_is_the_published_975_tensors() {
        let specs = layouts(&SHAPE_QWEN4_35B_1BIT);
        assert_eq!(specs.len(), 975);
    }
}
