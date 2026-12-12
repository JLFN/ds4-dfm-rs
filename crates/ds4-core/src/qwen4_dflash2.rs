//! The Qwen4 DFlash2 drafter (`--mtp`): RadixArk/Qwen4-35B-A3B-Dflash2.
//!
//! The drafter is a z-lab DFlash2 block model (five causal GQA layers over the
//! target's hidden taps, a grouped dynamic convolution per sub-layer, and the
//! candidate-selector lattice). It ships no token embedding and no output
//! head: both come from the target, so the file carries only the draft trunk.
//!
//! The native open binds the same names; this checks the whole contract first
//! - the source revision, every config value the graph hard-codes, each
//! tensor's type and dims - and refuses a pack whose hidden size or tap list
//! cannot feed the target it is paired with.

use std::path::Path;

use crate::gguf::GgufFile;
use crate::tensors::TensorInventory;

const SOURCE: &[u8] = b"RadixArk/Qwen4-35B-A3B-Dflash2";
/// model.safetensors of revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8.
const SOURCE_SHA256: &[u8] = b"50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d";
const F32: u32 = 0;
const Q8_0: u32 = 8;
const BF16: u32 = 30;
const HIDDEN: u64 = 2048;
const KV: u64 = 2 * 128;
const FF: u64 = 6144;
const DYN: u64 = 2 * 2 * (HIDDEN / 16);
const RANK: u64 = 256;
const VOCAB: u64 = 248320;
const LAYERS: u32 = 5;

/// Target layers whose block input feeds the drafter, in fc order.
pub const TAPS: [u32; 5] = [19, 23, 27, 31, 35];
/// Verification width: one anchor plus seven proposals.
pub const BLOCK: u32 = 8;

const U32S: [(&str, u32); 14] = [
    ("block_count", LAYERS),
    ("embedding_length", HIDDEN as u32),
    ("feed_forward_length", FF as u32),
    ("attention.head_count", 16),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 128),
    ("attention.sliding_window", 2048),
    ("vocab_size", VOCAB as u32),
    ("block_size", BLOCK),
    ("mask_token_id", 248_077),
    ("conv_kernel_size", 2),
    ("conv_group_size", 16),
    ("selector_rank", RANK as u32),
    ("selector_top_k", 16),
];

fn tensors() -> Vec<(String, u32, Vec<u64>)> {
    let mut out = vec![
        ("hidden_norm.weight".into(), F32, vec![HIDDEN]),
        ("norm.weight".into(), F32, vec![HIDDEN]),
        (
            "candidate_selector.hidden_projection.weight".into(),
            Q8_0,
            vec![HIDDEN, RANK],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            BF16,
            vec![RANK, VOCAB],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            BF16,
            vec![RANK, VOCAB],
        ),
    ];
    // One fc block per target tap, in target_layers order.
    out.extend((0..LAYERS).map(|k| (format!("fc.{k}.weight"), Q8_0, vec![HIDDEN, HIDDEN])));
    for il in 0..LAYERS {
        let layer: [(&str, u32, Vec<u64>); 15] = [
            ("input_layernorm.weight", F32, vec![HIDDEN]),
            ("post_attention_layernorm.weight", F32, vec![HIDDEN]),
            ("self_attn.q_proj.weight", Q8_0, vec![HIDDEN, HIDDEN]),
            ("self_attn.k_proj.weight", Q8_0, vec![HIDDEN, KV]),
            ("self_attn.v_proj.weight", Q8_0, vec![HIDDEN, KV]),
            ("self_attn.o_proj.weight", Q8_0, vec![HIDDEN, HIDDEN]),
            ("self_attn.q_norm.weight", F32, vec![128]),
            ("self_attn.k_norm.weight", F32, vec![128]),
            ("mlp.gate_proj.weight", Q8_0, vec![HIDDEN, FF]),
            ("mlp.up_proj.weight", Q8_0, vec![HIDDEN, FF]),
            ("mlp.down_proj.weight", Q8_0, vec![FF, HIDDEN]),
            (
                "attention_conv.kernel_projection.weight",
                Q8_0,
                vec![HIDDEN, DYN],
            ),
            ("attention_conv.base_kernel", F32, vec![HIDDEN, 2, 2]),
            ("mlp_conv.kernel_projection.weight", Q8_0, vec![HIDDEN, DYN]),
            ("mlp_conv.base_kernel", F32, vec![HIDDEN, 2, 2]),
        ];
        out.extend(
            layer
                .into_iter()
                .map(|(name, typ, dims)| (format!("layers.{il}.{name}"), typ, dims)),
        );
    }
    out
}

/// Validate the drafter as a standalone artifact.
pub fn inspect(path: &Path) -> Result<(), String> {
    inspect_for_target(path, HIDDEN, 48)
}

/// Validate the drafter against the target it will be attached to.
///
/// `target_hidden` is the target's embedding width and `target_layers` its
/// block count. A tap list that reaches past the target, or a pack whose
/// hidden width differs from the target's, silently shifts every tap read, so
/// both are refused at open.
pub fn inspect_for_target(
    path: &Path,
    target_hidden: u64,
    target_layers: u64,
) -> Result<(), String> {
    let g = GgufFile::open(path).map_err(|_| "DFlash2 file is not a GGUF".to_string())?;
    let string = |key: &str| g.get_string(key);
    if string("general.architecture") != Some(b"qwen4_dflash2".as_slice())
        || string("general.source.repo") != Some(SOURCE)
        || string("general.source.sha256") != Some(SOURCE_SHA256)
        || string("qwen4_dflash2.target_layers") != Some(b"19,23,27,31,35".as_slice())
    {
        return Err("DFlash2 file is not the Qwen4-35B drafter conversion".into());
    }
    for (key, want) in U32S {
        if g.get_u32(&format!("qwen4_dflash2.{key}")) != Some(want) {
            return Err(format!("DFlash2 config qwen4_dflash2.{key}"));
        }
    }
    if g.get_bool("qwen4_dflash2.attention.causal") != Some(true) {
        return Err("DFlash2 attention must be the causal block form".into());
    }
    if g.get_u32("qwen4_dflash2.target_hidden_size") != Some(HIDDEN as u32) {
        return Err("DFlash2 target hidden width".into());
    }
    let f32s = [
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("rope.freq_base", 1e7),
        ("output_multiplier", 1.0),
    ];
    for (key, want) in f32s {
        if g.get_f32_compat(&format!("qwen4_dflash2.{key}")) != Some(want) {
            return Err(format!("DFlash2 config qwen4_dflash2.{key}"));
        }
    }
    if target_hidden != HIDDEN {
        return Err(format!(
            "DFlash2 drafter is {HIDDEN}-wide; the target is {target_hidden}-wide"
        ));
    }
    if TAPS.iter().any(|&t| u64::from(t) >= target_layers) {
        return Err(format!(
            "DFlash2 taps reach past the target's {target_layers} blocks"
        ));
    }
    let inventory = TensorInventory::open(path).map_err(|_| "DFlash2 tensors".to_string())?;
    let want = tensors();
    if inventory.tensors.len() != want.len() {
        return Err("DFlash2 tensor count".into());
    }
    for (name, typ, dims) in &want {
        let Some(t) = inventory.tensors.iter().find(|t| &t.name == name) else {
            return Err(format!("DFlash2 missing {name}"));
        };
        if t.typ != *typ || t.ndim as usize != dims.len() || t.dim[..dims.len()] != dims[..] {
            return Err(format!("DFlash2 tensor {name}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn contract_covers_the_converter_output() {
        let want = super::tensors();
        // The HF checkpoint holds 81 tensors; the converter splits fc into one
        // block per tap, so the file carries 85.
        assert_eq!(want.len(), 85);
        let names: std::collections::HashSet<_> = want.iter().map(|(n, _, _)| n.as_str()).collect();
        assert_eq!(names.len(), want.len());
    }

    #[test]
    fn dynamic_conv_width_is_two_sides_of_kernel_groups() {
        // kernel_projection is 2 (prepare/finish) x kernel 2 x hidden/16 groups.
        assert_eq!(super::DYN, 512);
    }
}
