//! Qwen4-35B-A3B dispatch for the `qwen4exp` architecture.
//!
//! One architecture string names two artifacts whose geometry differs on
//! every axis that matters: 48 vs 40 trunk blocks, 512 vs 256 experts,
//! 2560 vs 2048 hidden. The GGUF carries both discriminators in its header
//! (`qwen4exp.block_count`, `qwen4exp.expert_count`), so the route reads
//! them instead of pinning the 3.8 variant for the whole family.

use crate::gguf::GgufFile;
use crate::shape::{Variant, SHAPE_QWEN38_FLASH_NEXT, SHAPE_QWEN4_35B};

pub mod bind;
pub mod container;
pub mod layout;
pub mod metadata;
pub mod release;

/// Qwen/Qwen4-35B-A3B config.json: `ngram_size`, `heads_per_ngram`,
/// `ple_conv_kernel_size`, and `ple_layer_ids` [2] (one-based), which the
/// GGUF writes as the zero-based `qwen4exp.ple.layers` [1].
pub const NGRAM_SIZE: u32 = 3;
pub const HEADS_PER_NGRAM: u32 = 8;
pub const PLE_CONV_KERNEL: u32 = 4;
pub const PLE_LAYER_ZERO_BASED: u32 = 1;

/// The hVQ artifact's own words. The GGUF architecture stays `qwen4exp`; the
/// recipe writes these three keys beside it, and `vq-gguf emit` builds one
/// GVQ1 matrix per expert and projection against a per-stack E4M3 book. hVQ
/// is the only refit this family has: there is no separate VQ8 release.
pub const HVQ_VARIANT: &[u8] = b"qwen4-35b-a3b-hvq";
pub const HVQ_RECIPE: &[u8] = b"qwen4-35b-a3b-hvq";
pub const HVQ_FORMAT_VERSION: u32 = 3;

/// Whether the header claims the hVQ contract, before any field is trusted.
/// The variant word is the claim; a wrong format version or recipe is a
/// rejected artifact, not the plain Q4_K one.
pub fn claims_hvq(g: &GgufFile) -> bool {
    g.get_string("qwen4exp.variant") == Some(HVQ_VARIANT)
}

/// Names emitted by `vq-gguf emit` for one expert projection. The map in the
/// recipe rewrites the checkpoint's `model.language_model.layers.N.mlp.experts`
/// to `model.layers.N.experts`, so the VQ experts keep that spelling while
/// the untouched skeleton keeps the published `blk.N.*` names.
pub fn hvq_expert_name(il: u32, expert: u32, projection: &str) -> String {
    format!("model.layers.{il}.experts.{expert}.{projection}")
}

/// The book a stack's expert matrices link to. Gate and up share one book
/// because they read the same input and the checkpoint stores them fused.
pub fn hvq_book_name(il: u32, stack: &str) -> String {
    format!("model.layers.{il}.experts.{stack}.vq_codebook")
}

/// Pick the `qwen4exp` variant from the two GGUF header keys.
///
/// The 35B artifact exists in two block counts: the 3.8 recipe keeps the
/// nextn block in a separate `mtp.blk.0` namespace (40 blocks), while the
/// Unsloth GGUF embeds it as `blk.40.nextn` (41 blocks). Both are the same
/// trunk, so both are accepted.
pub fn select_variant(block_count: u32, expert_count: u32) -> Option<Variant> {
    let s38 = SHAPE_QWEN38_FLASH_NEXT;
    if block_count == s38.n_layer && expert_count == s38.n_expert {
        return Some(Variant::Qwen38FlashNext);
    }

    let s35 = SHAPE_QWEN4_35B;
    let embedded = s35.n_layer + s35.n_nextn_predict;
    if (block_count == s35.n_layer || block_count == embedded) && expert_count == s35.n_expert {
        return Some(Variant::Qwen4_35B);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::select_variant;
    use crate::shape::Variant;

    #[test]
    fn selects_the_3_8_artifact() {
        assert_eq!(select_variant(48, 512), Some(Variant::Qwen38FlashNext));
    }

    #[test]
    fn selects_the_35b_artifact_with_embedded_mtp() {
        // UD-IQ4_XS: block_count 41 (blk.40.nextn), 256 experts.
        assert_eq!(select_variant(41, 256), Some(Variant::Qwen4_35B));
    }

    #[test]
    fn selects_the_35b_artifact_with_separate_mtp() {
        // The 3.8 recipe's layout: 40 trunk blocks, mtp.blk.0 beside them.
        assert_eq!(select_variant(40, 256), Some(Variant::Qwen4_35B));
    }

    #[test]
    fn rejects_mixed_geometry() {
        assert_eq!(select_variant(48, 256), None);
        assert_eq!(select_variant(40, 512), None);
        assert_eq!(select_variant(41, 512), None);
        assert_eq!(select_variant(0, 0), None);
    }
}
