//! YoungAi `qwen4` metadata contract.
//!
//! Every key below was read from the published artifact's own header on
//! 2026-12-11 and is cited to the reference reader
//! (`src/core/core_validate_qwen4.c:46-88`). The artifact is one file, so a
//! missing or different value means it is not this contract.

use crate::gguf::GgufFile;
use crate::bind::qwen4exp_layer_is_full_attention;
use crate::qwen4_35b_1bit::{
    INDEXER_KV_HEAD_COUNT, PLE_CONV_DILATION, PLE_LAYER_ZERO_BASED, PLE_RECIPE, PLE_ROWS,
    ROUTED_RECIPE, SKELETON_RECIPE,
};
use crate::shape::Shape;
use crate::validate::{expect_f32, expect_u32, expect_u64, missing, mismatch, req_f32, req_u32, req_u64c};
use crate::ValidateError;

fn u32s(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let e = shape.n_embd;
    let rows = [
        ("block_count", "qwen4.block_count", shape.n_layer),
        ("embedding_length", "qwen4.embedding_length", e),
        ("vocab_size", "qwen4.vocab_size", shape.n_vocab),
        ("attention.head_count", "qwen4.attention.head_count", shape.n_head),
        (
            "attention.head_count_kv",
            "qwen4.attention.head_count_kv",
            shape.n_head_kv,
        ),
        (
            "attention.key_length",
            "qwen4.attention.key_length",
            shape.n_head_dim,
        ),
        (
            "attention.value_length",
            "qwen4.attention.value_length",
            shape.n_value_dim,
        ),
        (
            "rope.dimension_count",
            "qwen4.rope.dimension_count",
            shape.n_rot,
        ),
        (
            "full_attention_interval",
            "qwen4.full_attention_interval",
            shape.n_swa_period,
        ),
        (
            "linear.key_head_count",
            "qwen4.linear.key_head_count",
            shape.linear_key_head_count,
        ),
        (
            "linear.value_head_count",
            "qwen4.linear.value_head_count",
            shape.linear_value_head_count,
        ),
        (
            "linear.head_dim",
            "qwen4.linear.head_dim",
            shape.n_kda_head_dim,
        ),
        (
            "linear.conv_kernel",
            "qwen4.linear.conv_kernel",
            shape.n_ssm_conv,
        ),
        ("expert_count", "qwen4.expert_count", shape.n_expert),
        (
            "expert_used_count",
            "qwen4.expert_used_count",
            shape.n_expert_used,
        ),
        (
            "expert_feed_forward_length",
            "qwen4.expert_feed_forward_length",
            shape.n_ff_exp,
        ),
        (
            "shared_expert_feed_forward_length",
            "qwen4.shared_expert_feed_forward_length",
            shape.n_ff_shexp,
        ),
        ("hc_count", "qwen4.hc_count", shape.n_hc),
        ("hc_lowrank", "qwen4.hc_lowrank", shape.hc_lowrank),
        (
            "indexer.head_count",
            "qwen4.indexer.head_count",
            shape.n_indexer_head,
        ),
        (
            "indexer.kv_head_count",
            "qwen4.indexer.kv_head_count",
            INDEXER_KV_HEAD_COUNT,
        ),
        (
            "indexer.head_dim",
            "qwen4.indexer.head_dim",
            shape.n_indexer_head_dim,
        ),
        (
            "indexer.budget",
            "qwen4.indexer.budget",
            shape.n_indexer_top_k,
        ),
        ("indexer.compress_ratio", "qwen4.indexer.compress_ratio", 4),
        ("ple.layer", "qwen4.ple.layer", PLE_LAYER_ZERO_BASED),
        ("ple.ngram_size", "qwen4.ple.ngram_size", 3),
        ("ple.heads_per_ngram", "qwen4.ple.heads_per_ngram", 8),
        ("ple.row_dim", "qwen4.ple.row_dim", shape.ple_row_dim),
        ("ple.conv_kernel", "qwen4.ple.conv_kernel", 4),
        (
            "ple.conv_dilation",
            "qwen4.ple.conv_dilation",
            PLE_CONV_DILATION,
        ),
        ("ple.eos_id", "qwen4.ple.eos_id", 248_044),
        ("mtp_layers", "qwen4.mtp_layers", shape.n_nextn_predict),
    ];
    for (name, key, want) in rows {
        expect_u32(name, req_u32(g, key)?, want)?;
    }
    Ok(())
}

pub fn validate(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    expect_u64(
        "context_length",
        req_u64c(g, "qwen4.context_length")?,
        shape.rope_orig_ctx,
    )?;
    expect_f32(
        "rms_norm_eps",
        req_f32(g, "qwen4.rms_norm_eps")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "qwen4.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_u64("ple.rows", req_u64c(g, "qwen4.ple.rows")?, PLE_ROWS)?;

    let want: [u32; 3] = [11, 11, 10];
    let got = crate::validate::array_nonnegative_u32s(g, "qwen4.rope.mrope_section", 3)?;
    if got != want {
        return Err(mismatch("qwen4.rope.mrope_section"));
    }
    if got.iter().sum::<u32>() != shape.n_rot / 2 {
        return Err(mismatch("qwen4.rope.mrope_section"));
    }

    // The recipe pins the expert encoding, the skeleton and the PLE packing.
    let recipe = g
        .get_string("qwen4.recipe")
        .ok_or_else(|| missing("qwen4.recipe"))?;
    let recipe = std::str::from_utf8(recipe).map_err(|_| mismatch("qwen4.recipe"))?;
    let words: Vec<&str> = recipe.split_ascii_whitespace().collect();
    for want in [ROUTED_RECIPE, SKELETON_RECIPE, PLE_RECIPE] {
        if !words.contains(&want) {
            return Err(crate::ValidateError::TokenKey(
                "recipe-word",
                want.to_string(),
            ));
        }
    }

    // Full-attention blocks follow every fourth block; the artifact has no
    // `recurrent_layers` array, the schedule is the shape's (and every
    // validate uses the same predicate as the layout).
    for il in 0..shape.n_layer {
        let _ = qwen4exp_layer_is_full_attention(shape, il);
    }

    u32s(g, shape)?;

    // The token table is the vocabulary.
    let tokens = g
        .get_array("tokenizer.ggml.tokens")
        .ok_or_else(|| missing("tokenizer.ggml.tokens"))?;
    expect_u64(
        "tokenizer.ggml.tokens",
        tokens.len,
        u64::from(shape.n_vocab),
    )?;
    if g.get_string("tokenizer.ggml.pre") != Some(b"qwen4") {
        return Err(crate::ValidateError::TokenKey(
            "tokenizer.ggml.pre",
            "qwen4".into(),
        ));
    }
    Ok(())
}
