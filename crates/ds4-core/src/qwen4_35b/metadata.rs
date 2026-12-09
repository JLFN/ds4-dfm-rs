//! Qwen4-35B-A3B GGUF metadata contract.
//!
//! The artifact declares `general.architecture = qwen4exp`, but it is not a
//! Qwen3.8 member: the block count (40 trunk, 41 embedded), expert count
//! (256), PLE row width (128), hyper-connection low rank (256) and linear
//! attention widths (16 key / 32 value heads) all differ. The checks below
//! read the values from `SHAPE_QWEN4_35B` and from the family constants, and
//! mirror llama.cpp b12992 `src/models/qwen4exp.cpp` plus
//! `src/llama-model-loader` array rules.

use crate::bind::qwen4exp_layer_is_full_attention;
use crate::gguf::{GgufError, GgufFile, GGUF_VALUE_BOOL, GGUF_VALUE_UINT64};
use crate::shape::Shape;
use crate::validate::{
    array_nonnegative_u32s, expect_bool, expect_f32, expect_u32, expect_u64, has_key, mismatch,
    missing, req_bool, req_f32, req_u32, req_u64c,
};
use crate::ValidateError;

pub fn validate_metadata(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    use crate::qwen4_35b::{HEADS_PER_NGRAM, NGRAM_SIZE, PLE_CONV_KERNEL, PLE_LAYER_ZERO_BASED};

    if shape.variant == crate::shape::Variant::Qwen4_35B_Hvq {
        validate_hvq(g, shape)?;
    }

    let trunk = shape.n_layer;
    let embedded = trunk + shape.n_nextn_predict;
    let blocks = req_u32(g, "qwen4exp.block_count")?;
    if blocks != trunk && blocks != embedded {
        return Err(mismatch("qwen4exp.block_count"));
    }

    let u32s = [
        (
            "embedding_length",
            "qwen4exp.embedding_length",
            shape.n_embd,
        ),
        (
            "attention.head_count",
            "qwen4exp.attention.head_count",
            shape.n_head,
        ),
        (
            "attention.head_count_kv",
            "qwen4exp.attention.head_count_kv",
            shape.n_head_kv,
        ),
        (
            "attention.key_length",
            "qwen4exp.attention.key_length",
            shape.n_head_dim,
        ),
        (
            "attention.value_length",
            "qwen4exp.attention.value_length",
            shape.n_value_dim,
        ),
        (
            "rope.dimension_count",
            "qwen4exp.rope.dimension_count",
            shape.n_rot,
        ),
        ("expert_count", "qwen4exp.expert_count", shape.n_expert),
        (
            "expert_used_count",
            "qwen4exp.expert_used_count",
            shape.n_expert_used,
        ),
        (
            "expert_feed_forward_length",
            "qwen4exp.expert_feed_forward_length",
            shape.n_ff_exp,
        ),
        (
            "expert_shared_feed_forward_length",
            "qwen4exp.expert_shared_feed_forward_length",
            shape.n_ff_shexp,
        ),
        (
            "nextn_predict_layers",
            "qwen4exp.nextn_predict_layers",
            shape.n_nextn_predict,
        ),
        (
            "full_attention_interval",
            "qwen4exp.full_attention_interval",
            shape.n_swa_period,
        ),
        (
            "attention.indexer.head_count",
            "qwen4exp.attention.indexer.head_count",
            shape.n_indexer_head,
        ),
        (
            "attention.indexer.key_length",
            "qwen4exp.attention.indexer.key_length",
            shape.n_indexer_head_dim,
        ),
        (
            "attention.indexer.top_k",
            "qwen4exp.attention.indexer.top_k",
            shape.n_indexer_top_k,
        ),
        (
            "hyper_connection.count",
            "qwen4exp.hyper_connection.count",
            shape.n_hc,
        ),
        (
            "hyper_connection.low_rank",
            "qwen4exp.hyper_connection.low_rank",
            shape.hc_lowrank,
        ),
        (
            "ssm.conv_kernel",
            "qwen4exp.ssm.conv_kernel",
            shape.n_ssm_conv,
        ),
        (
            "ssm.state_size",
            "qwen4exp.ssm.state_size",
            shape.n_kda_head_dim,
        ),
        (
            "ssm.group_count",
            "qwen4exp.ssm.group_count",
            shape.linear_key_head_count,
        ),
        (
            "ssm.time_step_rank",
            "qwen4exp.ssm.time_step_rank",
            shape.linear_value_head_count,
        ),
        (
            "ssm.inner_size",
            "qwen4exp.ssm.inner_size",
            shape.linear_value_head_count * shape.n_kda_head_dim,
        ),
        (
            "embedding_length_per_layer_input",
            "qwen4exp.embedding_length_per_layer_input",
            shape.ple_row_dim,
        ),
        ("ple.ngram_size", "qwen4exp.ple.ngram_size", NGRAM_SIZE),
        (
            "ple.heads_per_ngram",
            "qwen4exp.ple.heads_per_ngram",
            HEADS_PER_NGRAM,
        ),
        // No `ple.embedding_length`: the 35B GGUF drops it and llama.cpp
        // reads the PLE row width from `embedding_length_per_layer_input`.
        (
            "ple.conv_kernel",
            "qwen4exp.ple.conv_kernel",
            PLE_CONV_KERNEL,
        ),
    ];
    for (name, key, want) in u32s {
        expect_u32(name, req_u32(g, key)?, want)?;
    }

    expect_u64(
        "context_length",
        req_u64c(g, "qwen4exp.context_length")?,
        shape.rope_orig_ctx,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "qwen4exp.rope.freq_base")?,
        shape.rope_freq_base,
    )?;

    // The rotary sections cover the rotated half (partial_rotary_factor 0.25).
    // Qwen4's config states three sections ([11, 11, 10]); the older four-way
    // form is still accepted, so the length is read rather than pinned.
    let section_len = g
        .get_array("qwen4exp.rope.dimension_sections")
        .map(|a| a.len)
        .ok_or(ValidateError::TokenKey(
            "missing-array",
            "qwen4exp.rope.dimension_sections".into(),
        ))?;
    let sections = array_nonnegative_u32s(g, "qwen4exp.rope.dimension_sections", section_len)?;
    if sections.is_empty() || sections.iter().sum::<u32>() != shape.n_rot / 2 {
        return Err(mismatch("qwen4exp.rope.dimension_sections"));
    }

    // `recurrent_layers` is the inverse of `layer_types`: true is a linear
    // (gated delta-net) block. Trunk blocks follow the 3-then-1 schedule; an
    // embedded nextn block is full attention (config.json mtp.layer_types).
    let arr = g
        .get_array("qwen4exp.attention.recurrent_layers")
        .ok_or(ValidateError::TokenKey(
            "missing-array",
            "qwen4exp.attention.recurrent_layers".into(),
        ))?;
    // llama.cpp reads this array at `n_layer_all` (block_count) entries; when
    // absent it derives the same schedule plus a full-attention nextn block.
    if arr.typ != GGUF_VALUE_BOOL || arr.len != u64::from(blocks) {
        return Err(ValidateError::TokenKey(
            "array-shape",
            "qwen4exp.attention.recurrent_layers".into(),
        ));
    }
    for (il, recurrent) in g.array_bools(&arr)?.into_iter().enumerate() {
        let il = il as u32;
        let full = il >= trunk || qwen4exp_layer_is_full_attention(shape, il);
        if recurrent == full {
            return Err(ValidateError::TokenLayer("layer-type", il));
        }
    }

    if array_nonnegative_u32s(g, "qwen4exp.ple.layers", 1)? != [PLE_LAYER_ZERO_BASED] {
        return Err(mismatch("qwen4exp.ple.layers"));
    }
    // One 64-bit multiplier per n-gram order (qwen4exp.cpp:128).
    array_u64s(g, "qwen4exp.ple.layer_multipliers", u64::from(NGRAM_SIZE))?;

    // Per-ngram-head tables: one vocabulary per n-gram order above one, so
    // (ngram_size - 1) * heads_per_ngram heads; each starts where the
    // previous one ends (qwen4exp.cpp:116).
    let heads = u64::from((NGRAM_SIZE - 1) * HEADS_PER_NGRAM);
    let offsets = array_u64s(g, "qwen4exp.ple.head_offsets", heads)?;
    let sizes = array_u64s(g, "qwen4exp.ple.head_vocab_sizes", heads)?;
    if offsets.first() != Some(&0) {
        return Err(mismatch("qwen4exp.ple.head_offsets"));
    }
    let base = u64::from(shape.ngram_vocab_size_base);
    for i in 0..sizes.len() {
        if sizes[i] < base {
            return Err(mismatch("qwen4exp.ple.head_vocab_sizes"));
        }
        if let Some(next) = offsets.get(i + 1) {
            if *next != offsets[i] + sizes[i] {
                return Err(mismatch("qwen4exp.ple.head_offsets"));
            }
        }
    }

    // The 35B GGUF has no `qwen4exp.vocab_size`; the token table is the
    // vocabulary.
    let tokens = g
        .get_array("tokenizer.ggml.tokens")
        .ok_or_else(|| missing("tokenizer.ggml.tokens"))?;
    expect_u64(
        "tokenizer.ggml.tokens",
        tokens.len,
        u64::from(shape.n_vocab),
    )?;

    if has_key(g, "qwen4exp.mtp.present") {
        expect_bool("mtp.present", req_bool(g, "qwen4exp.mtp.present")?, true)?;
    }
    if has_key(g, "qwen4exp.vision.present") {
        expect_bool(
            "vision.present",
            req_bool(g, "qwen4exp.vision.present")?,
            true,
        )?;
        for (name, key, want) in [
            ("vision.block_count", "qwen4exp.vision.block_count", 27),
            (
                "vision.embedding_length",
                "qwen4exp.vision.embedding_length",
                1152,
            ),
            (
                "vision.feed_forward_length",
                "qwen4exp.vision.feed_forward_length",
                4304,
            ),
            ("vision.head_count", "qwen4exp.vision.head_count", 16),
            (
                "vision.output_embedding_length",
                "qwen4exp.vision.output_embedding_length",
                shape.n_embd,
            ),
            ("vision.patch_size", "qwen4exp.vision.patch_size", 16),
            (
                "vision.temporal_patch_size",
                "qwen4exp.vision.temporal_patch_size",
                2,
            ),
            (
                "vision.spatial_merge_size",
                "qwen4exp.vision.spatial_merge_size",
                2,
            ),
            (
                "vision.position_count",
                "qwen4exp.vision.position_count",
                2304,
            ),
        ] {
            expect_u32(name, req_u32(g, key)?, want)?;
        }
    }
    Ok(())
}

/// The hVQ metadata `vq-gguf emit` writes and a Route A patch copies beside
/// the published keys: the variant word, the container version, the recipe,
/// and the book map that links each GVQ1 header's id to its codebook tensor.
///
/// The map is the linkage the native binder resolves; the expert tensor names
/// are fixed by the layout, and one book per stack and layer is the contract
/// (gate and up share the `gate_up_proj` book because they read one input).
pub fn validate_hvq(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    use crate::qwen4_35b::{claims_hvq, hvq_book_name, HVQ_FORMAT_VERSION, HVQ_RECIPE};

    if !claims_hvq(g) {
        return Err(ValidateError::Token("qwen4exp.variant is not hVQ"));
    }
    if g.get_u32("qwen4exp.format_version") != Some(HVQ_FORMAT_VERSION) {
        return Err(ValidateError::Token("qwen4exp.format_version"));
    }
    if g.get_string("qwen4exp.recipe_id") != Some(HVQ_RECIPE) {
        return Err(ValidateError::Token("qwen4exp.recipe_id"));
    }
    let bytes = g
        .get_string("qwen4exp.codebooks")
        .ok_or(ValidateError::Token("qwen4exp.codebooks"))?;
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|_| ValidateError::Token("qwen4exp.codebooks json"))?;
    let map = value
        .as_object()
        .ok_or(ValidateError::Token("qwen4exp.codebooks object"))?;
    let blocks = g
        .get_u32("qwen4exp.block_count")
        .ok_or(ValidateError::Token("qwen4exp.block_count"))?;
    let layers = if blocks == shape.n_layer {
        /* Split release: the trunk carries blocks 0..n_layer-1 and the
         * optional MTP part carries block n_layer with its own two books. */
        shape.n_layer
    } else if blocks == shape.n_layer + shape.n_nextn_predict {
        shape.n_layer + shape.n_nextn_predict
    } else {
        return Err(mismatch("qwen4exp.block_count"));
    };
    let expect = 2 * layers as usize;
    if map.len() != expect {
        return Err(ValidateError::TokenKey(
            "qwen4exp.codebooks count",
            map.len().to_string(),
        ));
    }
    for (id, name) in map {
        id.parse::<u32>()
            .map_err(|_| ValidateError::TokenKey("qwen4exp.codebooks id", id.clone()))?;
        if name.as_str().map_or(true, |n| !n.ends_with(".vq_codebook")) {
            return Err(ValidateError::TokenKey(
                "qwen4exp.codebooks name",
                id.clone(),
            ));
        }
    }
    for il in 0..layers {
        for stack in ["gate_up_proj", "down_proj"] {
            let name = hvq_book_name(il, stack);
            if !map.values().any(|v| v.as_str() == Some(name.as_str())) {
                return Err(ValidateError::TokenKey("qwen4exp.codebooks missing", name));
            }
        }
    }
    Ok(())
}

/// UINT64 array reader. The PLE layer multipliers and the head tables are
/// 64-bit in the 35B GGUF although the 3.8 artifact stores the head tables as
/// 32-bit; `qwen4exp.cpp:128-130` reads all three as arrays.
fn array_u64s(g: &GgufFile, key: &'static str, len: u64) -> Result<Vec<u64>, ValidateError> {
    let arr = g
        .get_array(key)
        .ok_or(ValidateError::TokenKey("missing-array", key.into()))?;
    if arr.len != len || arr.typ != GGUF_VALUE_UINT64 {
        return Err(ValidateError::TokenKey("array-shape", key.into()));
    }
    let mut out = Vec::with_capacity(len as usize);
    let mut pos = arr.data_pos;
    for _ in 0..len {
        let bytes = g
            .as_bytes()
            .get(pos..pos + 8)
            .ok_or(ValidateError::Gguf(GgufError::Truncated))?;
        out.push(u64::from_le_bytes(bytes.try_into().unwrap()));
        pos += 8;
    }
    Ok(out)
}
