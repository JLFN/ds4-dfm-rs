//! YoungAi Qwen4-35B-A3B 1-bit VQ artifact: `general.architecture = qwen4`.
//!
//! The reference is the `qianwen` branch of `fodelf/YoungAi`
//! (`/data/YoungAi-qianwen`, commit `a386e11`):
//!
//! - `src/core/core_validate_qwen4.c:46-88` — the metadata key set;
//! - `src/core/core_bind_qwen4.c:64-236` — the tensor catalog;
//! - `vq_fmt.h:1-7` and `cuda/qwen4_vq4.inc.cu:240-270` — the DQVL v4
//!   expert blob;
//! - `src/common/ds4_engram4.h` and `gguf-tools/quantize/qwen4_ple_pack.c`
//!   — the DSE4 v3 IQ4_NL PLE table.
//!
//! This variant is the same graph as `Qwen4_35B`, so only the artifact
//! contract (identification, bind, layout, expert decode) lives here.

pub mod bind;
pub mod layout;
pub mod metadata;

/// Recipe words the artifact publishes in `qwen4.recipe`
/// (`Qwen4-35B-A3B-1bit.gguf` header, verified 2026-12-11).
pub const ROUTED_RECIPE: &str = "routed=vq4_mix512_1024_perexp_f16_calib_ef";
pub const SKELETON_RECIPE: &str = "skeleton=q4_K";
pub const PLE_RECIPE: &str = "ple=iq4nl128";

/// `qwen4.ple.layer` is zero-based (`core_bind_qwen4.c:203`).
pub const PLE_LAYER_ZERO_BASED: u32 = 1;
/// `qwen4.ple.rows`: usable rows of the published table.
pub const PLE_ROWS: u64 = 160_003_584;
/// `qwen4.ple.conv_dilation` (`core_validate_qwen4.c:83`).
pub const PLE_CONV_DILATION: u32 = 3;
/// `qwen4.indexer.kv_head_count` (`core_validate_qwen4.c:74`).
pub const INDEXER_KV_HEAD_COUNT: u32 = 1;

/// The artifact's routed-expert blob is one DQVL container per block with
/// four values per codeword (`qwen4_to_gguf_vq4.inc.c:35`).
pub const VQ_DIM: u16 = 4;
