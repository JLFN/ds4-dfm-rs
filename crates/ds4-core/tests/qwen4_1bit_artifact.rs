//! Qwen4-35B-A3B 1-bit artifact identification.
//!
//! The published file is not committed; set `DS4_QWEN4_1BIT` to its path and
//! run with `--ignored`. Everything here is metadata-only, so the test runs
//! without a device or the native objects.

use ds4_core::{identify_file, GgufFile, Variant};

#[test]
#[ignore = "needs DS4_QWEN4_1BIT pointing at Qwen4-35B-A3B-1bit.gguf"]
fn identifies_and_validates_the_published_artifact() {
    let path = std::env::var("DS4_QWEN4_1BIT").expect("DS4_QWEN4_1BIT");
    let g = GgufFile::open(std::path::Path::new(&path)).expect("open");
    let id = identify_file(&g).expect("identify");
    assert_eq!(id.shape.variant, Variant::Qwen4_35B_1bit);
    assert_eq!(id.shape.family as u32, 25);
    assert_eq!(g.n_tensors, 975);
    assert_eq!(id.shape.n_layer, 40);
    assert_eq!(id.shape.n_expert, 256);
    ds4_core::validate_file(&g, &id.shape).expect("validate");
}
