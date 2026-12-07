//! Qwen4-35B DFlash2 drafter contract. The file is the engine GGUF produced
//! by tools/qwen4_dflash2.py; point DS4_QWEN4_DFLASH at it.
use std::path::PathBuf;

fn drafter() -> PathBuf {
    PathBuf::from(std::env::var_os("DS4_QWEN4_DFLASH").expect("DS4_QWEN4_DFLASH"))
}

#[test]
fn shape_matches_the_public_checkpoint() {
    use ds4_core::{shape_for_variant, Variant};
    let s = shape_for_variant(Variant::Qwen4_35B);
    assert_eq!(s.family, ds4_core::ModelFamily::Qwen4);
    assert_eq!((s.n_layer, s.n_embd, s.n_vocab), (40, 2048, 248_320));
    // The drafter's taps are the block inputs of 19/23/27/31/35 of the 40
    // trunk blocks, below the embedded nextn block.
    assert_eq!(s.n_nextn_predict, 1);
}

#[test]
#[ignore = "requires the converted drafter in DS4_QWEN4_DFLASH; hashes the file, no GPU"]
fn converted_drafter_meets_the_contract() {
    ds4_core::inspect_qwen4_dflash2(&drafter(), 2048, 40).expect("drafter contract");
}

#[test]
#[ignore = "requires the converted drafter in DS4_QWEN4_DFLASH"]
fn a_wider_target_is_refused() {
    // Qwen3.8 is 2560 wide: the same pack would read every tap at the wrong
    // width, so the contract must refuse it.
    let err = ds4_core::inspect_qwen4_dflash2(&drafter(), 2560, 48).unwrap_err();
    assert!(err.message.contains("2560"), "{}", err.message);
}
