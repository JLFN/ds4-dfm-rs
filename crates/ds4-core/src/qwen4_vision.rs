//! Qwen4-35B vision tower sidecar (the mmproj GGUF).
//!
//! The released text GGUF carries no vision tensors.  The tower ships as a
//! llama.cpp-style mmproj: `v.patch_embd*`, 27 `v.blk.N.*` blocks, `v.post_ln`
//! and the `mm.0`/`mm.2` merger, in F16 with F32 norms.  Native binds that
//! layout through its own loader; this module only validates the sidecar
//! before the engine opens, so a wrong file fails in the host with a name
//! instead of inside the CUDA binder.

use std::path::{Path, PathBuf};

use crate::tensors::TensorInventory;
use crate::{Error, Result};

/// The sidecar name used by the release and the launchers.
pub const SIDECAR_FILE: &str = "mmproj-BF16.gguf";

const FN_F32: u32 = 0;
const FN_F16: u32 = 1;
const FN_BF16: u32 = 30;
/// Either matrix dtype: the mmproj export is F16, the official extraction BF16.
const FN_MATRIX: u32 = u32::MAX;

fn fail(path: &Path, what: &str) -> Error {
    Error {
        code: 1,
        message: format!("qwen4 vision sidecar {}: {what}", path.display()),
    }
}

/// `mmproj-F16.gguf` beside the model, then the common aliases.
pub fn discover(model: &Path) -> Option<PathBuf> {
    // A release directory holds its own mmproj; a single GGUF keeps it
    // beside the file.
    let dir = if model.is_dir() {
        model
    } else {
        model.parent()?
    };
    for name in [
        SIDECAR_FILE,
        "mmproj-F16.gguf",
        "mmproj.gguf",
        "mmproj-model-f16.gguf",
    ] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

pub fn probe(path: &Path) -> Result<()> {
    let inv = TensorInventory::open(path).map_err(|e| Error {
        code: 1,
        message: format!("qwen4 vision sidecar {}: {}", path.display(), e),
    })?;

    let require = |name: &str, typ: u32, dims: &[u64]| -> Result<()> {
        let Some(t) = inv.find(name) else {
            return Err(fail(path, &format!("missing tensor {name}")));
        };
        let ok = if typ == FN_MATRIX {
            t.typ == FN_F16 || t.typ == FN_BF16
        } else {
            t.typ == typ
        };
        if !ok {
            return Err(fail(
                path,
                &format!("{name} has type {} (want {typ})", t.typ),
            ));
        }
        let got = &t.dim[..t.ndim as usize];
        if got != dims {
            return Err(fail(path, &format!("{name} dims {got:?} != {dims:?}")));
        }
        Ok(())
    };

    // Patch embedding: the exporter splits the temporal pair into two
    // adjacent F16 tensors; native binds them as one 1536-row matrix.
    require("v.patch_embd.weight", FN_MATRIX, &[16, 16, 3, 1152])?;
    require("v.patch_embd.weight.1", FN_MATRIX, &[16, 16, 3, 1152])?;
    require("v.patch_embd.bias", FN_F32, &[1152])?;
    require("v.position_embd.weight", FN_F32, &[1152, 2304])?;

    for il in 0..27u32 {
        require(&format!("v.blk.{il}.ln1.weight"), FN_F32, &[1152])?;
        require(&format!("v.blk.{il}.ln1.bias"), FN_F32, &[1152])?;
        require(
            &format!("v.blk.{il}.attn_qkv.weight"),
            FN_MATRIX,
            &[1152, 3456],
        )?;
        require(&format!("v.blk.{il}.attn_qkv.bias"), FN_F32, &[3456])?;
        require(
            &format!("v.blk.{il}.attn_out.weight"),
            FN_MATRIX,
            &[1152, 1152],
        )?;
        require(&format!("v.blk.{il}.attn_out.bias"), FN_F32, &[1152])?;
        require(&format!("v.blk.{il}.ln2.weight"), FN_F32, &[1152])?;
        require(&format!("v.blk.{il}.ln2.bias"), FN_F32, &[1152])?;
        require(
            &format!("v.blk.{il}.ffn_up.weight"),
            FN_MATRIX,
            &[1152, 4304],
        )?;
        require(&format!("v.blk.{il}.ffn_up.bias"), FN_F32, &[4304])?;
        require(
            &format!("v.blk.{il}.ffn_down.weight"),
            FN_MATRIX,
            &[4304, 1152],
        )?;
        require(&format!("v.blk.{il}.ffn_down.bias"), FN_F32, &[1152])?;
    }

    require("v.post_ln.weight", FN_F32, &[1152])?;
    require("v.post_ln.bias", FN_F32, &[1152])?;
    require("mm.0.weight", FN_MATRIX, &[4608, 4608])?;
    require("mm.0.bias", FN_F32, &[4608])?;
    // The merger's output width is the language hidden size (2048 here).
    require("mm.2.weight", FN_MATRIX, &[4608, 2048])?;
    require("mm.2.bias", FN_F32, &[2048])?;

    Ok(())
}
