//! Qwen4-35B-A3B hVQ split release.
//!
//! `release.json` names the artifact's parts by role: the 40-block trunk,
//! the token table (a separate part because the checkpoint leaves it untied)
//! and the nextn block (block 40, a separate part because its codebook ids
//! restart at 0 and would collide with the trunk's in one file). The loader
//! combines the three into one tensor directory and one page-aligned shard
//! plan; native maps the shards into a single virtual range, so every tensor
//! still resolves as `model->map + abs_offset` and no weight is copied.
//!
//! The nextn part is required: the engine binds layer 40 unconditionally for
//! this variant, and the combined catalog is exactly the 41-block bind list.
//! An artifact without it is a different release contract, not this one.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path};

use serde_json::Value;

use super::{HVQ_FORMAT_VERSION, HVQ_RECIPE, HVQ_VARIANT};
use crate::gguf::{GgufError, GgufFile};
use crate::mapped::page_size;
use crate::tensors::{align_up, ShardPlan, TensorError, TensorInventory};

const RELEASE: &str = "release.json";
const FILES: &str = "files.json";
const FORMAT: &str = "qwen4-35b-a3b-hvq";
const ARCH: &str = "qwen4exp";
const SOURCE_MODEL: &str = "qwen4_moe";
const MAX_JSON: u64 = 16 << 20;
/// The split trunk's block count; the nextn block is its own part.
const TRUNK_BLOCKS: u32 = 40;

type Result<T> = std::result::Result<T, TensorError>;

fn fail(reason: &'static str) -> TensorError {
    TensorError::Qwen4Hvq(reason)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Trunk,
    Embedding,
    Mtp,
}

impl Role {
    fn parse(entry: &Value) -> Result<Self> {
        let (role, residency, required) = match text(entry, "role")? {
            "trunk" => (Self::Trunk, "resident", true),
            "embedding" => (Self::Embedding, "ssd-rows", true),
            "mtp" => (Self::Mtp, "resident-when-enabled", false),
            _ => return Err(fail("unknown part role")),
        };
        if text(entry, "residency")? != residency
            || entry.get("required").and_then(Value::as_bool) != Some(required)
        {
            return Err(fail("part residency/required"));
        }
        Ok(role)
    }

    fn metadata(self) -> &'static [u8] {
        match self {
            Self::Trunk => b"trunk",
            Self::Embedding => b"embedding",
            Self::Mtp => b"mtp",
        }
    }
}

fn json_bytes(path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).map_err(GgufError::Io)?;
    if bytes.len() as u64 > MAX_JSON {
        return Err(fail("oversized release metadata"));
    }
    Ok(bytes)
}

fn json(bytes: &[u8]) -> Result<Value> {
    serde_json::from_slice(bytes).map_err(|_| fail("invalid release JSON"))
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or(fail("missing release string"))
}

fn number(value: &Value, key: &str) -> Result<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or(fail("missing release integer"))
}

fn array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value]> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or(fail("missing release array"))
}

fn filename(name: &str) -> Result<()> {
    let mut parts = Path::new(name).components();
    if name.contains(['/', '\\'])
        || !matches!(parts.next(), Some(Component::Normal(_)))
        || parts.next().is_some()
    {
        return Err(fail("release path must be one filename"));
    }
    Ok(())
}

/// A directory whose `release.json` names this format. Reading the small
/// descriptor is the whole test; the parts are not touched.
pub fn is_release(root: &Path) -> bool {
    if !root.is_dir() {
        return false;
    }
    let Ok(bytes) = json_bytes(&root.join(RELEASE)) else {
        return false;
    };
    json(&bytes).is_ok_and(|v| v.get("format").and_then(Value::as_str) == Some(FORMAT))
}

struct Part {
    name: String,
    bytes: u64,
    tensors: u64,
}

/// The release descriptor, checked against the bytes on disk. Every part's
/// own GGUF repeats the release identity, so a renamed or mixed part fails
/// before it is mapped.
fn parts(root: &Path) -> Result<Vec<Part>> {
    let release = json(&json_bytes(&root.join(RELEASE))?)?;
    if text(&release, "format")? != FORMAT
        || text(&release, "variant")? != FORMAT
        || text(&release, "architecture")? != ARCH
        || text(&release, "entrypoint")? != RELEASE
        || text(&release, "source_model_type")? != SOURCE_MODEL
        || number(&release, "format_version")? != u64::from(HVQ_FORMAT_VERSION)
        || text(&release, "recipe_id")?.as_bytes() != HVQ_RECIPE
        || release.get("test_subset").and_then(Value::as_bool) != Some(false)
        || release.get("dry_run").and_then(Value::as_bool) != Some(false)
    {
        return Err(fail("release format/recipe/source model"));
    }

    // files.json is the release's own file index; its sizes and hashes must
    // agree with the part entries. The payload is not re-hashed here.
    let index = json(&json_bytes(&root.join(FILES))?)?;
    let mut listed = HashMap::new();
    for entry in array(&index, "files")? {
        let name = text(entry, "path")?;
        if listed.insert(name.to_owned(), entry.clone()).is_some() {
            return Err(fail("duplicate release file"));
        }
    }

    let mut names = HashSet::new();
    let mut trunk = None;
    let mut embedding = None;
    let mut mtp = None;
    let mut total = 0u64;
    let mut revision: Option<String> = None;
    for entry in array(&release, "parts")? {
        let name = text(entry, "path")?;
        filename(name)?;
        let role = Role::parse(entry)?;
        let bytes = number(entry, "bytes")?;
        let tensors = number(entry, "tensors")?;
        let source_revision = text(entry, "source_revision")?.to_owned();
        let listed = listed
            .get(name)
            .ok_or(fail("part missing from files.json"))?;
        if !name.ends_with(".gguf")
            || !names.insert(name.to_owned())
            || text(entry, "part_recipe_id")?.as_bytes() != HVQ_RECIPE
            || listed.get("sha256") != entry.get("sha256")
            || listed.get("bytes") != entry.get("bytes")
            || source_revision.is_empty()
            || revision.as_ref().is_some_and(|r| r != &source_revision)
        {
            return Err(fail("part identity/role"));
        }
        revision = Some(source_revision.clone());
        let path = root.join(name);
        let len = std::fs::metadata(&path).map_err(GgufError::Io)?.len();
        if len != bytes {
            return Err(fail("release file size mismatch"));
        }
        let g = GgufFile::open(&path)?;
        if g.get_string("qwen4exp.variant") != Some(HVQ_VARIANT)
            || g.get_u32("qwen4exp.format_version") != Some(HVQ_FORMAT_VERSION)
            || g.get_string("qwen4exp.recipe_id") != Some(HVQ_RECIPE)
            || g.get_string("qwen4exp.part_role") != Some(role.metadata())
            || g.get_string("qwen4exp.source_revision") != Some(source_revision.as_bytes())
            || g.get_u32("qwen4exp.block_count") != Some(TRUNK_BLOCKS)
            || g.n_tensors != tensors
        {
            return Err(fail("part identity/role"));
        }
        total = total.checked_add(tensors).ok_or(TensorError::Overflow)?;
        let part = Part {
            name: name.to_owned(),
            bytes,
            tensors,
        };
        match role {
            Role::Trunk => trunk = Some(part),
            Role::Embedding => embedding = Some(part),
            Role::Mtp => mtp = Some(part),
        }
    }
    // One trunk, one token table, one nextn block. The nextn part is required
    // by the engine's 41-block bind; an artifact without it is refused here
    // rather than failing on the first missing blk.40 tensor.
    let (trunk, embedding, mtp) = match (trunk, embedding, mtp) {
        (Some(t), Some(e), Some(m)) => (t, e, m),
        _ => return Err(fail("missing/duplicate release parts")),
    };
    if number(&release, "tensors")? != total {
        return Err(fail("release tensor total"));
    }
    // Trunk first: native reads the model metadata from shard 0.
    Ok(vec![trunk, mtp, embedding])
}

/// The trunk GGUF, the only part whose metadata names the model.
pub fn metadata(root: &Path) -> Result<GgufFile> {
    let parts = parts(root)?;
    Ok(GgufFile::open(&root.join(&parts[0].name))?)
}

/// The combined tensor directory over the release's parts. Tensor offsets are
/// biased by the page-aligned base of their part, exactly the range native
/// reserves and maps with MAP_FIXED.
pub fn open(root: &Path) -> Result<TensorInventory> {
    let parts = parts(root)?;
    let page = page_size();
    let mut result = TensorInventory {
        shards: Vec::new(),
        tensors: Vec::new(),
        data_pos: 0,
        alignment: 0,
        page,
    };
    let mut names = HashSet::new();
    let mut base = 0u64;
    for part in &parts {
        let path = root.join(&part.name);
        let g = GgufFile::open(&path)?;
        let mut inv = TensorInventory::from_file(&path, &g)?;
        if inv.shards.len() != 1 || inv.alignment == 0 {
            return Err(fail("part is not one aligned GGUF"));
        }
        if result.alignment == 0 {
            result.data_pos = inv.data_pos;
            result.alignment = inv.alignment;
        } else if inv.alignment != result.alignment {
            return Err(fail("part alignment mismatch"));
        }
        let shard = result.shards.len() as u32;
        for tensor in &mut inv.tensors {
            if !names.insert(tensor.name.clone()) {
                return Err(fail("duplicate tensor across parts"));
            }
            tensor.shard = shard;
            tensor.abs_offset = tensor
                .abs_offset
                .checked_add(base)
                .ok_or(TensorError::Overflow)?;
        }
        let size = std::fs::metadata(&path).map_err(GgufError::Io)?.len();
        if size != part.bytes {
            return Err(fail("release file size mismatch"));
        }
        result.tensors.extend(inv.tensors);
        result.shards.push(ShardPlan { path, size, base });
        base = base
            .checked_add(align_up(size, page))
            .ok_or(TensorError::Overflow)?;
    }
    let declared: u64 = parts.iter().map(|p| p.tensors).sum();
    if result.tensors.len() as u64 != declared {
        return Err(fail("release tensor total"));
    }
    Ok(result)
}

/// The release's identity: the trunk's shape, with the part count and the
/// combined tensor total reported instead of the trunk's own.
pub fn identify(root: &Path) -> std::result::Result<crate::Identified, crate::IdentifyError> {
    let parts = parts(root).map_err(|e| crate::IdentifyError::Artifact(e.token()))?;
    let g = GgufFile::open(&root.join(&parts[0].name)).map_err(crate::IdentifyError::Gguf)?;
    let mut id = crate::identify_file(&g)?;
    if id.shape.variant != crate::Variant::Qwen4_35B_Hvq {
        return Err(crate::IdentifyError::Artifact(
            "release trunk is not the hVQ variant".into(),
        ));
    }
    id.split_count = parts.len() as u32;
    id.n_tensors = parts.iter().map(|p| p.tensors).sum();
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn roles_carry_their_residency() {
        let trunk = json!({"role": "trunk", "residency": "resident", "required": true});
        let embedding = json!({"role": "embedding", "residency": "ssd-rows", "required": true});
        let mtp = json!({"role": "mtp", "residency": "resident-when-enabled", "required": false});
        assert_eq!(Role::parse(&trunk).unwrap(), Role::Trunk);
        assert_eq!(Role::parse(&embedding).unwrap(), Role::Embedding);
        assert_eq!(Role::parse(&mtp).unwrap(), Role::Mtp);
        let mut wrong = mtp;
        wrong["required"] = json!(true);
        assert!(Role::parse(&wrong).is_err());
    }

    #[test]
    fn paths_stay_inside_the_release() {
        assert!(filename("qwen4-trunk.gguf").is_ok());
        for bad in ["../x.gguf", "a/b.gguf", "a\\b.gguf", ""] {
            assert!(filename(bad).is_err(), "{bad}");
        }
    }
}
