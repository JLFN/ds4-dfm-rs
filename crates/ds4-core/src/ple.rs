//! Qwen SSD-PLE sidecar selection and manifest validation. Native keeps the
//! bounded page cache (O_DIRECT pages, row leases released by CUDA stream
//! callbacks) and rechecks only read bounds (`ds4_ple_store_open_host`).
//! The checks mirror the deprecated C parser in ds4_ple.c, which C hosts
//! still use; a bad sidecar now fails before the weight map instead of
//! after it.
//!
//! ```text
//! DS4_QWEN_PLE_DIR set:  <dir>/ple-manifest.json
//! otherwise:             <gguf dir>/ple/ple-manifest.json
//! payload root:          V1 = that dir, V2 = the manifest's dir
//! ```

use std::ffi::CString;
use std::ops::RangeInclusive;
use std::path::{Component, Path, PathBuf};

use ds4_sys::{ds4_host_ple, ds4_host_ple_file, ds4_host_ple_part};
use serde::Deserialize;

use crate::Error;

const DIR_ENV: &str = "DS4_QWEN_PLE_DIR";
const CACHE_ENV: &str = "DS4_QWEN_PLE_CACHE_MB";
const WORKERS_ENV: &str = "DS4_QWEN_PLE_WORKERS";
const SELECTED_MANIFEST: &str = "ple-manifest.json";
const DEFAULT_MANIFEST: &str = "ple/ple-manifest.json";

const DEFAULT_CACHE_MB: u32 = 2048;
const MIN_CACHE_MB: u32 = 512;
/// The store clamps the slot count to the sidecar's own pages, so the ceiling
/// only bounds the byte count a request can name.
const MAX_CACHE_MB: u32 = 1048576;
const DEFAULT_WORKERS: u32 = 32;
const WORKER_RANGE: RangeInclusive<u32> = 1..=64;

const PAGE: u64 = 4096;
const MANIFEST_MAX_BYTES: u64 = 16 << 20;
const PATH_CAP: usize = 256;
// Qwen3.8-Flash-Next sidecar: 160 values per row.
const ROW_DIM: u64 = 160;
const BF16_STRIDE: u32 = 320;
const FP8_STRIDE: u32 = 160;
// Qwen4-35B-A3B sidecar: 128 values per row, 128 parts of 1,250,028 rows.
// Its hash controls come from the checkpoint's I64 tensors, so the manifest
// carries no implementation sha256 to pin; the controls below are the pin.
const QWEN4_ROW_DIM: u64 = 128;
const QWEN4_STRIDE: u32 = 256;
const QWEN4_ROWS_PER_PART: u64 = 1_250_028;
const QWEN4_USABLE_ROWS: u64 = 160_003_086;
const QWEN4_PADDED_ROWS: u64 = 160_003_584;
const QWEN4_FILE_BYTES: u64 = 40_961_048_576;
/// The FP8 twin of the same table: one byte per column. Every logical part is
/// padded to a 4096-byte boundary the way the published packages are, so the
/// file total is 128 aligned parts, not the raw payload.
const QWEN4_FP8_STRIDE: u32 = 128;
const QWEN4_FP8_PART_BYTES: u64 = 160_006_144;
const QWEN4_FP8_FILE_BYTES: u64 = 128 * QWEN4_FP8_PART_BYTES;
const NGRAM: u64 = 3;
const HEADS_PER_NGRAM: u64 = 8;
const HEADS: usize = 16;
const PARTS: usize = 128;
const FILES: usize = 4;
const USABLE_ROWS: u64 = 320_001_446;
const PADDED_ROWS: u64 = 320_001_536;
const BF16_FILE_BYTES: u64 = 102_400_786_432;
const FP8_FILE_BYTES: u64 = 51_200_393_216;
// Both artifacts share the Qwen vocabulary and 248,044 as EOS.
const VOCAB: u32 = 248_320;
const EOS: u32 = 248_044;
const HASH_IMPLEMENTATION_SHA256: &str =
    "77fec77d87f2a0eb23b95fa04276fb5779698a7c7f523cf5061e49c118bcc459";
const STORAGE: &str = "ssd_backed_bounded_page_cache";
const PATHS_RELATIVE_TO: &str = "directory containing ple-manifest.json";

/// V2 is the published official sidecar, not a generic FP8 table:
/// self-consistent but different controls would silently change rows.
const FP8_MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
const FP8_HEAD_VOCAB: [u64; HEADS] = [
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081,
    20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
];
const FP8_ROWS_PER_PART: u64 = 2_500_012;
const FP8_PARTS_PER_FILE: usize = 32;

/// Qwen4-35B-A3B split_ngram_parts=128 over ngram_vocab_size_base=10,000,000:
/// the checkpoint pads each head to an odd size and the multipliers are the
/// ones its I64 tensors publish.
const QWEN4_MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
const QWEN4_HEAD_VOCAB: [u64; HEADS] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

/// One published sidecar. A self-consistent manifest with different totals
/// would silently change the rows the model reads, so the release is chosen
/// by row width and every aggregate is pinned to its measured values.
#[derive(Clone, Copy, PartialEq)]
enum Release {
    Qwen38Bf16,
    Qwen38Fp8,
    Qwen4Bf16,
    Qwen4Fp8,
}

impl Release {
    fn select(version: u32, row_dim: u64) -> Result<Self, String> {
        match (version, row_dim) {
            (1, ROW_DIM) => Ok(Self::Qwen38Bf16),
            (2, ROW_DIM) => Ok(Self::Qwen38Fp8),
            (1, QWEN4_ROW_DIM) => Ok(Self::Qwen4Bf16),
            (2, QWEN4_ROW_DIM) => Ok(Self::Qwen4Fp8),
            _ => Err(format!(
                "embedding_row_dimension must be {ROW_DIM} or {QWEN4_ROW_DIM} for this format"
            )),
        }
    }

    fn variants(self) -> &'static [&'static str] {
        match self {
            Self::Qwen38Bf16 => &["MQ-Q5-SSD-PLE-BF16", "MQ-Q6-SSD-PLE-BF16"],
            Self::Qwen38Fp8 => &["PLE-FP8"],
            Self::Qwen4Bf16 => &["MQ-Q4K-SSD-PLE-BF16"],
            Self::Qwen4Fp8 => &["PLE-FP8"],
        }
    }

    fn dtype(self) -> &'static str {
        match self {
            Self::Qwen38Fp8 | Self::Qwen4Fp8 => "FP8_E4M3FN",
            _ => "BF16",
        }
    }

    fn stride(self) -> u32 {
        match self {
            Self::Qwen38Bf16 => BF16_STRIDE,
            Self::Qwen38Fp8 => FP8_STRIDE,
            Self::Qwen4Bf16 => QWEN4_STRIDE,
            Self::Qwen4Fp8 => QWEN4_FP8_STRIDE,
        }
    }

    fn usable_rows(self) -> u64 {
        match self {
            Self::Qwen4Bf16 | Self::Qwen4Fp8 => QWEN4_USABLE_ROWS,
            _ => USABLE_ROWS,
        }
    }

    fn padded_rows(self) -> u64 {
        match self {
            Self::Qwen4Bf16 | Self::Qwen4Fp8 => QWEN4_PADDED_ROWS,
            _ => PADDED_ROWS,
        }
    }

    fn file_bytes(self) -> u64 {
        match self {
            Self::Qwen38Bf16 => BF16_FILE_BYTES,
            Self::Qwen38Fp8 => FP8_FILE_BYTES,
            Self::Qwen4Bf16 => QWEN4_FILE_BYTES,
            Self::Qwen4Fp8 => QWEN4_FP8_FILE_BYTES,
        }
    }

    /// Multipliers and head vocabularies that fix the hashed rows. The 3.8
    /// BF16 sidecars are not pinned: their manifest is the published one.
    fn controls(self) -> Option<([u64; 3], [u64; HEADS])> {
        match self {
            Self::Qwen38Fp8 => Some((FP8_MULTIPLIERS, FP8_HEAD_VOCAB)),
            Self::Qwen4Bf16 | Self::Qwen4Fp8 => Some((QWEN4_MULTIPLIERS, QWEN4_HEAD_VOCAB)),
            Self::Qwen38Bf16 => None,
        }
    }

    /// Row count per logical part when the published layout is fixed.
    fn rows_per_part(self) -> Option<u64> {
        match self {
            Self::Qwen38Fp8 => Some(FP8_ROWS_PER_PART),
            Self::Qwen4Bf16 | Self::Qwen4Fp8 => Some(QWEN4_ROWS_PER_PART),
            Self::Qwen38Bf16 => None,
        }
    }
}

/// Borrowed `&str` fields reject escaped strings, as the C parser does;
/// serde rejects duplicate keys and skips unknown ones.
#[derive(Deserialize)]
struct Manifest<'a> {
    format_version: u32,
    artifact_variant: &'a str,
    byte_order: &'a str,
    storage: &'a str,
    storage_dtype: &'a str,
    alignment_bytes: u64,
    row_stride_bytes: u32,
    embedding_row_dimension: u64,
    ngram_size: u64,
    heads_per_ngram: u64,
    number_of_ngram_heads: u64,
    number_of_ple_layers: u64,
    logical_shard_count: u64,
    physical_file_count: u64,
    usable_vocabulary_rows: u64,
    padded_vocabulary_rows: u64,
    total_payload_bytes: u64,
    total_file_bytes_including_alignment: u64,
    layer_multipliers: [u64; 3],
    per_head_vocabulary_sizes: [u64; HEADS],
    per_head_offsets: [u64; HEADS],
    #[serde(borrow)]
    logical_parts: Vec<Part<'a>>,
    #[serde(borrow)]
    physical_files: Vec<File<'a>>,
    #[serde(borrow)]
    hash_reference: HashReference<'a>,
    #[serde(borrow)]
    quantization: Option<Quantization<'a>>,
    physical_paths_relative_to: Option<&'a str>,
}

#[derive(Deserialize)]
struct Part<'a> {
    logical_part: u32,
    physical_file_index: u32,
    physical_file: &'a str,
    global_row_start: u64,
    rows: u64,
    file_offset: u64,
    payload_bytes: u64,
    row_stride_bytes: u32,
    embedding_row_dimension: u64,
}

#[derive(Deserialize)]
struct File<'a> {
    index: u32,
    path: &'a str,
    file_bytes: u64,
    payload_bytes: u64,
}

#[derive(Deserialize)]
struct HashReference<'a> {
    /// Present on the published 3.8 sidecars; the 35B manifest pins the
    /// checkpoint's I64 controls instead.
    implementation_sha256: Option<&'a str>,
}

#[derive(Deserialize)]
struct Quantization<'a> {
    format: &'a str,
    scheme: &'a str,
    scale_is_inverse: bool,
    #[serde(borrow)]
    scale: Scale<'a>,
}

#[derive(Deserialize)]
struct Scale<'a> {
    dtype: &'a str,
    path: &'a str,
    file_bytes: u64,
    shape: [u64; 1],
    bits_hex: &'a str,
}

/// A validated sidecar and the cache policy, ready for native open.
pub(crate) struct Sidecar {
    root: CString,
    names: Vec<CString>,
    desc: ds4_host_ple,
}

impl Sidecar {
    /// Borrowed by native for one open; pointers live as long as `self`.
    pub(crate) fn ffi(&mut self) -> *const ds4_host_ple {
        self.desc.root = self.root.as_ptr();
        for (file, name) in self.desc.files.iter_mut().zip(&self.names) {
            file.name = name.as_ptr();
        }
        &self.desc
    }
}

fn fail(message: impl std::fmt::Display) -> Error {
    Error {
        code: 1,
        message: format!("Qwen PLE: {message}"),
    }
}

/// Resolves the sidecar beside `model_path` (or `DS4_QWEN_PLE_DIR`),
/// validates it and reads the cache policy, warning on ignored values.
pub(crate) fn resolve(model_path: &Path) -> Result<Sidecar, Error> {
    let selected = std::env::var_os(DIR_ENV).filter(|dir| !dir.is_empty());
    let (artifact_root, manifest_path) = match selected {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            let manifest = dir.join(SELECTED_MANIFEST);
            (dir, manifest)
        }
        None => {
            let dir = model_path
                .parent()
                .filter(|dir| !dir.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .to_path_buf();
            let manifest = dir.join(DEFAULT_MANIFEST);
            (dir, manifest)
        }
    };

    let (cache_mb, cache_warning) = cache_mb();
    let (workers, workers_warning) = env_u32(WORKERS_ENV, DEFAULT_WORKERS, WORKER_RANGE);
    for warning in [cache_warning, workers_warning].into_iter().flatten() {
        eprintln!("{warning}");
    }

    let text = read_manifest(&manifest_path)?;
    let manifest: Manifest = serde_json::from_slice(&text)
        .map_err(|e| fail(format!("{}: {e}", manifest_path.display())))?;
    check(&manifest).map_err(fail)?;

    // V1 payload paths belong to the artifact root; V2 paths to the
    // manifest directory, so one FP8 sidecar serves several models.
    let root = match manifest.format_version {
        2 => manifest_path
            .parent()
            .unwrap_or(Path::new("/"))
            .to_path_buf(),
        _ => artifact_root,
    };
    let scale_bits = match &manifest.quantization {
        Some(quant) => read_scale(&root, &quant.scale)?,
        None => 0,
    };
    for file in &manifest.physical_files {
        let path = root.join(file.path);
        let len = std::fs::metadata(&path)
            .map_err(|e| fail(format!("{}: {e}", path.display())))?
            .len();
        if len != file.file_bytes {
            return Err(fail(format!(
                "{} has {len} bytes, manifest says {}",
                path.display(),
                file.file_bytes
            )));
        }
    }

    let mut desc = ds4_host_ple {
        root: std::ptr::null(),
        version: manifest.format_version,
        row_stride: manifest.row_stride_bytes,
        usable_rows: manifest.usable_vocabulary_rows,
        padded_rows: manifest.padded_vocabulary_rows,
        vocab: VOCAB,
        eos: EOS,
        multipliers: manifest.layer_multipliers,
        head_vocab: manifest.per_head_vocabulary_sizes,
        head_offset: manifest.per_head_offsets,
        scale_bits: u32::from(scale_bits),
        workers,
        cache_bytes: u64::from(cache_mb) << 20,
        parts: [ds4_host_ple_part::default(); PARTS],
        files: [ds4_host_ple_file {
            name: std::ptr::null(),
            bytes: 0,
        }; FILES],
    };
    for (dst, part) in desc.parts.iter_mut().zip(&manifest.logical_parts) {
        *dst = ds4_host_ple_part {
            row_start: part.global_row_start,
            rows: part.rows,
            offset: part.file_offset,
            file: part.physical_file_index,
            reserved: 0,
        };
    }
    let mut names = Vec::with_capacity(FILES);
    for (dst, file) in desc.files.iter_mut().zip(&manifest.physical_files) {
        dst.bytes = file.file_bytes;
        names.push(CString::new(file.path).map_err(fail)?);
    }
    let root = CString::new(root.as_os_str().as_encoded_bytes()).map_err(fail)?;
    Ok(Sidecar { root, names, desc })
}

/// The published DSE4 v3 table: one IQ4_NL block of 128 values plus an f16
/// scale, 66 bytes per row, 32-byte header
/// (`/data/YoungAi-qianwen/src/common/ds4_engram4.h:21-40,166-170`).
const DSE4_HEADER: u64 = 32;
const DSE4_ROW_BYTES: u32 = 66;
const DSE4_HEAD_DIM: u32 = 128;
const DSE4_ROWS: u64 = 160_003_584;
const DSE4_FILE_BYTES: u64 = DSE4_HEADER + DSE4_ROWS * DSE4_ROW_BYTES as u64;
const DSE4_VERSION: u32 = 3;
const DSE4_SUFFIX: &str = "-ple-iq4nl128.engram4";

/// The YoungAi single-file PLE sidecar: validated from its own 32-byte header
/// instead of a manifest (`ds4_engram4_hdr`), and pinned to the published
/// totals. The hash controls are the artifact's I64 tensors, checked here
/// against the same values the BF16/FP8 releases pin.
pub(crate) fn resolve_dse4(model_path: &Path) -> Result<Sidecar, Error> {
    let (cache_mb, cache_warning) = cache_mb();
    let (workers, workers_warning) = env_u32(WORKERS_ENV, DEFAULT_WORKERS, WORKER_RANGE);
    for warning in [cache_warning, workers_warning].into_iter().flatten() {
        eprintln!("{warning}");
    }

    let root = match std::env::var_os(DIR_ENV).filter(|dir| !dir.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => model_path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf(),
    };
    let table = find_dse4(&root, model_path)?;
    let data = std::fs::read(&table).map_err(|e| fail(format!("{}: {e}", table.display())))?;
    if data.len() < DSE4_HEADER as usize || &data[..4] != b"DSE4" {
        return Err(fail(format!("{} is not a DSE4 table", table.display())));
    }
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let rows = u64::from_le_bytes(data[8..16].try_into().unwrap());
    let head_dim = u32::from_le_bytes(data[16..20].try_into().unwrap());
    if version != DSE4_VERSION
        || rows != DSE4_ROWS
        || head_dim != DSE4_HEAD_DIM
        || data.len() as u64 != DSE4_FILE_BYTES
    {
        return Err(fail(format!(
            "{} is not the published DSE4 v3 table (v{version}, {rows} rows, dim {head_dim})",
            table.display()
        )));
    }

    let name = table
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| fail("DSE4 table has no file name"))?;

    let mut desc = ds4_host_ple {
        root: std::ptr::null(),
        version: DSE4_VERSION,
        row_stride: DSE4_ROW_BYTES,
        usable_rows: DSE4_ROWS,
        padded_rows: DSE4_ROWS,
        vocab: VOCAB,
        eos: EOS,
        multipliers: QWEN4_MULTIPLIERS,
        head_vocab: QWEN4_HEAD_VOCAB,
        head_offset: DSE4_HEAD_OFFSETS,
        scale_bits: 0,
        workers,
        cache_bytes: u64::from(cache_mb) << 20,
        parts: [ds4_host_ple_part::default(); PARTS],
        files: [ds4_host_ple_file {
            name: std::ptr::null(),
            bytes: 0,
        }; FILES],
    };
    // One logical part: the rows are one contiguous table behind the header.
    desc.parts[0] = ds4_host_ple_part {
        row_start: 0,
        rows: DSE4_ROWS,
        offset: DSE4_HEADER,
        file: 0,
        reserved: 0,
    };
    desc.files[0].bytes = DSE4_FILE_BYTES;
    let root = CString::new(root.as_os_str().as_encoded_bytes()).map_err(fail)?;
    Ok(Sidecar {
        root,
        names: vec![CString::new(name).map_err(fail)?],
        desc,
    })
}

/// The table beside the model (or the only `*.engram4` in `DS4_QWEN_PLE_DIR`).
fn find_dse4(root: &Path, model_path: &Path) -> Result<PathBuf, Error> {
    let name = model_path
        .file_stem()
        .map(|stem| format!("{}{}", stem.to_string_lossy(), DSE4_SUFFIX))
        .unwrap_or_default();
    let direct = root.join(&name);
    if direct.is_file() {
        return Ok(direct);
    }
    let mut found = Vec::new();
    let entries = std::fs::read_dir(root)
        .map_err(|e| fail(format!("{}: {e}", root.display())))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("engram4") {
            found.push(path);
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(fail(format!(
            "no *{} table beside the model (looked in {})",
            DSE4_SUFFIX,
            root.display()
        ))),
        _ => Err(fail(format!(
            "several .engram4 tables in {}; name the one beside the model",
            root.display()
        ))),
    }
}

/// The published per-head offsets: contiguous cumulative sums of
/// [`QWEN4_HEAD_VOCAB`] (`ple.ngram_heads_offsets` in the artifact).
const DSE4_HEAD_OFFSETS: [u64; HEADS] = {
    let mut offsets = [0u64; HEADS];
    let mut i = 1;
    while i < HEADS {
        offsets[i] = offsets[i - 1] + QWEN4_HEAD_VOCAB[i - 1];
        i += 1;
    }
    offsets
};

/// `DS4_QWEN_PLE_CACHE_MB` as C hosts read it: every MiB figure from the
/// 512 MiB floor up, else 2048 with the warning to print. A value above the
/// sidecar's size is how a host asks for the whole table.
pub(crate) fn cache_mb() -> (u32, Option<String>) {
    env_u32(CACHE_ENV, DEFAULT_CACHE_MB, MIN_CACHE_MB..=MAX_CACHE_MB)
}

/// `strtoul`-compatible: leading blanks and `+` pass, anything else falls back.
fn env_u32(name: &str, default: u32, range: RangeInclusive<u32>) -> (u32, Option<String>) {
    let Some(raw) = std::env::var_os(name).filter(|v| !v.is_empty()) else {
        return (default, None);
    };
    let raw = raw.to_string_lossy();
    match raw.trim_start().parse::<u32>() {
        Ok(value) if range.contains(&value) => (value, None),
        _ => {
            let (lo, hi) = (range.start(), range.end());
            (
                default,
                Some(format!(
                    "ds4: ignoring invalid {name}='{raw}' (expected {lo}..{hi})"
                )),
            )
        }
    }
}

fn read_manifest(path: &Path) -> Result<Vec<u8>, Error> {
    let len = std::fs::metadata(path)
        .map_err(|e| fail(format!("{}: {e}", path.display())))?
        .len();
    if len == 0 || len > MANIFEST_MAX_BYTES {
        return Err(fail(format!("{} must hold 1..16 MiB", path.display())));
    }
    std::fs::read(path).map_err(|e| fail(format!("{}: {e}", path.display())))
}

/// V2: the manifest declares the shared BF16 scale and the 2-byte file must
/// carry exactly those bits. The bits are per artifact (Qwen3.8 uses 0x3951,
/// Qwen4 0x3ba8), so they are read, never assumed.
fn read_scale(root: &Path, scale: &Scale) -> Result<u16, Error> {
    let bits = scale
        .bits_hex
        .strip_prefix("0x")
        .filter(|hex| hex.len() == 4)
        .and_then(|hex| u16::from_str_radix(hex, 16).ok());
    let Some(bits) = bits else {
        return Err(fail("FP8 scale must declare 4 hex digits in bits_hex"));
    };
    if !safe_relative(scale.path) {
        return Err(fail("FP8 scale path must be relative"));
    }
    let path = root.join(scale.path);
    let data = std::fs::read(&path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    if data != bits.to_le_bytes() {
        return Err(fail("FP8 scale file does not match the manifest"));
    }
    Ok(bits)
}

fn safe_relative(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && path.len() < PATH_CAP
        && path
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

fn require(ok: bool, what: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(what.to_string())
    }
}

/// Every check of the C parser (ds4_ple.c manifest_parse and
/// manifest_validate_layout) except the JSON grammar, which serde owns.
fn check(m: &Manifest) -> Result<(), String> {
    let fp8 = m.format_version == 2;
    require(
        m.format_version == 1 || fp8,
        "format_version must be 1 or 2",
    )?;
    let release = Release::select(m.format_version, m.embedding_row_dimension)?;
    require(m.byte_order == "little", "byte_order must be little")?;
    require(m.storage == STORAGE, "unsupported storage")?;
    require(m.alignment_bytes == PAGE, "alignment_bytes must be 4096")?;
    require(
        m.ngram_size == NGRAM
            && m.heads_per_ngram == HEADS_PER_NGRAM
            && m.number_of_ngram_heads == HEADS as u64
            && m.number_of_ple_layers == 1
            && m.logical_shard_count == PARTS as u64
            && m.physical_file_count == FILES as u64,
        "unsupported n-gram topology",
    )?;
    match m.hash_reference.implementation_sha256 {
        Some(sha) => require(
            sha == HASH_IMPLEMENTATION_SHA256,
            "hash implementation differs from the reference",
        )?,
        // Only the 35B manifests may omit the source hash; their checkpoint
        // controls are pinned by `check_layout` instead, in either storage
        // dtype.
        None => require(
            matches!(release, Release::Qwen4Bf16 | Release::Qwen4Fp8),
            "hash implementation differs from the reference",
        )?,
    }
    require(
        m.quantization.is_some() == fp8 && m.physical_paths_relative_to.is_some() == fp8,
        "missing required top-level fields",
    )?;
    if let Some(relative) = m.physical_paths_relative_to {
        require(
            relative == PATHS_RELATIVE_TO,
            "physical_paths_relative_to is unsupported",
        )?;
    }
    require(
        release.variants().contains(&m.artifact_variant)
            && m.storage_dtype == release.dtype()
            && m.row_stride_bytes == release.stride(),
        "variant, dtype and row stride disagree",
    )?;
    if let Some(quant) = &m.quantization {
        let scale = &quant.scale;
        require(
            quant.format == "E4M3FN"
                && quant.scheme == "per_tensor"
                && !quant.scale_is_inverse
                && scale.dtype == "BF16"
                && scale.file_bytes == 2
                && scale.shape == [1],
            "unsupported FP8 quantization",
        )?;
    }
    check_hash(m)?;
    check_layout(m, release)
}

/// ds4_ple_hash_config_validate on the fixed Qwen vocabulary.
fn check_hash(m: &Manifest) -> Result<(), String> {
    let max_token = u64::from(VOCAB - 1);
    for &multiplier in &m.layer_multipliers {
        require(multiplier & 1 == 1, "multipliers must be positive and odd")?;
        require(
            multiplier <= i64::MAX as u64 / max_token,
            "multiplier can overflow int64",
        )?;
    }
    let mut next = 0u64;
    for (&size, &offset) in m.per_head_vocabulary_sizes.iter().zip(&m.per_head_offsets) {
        require(
            size != 0 && offset == next,
            "head vocabularies are not contiguous",
        )?;
        next = next
            .checked_add(size)
            .ok_or("head vocabulary sum overflows")?;
    }
    require(
        next == m.usable_vocabulary_rows,
        "head vocabularies do not match usable rows",
    )
}

fn check_layout(m: &Manifest, release: Release) -> Result<(), String> {
    let stride = u64::from(m.row_stride_bytes);
    require(
        m.usable_vocabulary_rows == release.usable_rows()
            && m.padded_vocabulary_rows == release.padded_rows()
            && m.total_payload_bytes == release.padded_rows() * stride
            && m.total_file_bytes_including_alignment == release.file_bytes(),
        "aggregate sizes do not match the storage reference",
    )?;
    require(
        m.logical_parts.len() == PARTS && m.physical_files.len() == FILES,
        "manifest must list 128 parts and 4 files",
    )?;

    let (mut rows, mut payload) = (0u64, 0u64);
    for (i, part) in m.logical_parts.iter().enumerate() {
        require(
            part.logical_part as usize == i
                && part.global_row_start == rows
                && part.rows != 0
                && (part.physical_file_index as usize) < FILES
                && part.file_offset % PAGE == 0
                && part.row_stride_bytes == m.row_stride_bytes
                && part.embedding_row_dimension == m.embedding_row_dimension
                && part.rows.checked_mul(stride) == Some(part.payload_bytes),
            &format!("logical part {i} is invalid"),
        )?;
        rows = rows.checked_add(part.rows).ok_or("part rows overflow")?;
        payload = payload
            .checked_add(part.payload_bytes)
            .ok_or("part payload overflows")?;
    }
    require(
        rows == m.padded_vocabulary_rows && payload == m.total_payload_bytes,
        "logical parts do not match manifest aggregates",
    )?;

    let (mut bytes, mut file_payload) = (0u64, 0u64);
    for (i, file) in m.physical_files.iter().enumerate() {
        require(
            file.index as usize == i
                && safe_relative(file.path)
                && file.file_bytes != 0
                && file.file_bytes % PAGE == 0,
            &format!("physical file {i} is invalid"),
        )?;
        bytes = bytes
            .checked_add(file.file_bytes)
            .ok_or("file bytes overflow")?;
        file_payload = file_payload
            .checked_add(file.payload_bytes)
            .ok_or("file payload overflows")?;
    }
    require(
        bytes == m.total_file_bytes_including_alignment && file_payload == m.total_payload_bytes,
        "physical files do not match manifest aggregates",
    )?;
    for (i, part) in m.logical_parts.iter().enumerate() {
        let file = &m.physical_files[part.physical_file_index as usize];
        require(
            part.physical_file == file.path
                && part.file_offset <= file.file_bytes
                && part.payload_bytes <= file.file_bytes - part.file_offset,
            &format!("logical part {i} exceeds its physical file"),
        )?;
    }

    let (Some(controls), Some(per_part)) = (release.controls(), release.rows_per_part()) else {
        return Ok(());
    };
    require(
        m.layer_multipliers == controls.0 && m.per_head_vocabulary_sizes == controls.1,
        "hash controls differ from the published reference",
    )?;
    let part_payload = per_part * stride;
    let aligned = part_payload.next_multiple_of(PAGE);
    for (i, part) in m.logical_parts.iter().enumerate() {
        require(
            part.rows == per_part
                && part.physical_file_index as usize == i / FP8_PARTS_PER_FILE
                && part.file_offset == (i % FP8_PARTS_PER_FILE) as u64 * aligned,
            &format!("part {i} differs from the published layout"),
        )?;
    }
    for (i, file) in m.physical_files.iter().enumerate() {
        require(
            file.file_bytes == FP8_PARTS_PER_FILE as u64 * aligned
                && file.payload_bytes == FP8_PARTS_PER_FILE as u64 * part_payload,
            &format!("file {i} differs from the published layout"),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A V2 manifest in the official layout, as `serde_json::Value`.
    fn fp8_manifest() -> serde_json::Value {
        let payload = FP8_ROWS_PER_PART * u64::from(FP8_STRIDE);
        let aligned = payload.next_multiple_of(PAGE);
        let name = |f: usize| format!("ple-fp8-0000{}-of-00004.bin", f + 1);
        let parts: Vec<_> = (0..PARTS)
            .map(|i| {
                serde_json::json!({
                    "logical_part": i, "physical_file_index": i / 32, "physical_file": name(i / 32),
                    "global_row_start": i as u64 * FP8_ROWS_PER_PART, "rows": FP8_ROWS_PER_PART,
                    "file_offset": (i % 32) as u64 * aligned, "payload_bytes": payload,
                    "row_stride_bytes": FP8_STRIDE, "embedding_row_dimension": 160, "sha256": "x"
                })
            })
            .collect();
        let files: Vec<_> = (0..FILES)
            .map(|i| serde_json::json!({"index": i, "path": name(i), "file_bytes": 32 * aligned, "payload_bytes": 32 * payload}))
            .collect();
        let mut offsets = Vec::new();
        let mut next = 0;
        for size in FP8_HEAD_VOCAB {
            offsets.push(next);
            next += size;
        }
        serde_json::json!({
            "format_version": 2, "artifact_variant": "PLE-FP8", "byte_order": "little",
            "storage": STORAGE, "storage_dtype": "FP8_E4M3FN", "alignment_bytes": 4096,
            "row_stride_bytes": 160, "embedding_row_dimension": 160, "ngram_size": 3,
            "heads_per_ngram": 8, "number_of_ngram_heads": 16, "number_of_ple_layers": 1,
            "logical_shard_count": 128, "physical_file_count": 4,
            "usable_vocabulary_rows": USABLE_ROWS, "padded_vocabulary_rows": PADDED_ROWS,
            "total_payload_bytes": PADDED_ROWS * 160, "total_file_bytes_including_alignment": FP8_FILE_BYTES,
            "layer_multipliers": FP8_MULTIPLIERS, "per_head_vocabulary_sizes": FP8_HEAD_VOCAB,
            "per_head_offsets": offsets, "logical_parts": parts, "physical_files": files,
            "hash_reference": {"implementation_sha256": HASH_IMPLEMENTATION_SHA256, "implementation": "x"},
            "quantization": {"format": "E4M3FN", "scheme": "per_tensor", "scale_is_inverse": false,
                "scale": {"dtype": "BF16", "path": "ple-fp8-weight-scale.bf16.bin", "file_bytes": 2,
                          "shape": [1], "bits_hex": "0x3951"}},
            "physical_paths_relative_to": PATHS_RELATIVE_TO, "unknown_key": {"nested": [1, 2]}
        })
    }

    fn checked(value: &serde_json::Value) -> Result<(), String> {
        let text = serde_json::to_vec(value).unwrap();
        let manifest: Manifest = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
        check(&manifest)
    }

    fn head_offsets(sizes: &[u64; HEADS]) -> Vec<u64> {
        let mut offsets = Vec::with_capacity(HEADS);
        let mut next = 0;
        for size in sizes {
            offsets.push(next);
            next += size;
        }
        offsets
    }

    /// 128 parts, 32 per file, each part padded to the page.
    fn sidecar_layout(
        rows: u64,
        stride: u64,
        dim: u64,
        name: &dyn Fn(usize) -> String,
    ) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
        let payload = rows * stride;
        let aligned = payload.next_multiple_of(PAGE);
        let parts = (0..PARTS)
            .map(|i| {
                serde_json::json!({
                    "logical_part": i, "physical_file_index": i / FP8_PARTS_PER_FILE,
                    "physical_file": name(i / FP8_PARTS_PER_FILE),
                    "global_row_start": i as u64 * rows, "rows": rows,
                    "file_offset": (i % FP8_PARTS_PER_FILE) as u64 * aligned,
                    "payload_bytes": payload, "row_stride_bytes": stride,
                    "embedding_row_dimension": dim, "sha256": "x"
                })
            })
            .collect();
        let files = (0..FILES)
            .map(|i| {
                serde_json::json!({
                    "index": i, "path": name(i),
                    "file_bytes": FP8_PARTS_PER_FILE as u64 * aligned,
                    "payload_bytes": FP8_PARTS_PER_FILE as u64 * payload
                })
            })
            .collect();
        (parts, files)
    }

    /// The 35B manifest as the sidecar tool writes it: no implementation
    /// sha256, checkpoint I64 controls pinned by the validator.
    fn qwen4_manifest() -> serde_json::Value {
        let name = |f: usize| format!("ple/ple-bf16-0000{}-of-00004.bin", f + 1);
        let stride = u64::from(QWEN4_STRIDE);
        let (parts, files) = sidecar_layout(QWEN4_ROWS_PER_PART, stride, QWEN4_ROW_DIM, &name);
        serde_json::json!({
            "format_version": 1, "artifact_variant": "MQ-Q4K-SSD-PLE-BF16",
            "byte_order": "little", "storage": STORAGE, "storage_dtype": "BF16",
            "alignment_bytes": 4096, "row_stride_bytes": QWEN4_STRIDE,
            "embedding_row_dimension": QWEN4_ROW_DIM, "ngram_size": 3,
            "heads_per_ngram": 8, "number_of_ngram_heads": 16, "number_of_ple_layers": 1,
            "logical_shard_count": 128, "physical_file_count": 4,
            "usable_vocabulary_rows": QWEN4_USABLE_ROWS,
            "padded_vocabulary_rows": QWEN4_PADDED_ROWS,
            "total_payload_bytes": QWEN4_PADDED_ROWS * stride,
            "total_file_bytes_including_alignment": QWEN4_FILE_BYTES,
            "layer_multipliers": QWEN4_MULTIPLIERS,
            "per_head_vocabulary_sizes": QWEN4_HEAD_VOCAB,
            "per_head_offsets": head_offsets(&QWEN4_HEAD_VOCAB),
            "logical_parts": parts, "physical_files": files,
            "hash_reference": {
                "implementation": "Qwen4-35B-A3B checkpoint I64 tensors",
                "semantics": "per-head splits of the ngram embedding"
            }
        })
    }

    /// The 3.8 BF16 manifest: aggregates pinned, controls and part layout
    /// left to the published file (the FP8 sibling is the pinned one).
    fn qwen38_bf16_manifest() -> serde_json::Value {
        let name = |f: usize| format!("ple/ple-bf16-0000{}-of-00004.bin", f + 1);
        let rows = PADDED_ROWS / PARTS as u64;
        let stride = u64::from(BF16_STRIDE);
        let (parts, files) = sidecar_layout(rows, stride, ROW_DIM, &name);
        let mut sizes = [20_000_090u64; HEADS];
        sizes[HEADS - 1] = USABLE_ROWS - (HEADS as u64 - 1) * sizes[0];
        serde_json::json!({
            "format_version": 1, "artifact_variant": "MQ-Q5-SSD-PLE-BF16",
            "byte_order": "little", "storage": STORAGE, "storage_dtype": "BF16",
            "alignment_bytes": 4096, "row_stride_bytes": BF16_STRIDE,
            "embedding_row_dimension": ROW_DIM, "ngram_size": 3,
            "heads_per_ngram": 8, "number_of_ngram_heads": 16, "number_of_ple_layers": 1,
            "logical_shard_count": 128, "physical_file_count": 4,
            "usable_vocabulary_rows": USABLE_ROWS,
            "padded_vocabulary_rows": PADDED_ROWS,
            "total_payload_bytes": PADDED_ROWS * stride,
            "total_file_bytes_including_alignment": BF16_FILE_BYTES,
            "layer_multipliers": QWEN4_MULTIPLIERS,
            "per_head_vocabulary_sizes": sizes,
            "per_head_offsets": head_offsets(&sizes),
            "logical_parts": parts, "physical_files": files,
            "hash_reference": {"implementation_sha256": HASH_IMPLEMENTATION_SHA256}
        })
    }

    #[test]
    fn qwen4_bf16_layout_passes() {
        checked(&qwen4_manifest()).unwrap();
    }

    #[test]
    fn qwen38_bf16_layout_passes() {
        checked(&qwen38_bf16_manifest()).unwrap();
    }

    #[test]
    fn qwen4_mutations_fail() {
        type Mutate = fn(&mut serde_json::Value);
        let cases: [(&str, Mutate); 8] = [
            ("variant", |m| {
                m["artifact_variant"] = "MQ-Q5-SSD-PLE-BF16".into()
            }),
            ("row dim", |m| m["embedding_row_dimension"] = 160.into()),
            ("fp8 stride", |m| m["row_stride_bytes"] = 128.into()),
            ("usable rows", |m| {
                m["usable_vocabulary_rows"] = (QWEN4_USABLE_ROWS - 1).into()
            }),
            ("part rows", |m| {
                m["logical_parts"][3]["rows"] = 1_250_027u64.into()
            }),
            ("part offset", |m| {
                m["logical_parts"][33]["file_offset"] = 4096.into()
            }),
            ("multiplier", |m| {
                m["layer_multipliers"][2] = 8_052_911_324_073u64.into()
            }),
            ("head vocab", |m| {
                m["per_head_vocabulary_sizes"][0] = 10_000_021u64.into()
            }),
        ];
        for (name, mutate) in cases {
            let mut m = qwen4_manifest();
            mutate(&mut m);
            assert!(checked(&m).is_err(), "{name} passed");
        }
    }

    #[test]
    fn official_fp8_layout_passes() {
        checked(&fp8_manifest()).unwrap();
    }

    #[test]
    fn mutations_fail() {
        type Mutate = fn(&mut serde_json::Value);
        let cases: [(&str, Mutate); 10] = [
            ("version", |m| m["format_version"] = 3.into()),
            ("v1 with quantization", |m| m["format_version"] = 1.into()),
            ("missing paths key", |m| {
                m.as_object_mut()
                    .unwrap()
                    .remove("physical_paths_relative_to");
            }),
            ("stride", |m| m["row_stride_bytes"] = 320.into()),
            ("hash sha", |m| {
                m["hash_reference"]["implementation_sha256"] = "00".into()
            }),
            ("multiplier", |m| {
                m["layer_multipliers"][0] = 23_703_573_157_771u64.into()
            }),
            ("part offset", |m| {
                m["logical_parts"][5]["file_offset"] = 4096.into()
            }),
            ("part file name", |m| {
                m["logical_parts"][0]["physical_file"] = "other.bin".into()
            }),
            ("unsafe path", |m| {
                m["physical_files"][0]["path"] = "../x.bin".into()
            }),
            ("scale inverse", |m| {
                m["quantization"]["scale_is_inverse"] = true.into()
            }),
        ];
        for (name, mutate) in cases {
            let mut m = fp8_manifest();
            mutate(&mut m);
            assert!(checked(&m).is_err(), "{name} passed");
        }
    }

    #[test]
    fn grammar_matches_c() {
        let text = serde_json::to_string(&fp8_manifest()).unwrap();
        // Required strings may not carry escapes.
        let escaped = text.replace("\"PLE-FP8\"", "\"PLE\\u002dFP8\"");
        assert!(serde_json::from_str::<Manifest>(&escaped).is_err());
        // Duplicate required keys are rejected.
        let duplicate = text.replacen("{", "{\"format_version\":2,", 1);
        assert!(serde_json::from_str::<Manifest>(&duplicate).is_err());
        // Integers only.
        let float = text.replace("\"alignment_bytes\":4096", "\"alignment_bytes\":4096.0");
        assert!(serde_json::from_str::<Manifest>(&float).is_err());
    }

    #[test]
    fn env_values_parse_like_strtoul() {
        assert_eq!(env_u32("DS4_PLE_TEST_UNSET_VAR", 32, 1..=64), (32, None));
        assert!(safe_relative("ple/ple-bf16-00001-of-00004.bin"));
        assert!(!safe_relative("./x") && !safe_relative("a//b") && !safe_relative("/abs"));
    }

    /// The published sidecar on this host, when present.
    #[test]
    #[ignore]
    fn real_fp8_manifest() {
        let dir = std::env::var("DS4_TEST_PLE_DIR").expect("DS4_TEST_PLE_DIR");
        let text = read_manifest(&Path::new(&dir).join(SELECTED_MANIFEST)).unwrap();
        let manifest: Manifest = serde_json::from_slice(&text).unwrap();
        check(&manifest).unwrap();
        let start = std::time::Instant::now();
        for _ in 0..50 {
            let manifest: Manifest = serde_json::from_slice(&text).unwrap();
            check(&manifest).unwrap();
        }
        eprintln!("parse+check: {:?} per manifest", start.elapsed() / 50);
    }

    /// The extracted 35B sidecar on this host, when present.
    #[test]
    #[ignore]
    fn real_qwen4_manifest() {
        let dir = std::env::var("DS4_TEST_PLE_35B_DIR").expect("DS4_TEST_PLE_35B_DIR");
        let text = read_manifest(&Path::new(&dir).join(DEFAULT_MANIFEST)).unwrap();
        let manifest: Manifest = serde_json::from_slice(&text).unwrap();
        check(&manifest).unwrap();
        assert_eq!(manifest.embedding_row_dimension, QWEN4_ROW_DIM);
        assert_eq!(manifest.usable_vocabulary_rows, QWEN4_USABLE_ROWS);
        assert_eq!(manifest.row_stride_bytes, QWEN4_STRIDE);
    }
}
