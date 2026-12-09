//! Qwen4-35B-A3B hVQ identification. Metadata only: the hVQ artifact keeps
//! the published `qwen4exp` architecture and geometry, and its variant word
//! plus the `vq-gguf` book map separate it from the Q4_K file.

use ds4_core::{identify_gguf, ModelFamily, Variant};
use std::fs;
use std::path::{Path, PathBuf};

enum Val<'a> {
    U32(u32),
    Str(&'a str),
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf(path: &Path, kvs: &[(&str, Val<'_>)]) {
    let mut buf = Vec::new();
    put_u32(&mut buf, 0x4655_4747);
    put_u32(&mut buf, 3);
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, val) in kvs {
        put_str(&mut buf, key);
        match val {
            Val::U32(v) => {
                put_u32(&mut buf, 4);
                put_u32(&mut buf, *v);
            }
            Val::Str(s) => {
                put_u32(&mut buf, 8);
                put_str(&mut buf, s);
            }
        }
    }
    while buf.len() < 32 {
        buf.push(0);
    }
    fs::write(path, buf).unwrap();
}

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("ds4-qwen4-hvq");
    fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// The book map `vq-gguf emit` writes: one id per stack and layer.
fn book_map(layers: u32) -> String {
    let mut map = serde_json::Map::new();
    let mut id = 0u32;
    for il in 0..layers {
        for stack in ["gate_up_proj", "down_proj"] {
            map.insert(
                id.to_string(),
                serde_json::Value::String(format!("model.layers.{il}.experts.{stack}.vq_codebook")),
            );
            id += 1;
        }
    }
    serde_json::Value::Object(map).to_string()
}

fn hvq_keys(map: &str) -> Vec<(&'static str, Val<'_>)> {
    vec![
        ("general.architecture", Val::Str("qwen4exp")),
        ("qwen4exp.block_count", Val::U32(41)),
        ("qwen4exp.expert_count", Val::U32(256)),
        ("qwen4exp.variant", Val::Str("qwen4-35b-a3b-hvq")),
        ("qwen4exp.format_version", Val::U32(3)),
        ("qwen4exp.recipe_id", Val::Str("qwen4-35b-a3b-hvq")),
        ("qwen4exp.codebooks", Val::Str(map)),
    ]
}

fn write_hvq(name: &str, keys: &[(&'static str, Val<'_>)]) -> PathBuf {
    let path = tmp(name);
    write_gguf(&path, keys);
    path
}

#[test]
fn plain_qwen4_is_untouched() {
    let path = tmp("plain.gguf");
    write_gguf(
        &path,
        &[
            ("general.architecture", Val::Str("qwen4exp")),
            ("qwen4exp.block_count", Val::U32(41)),
            ("qwen4exp.expert_count", Val::U32(256)),
        ],
    );
    let id = identify_gguf(&path).unwrap();
    assert_eq!(id.shape.variant, Variant::Qwen4_35B);
    assert_eq!(id.shape.family, ModelFamily::Qwen4);
}

#[test]
fn hvq_variant_word_selects_the_hvq_contract() {
    let map = book_map(41);
    let path = write_hvq("hvq.gguf", &hvq_keys(&map));
    let id = identify_gguf(&path).unwrap();
    assert_eq!(id.shape.variant, Variant::Qwen4_35B_Hvq);
    assert_eq!(id.shape.family, ModelFamily::Qwen4);
    assert_eq!(id.shape.name, "Qwen4-35B-A3B-hVQ");
    // The hVQ file is the same graph; only the routed experts differ.
    let plain = ds4_core::shape_for_variant(Variant::Qwen4_35B);
    let mut same = id.shape;
    same.name = plain.name;
    same.variant = plain.variant;
    assert_eq!(same, plain);
}

#[test]
fn hvq_rejects_a_wrong_container_version() {
    let map = book_map(41);
    let mut keys = hvq_keys(&map);
    for (key, val) in keys.iter_mut() {
        if *key == "qwen4exp.format_version" {
            *val = Val::U32(2);
        }
    }
    let path = write_hvq("hvq-v2.gguf", &keys);
    let err = identify_gguf(&path).unwrap_err();
    assert!(err.token().contains("format_version"), "{}", err.token());
}

#[test]
fn hvq_rejects_a_book_map_missing_a_stack() {
    let mut map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&book_map(41)).unwrap();
    map.remove("0");
    let map = serde_json::Value::Object(map).to_string();
    let path = write_hvq("hvq-short.gguf", &hvq_keys(&map));
    let err = identify_gguf(&path).unwrap_err();
    assert!(err.token().contains("codebooks"), "{}", err.token());
}

#[test]
fn hvq_accepts_the_separate_mtp_block_count() {
    // The split trunk is 40 blocks with 80 books; block 40 and its two
    // books live in the optional mtp part.
    let map = book_map(40);
    let mut keys = hvq_keys(&map);
    for (key, val) in keys.iter_mut() {
        if *key == "qwen4exp.block_count" {
            *val = Val::U32(40);
        }
    }
    let path = write_hvq("hvq-40.gguf", &keys);
    let id = identify_gguf(&path).unwrap();
    assert_eq!(id.shape.variant, Variant::Qwen4_35B_Hvq);
}
