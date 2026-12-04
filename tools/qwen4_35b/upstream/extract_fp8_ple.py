#!/usr/bin/env python3
"""Copy the official Qwen FP8 PLE bytes and scale into aligned raw sidecars."""

import argparse
import copy
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path

SOURCE = {
    "repo": "Qwen/Qwen3.8-Flash-Next-FP8",
    "revision": "236dfdf285828023ca3bcd3f37366c58a3469b13",
}
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
PARTS = 128
ROWS = 2500012
DIM = 160
ALIGNMENT = 4096
CHUNK = 16 << 20


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def header(path):
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if size > 100 << 20:
            raise ValueError(f"oversized safetensors header: {path}")
        raw = handle.read(size)
    return json.loads(raw), size + 8


def tensor_location(model_dir, index, name, dtype, shape):
    filename = index[name]
    path = model_dir / filename
    tensors, start = header(path)
    item = tensors[name]
    if item["dtype"] != dtype or item["shape"] != shape:
        raise ValueError(f"unexpected tensor: {name}: {item}")
    begin, end = item["data_offsets"]
    expected = math.prod(shape) * {"BF16": 2, "F8_E4M3": 1, "I64": 8}[dtype]
    if end - begin != expected or start + end > path.stat().st_size:
        raise ValueError(f"invalid tensor extent: {name}")
    return path, start + begin, expected


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--source-files", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob("*.bin*")) or (args.output / "ple-manifest.json").exists():
        raise SystemExit("output already contains sidecars; refusing to overwrite")

    source_files = json.loads(args.source_files.read_text())
    if {k: source_files[k] for k in SOURCE} != SOURCE:
        raise ValueError("unexpected source revision")
    index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    expected_names = {PREFIX + f"shard_{i}.weight" for i in range(PARTS)} | {PREFIX + "weight_scale"}
    actual_names = {name for name in index if name.startswith(PREFIX)}
    if actual_names != expected_names:
        raise ValueError("source index does not contain exactly 128 PLE weights and one scale")
    required_files = {index[name] for name in expected_names}
    if {item["path"] for item in source_files["files"]} != required_files:
        raise ValueError("source file inventory does not match PLE tensors")

    started = time.monotonic()
    verified_sources = []
    for item in source_files["files"]:
        path = args.model_dir / item["path"]
        if path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
            raise ValueError(f"source checksum/size mismatch: {path}")
        verified_sources.append(item)
        print(f"verified source {path.name}", flush=True)

    # Reuse only the BF16 table's independently recorded hashing/topology fields.
    ref = json.loads(args.reference_manifest.read_text())
    if ref["padded_vocabulary_rows"] != PARTS * ROWS or ref["embedding_row_dimension"] != DIM:
        raise ValueError("reference PLE shape does not match source")
    keep = ["hash_reference", "heads_per_ngram", "layer_multipliers", "ngram_size",
            "number_of_ngram_heads", "number_of_ple_layers", "padded_vocabulary_rows",
            "padding_rows", "per_head_offsets", "per_head_vocabulary_sizes",
            "ple_checkpoint_layer_zero_based", "ple_embedding_dimension",
            "usable_vocabulary_rows"]
    result = {key: copy.deepcopy(ref[key]) for key in keep}
    result.update({
        "format_version": 2,
        "artifact_variant": "PLE-FP8",
        "artifact_scope": "PLE sidecar only; main GGUF weights are not included",
        "source": SOURCE,
        "byte_order": "little",
        "storage": "ssd_backed_bounded_page_cache",
        "storage_dtype": "FP8_E4M3FN",
        "source_safetensors_dtype": "F8_E4M3",
        "embedding_row_dimension": DIM,
        "row_stride_bytes": DIM,
        "alignment_bytes": ALIGNMENT,
        "logical_shard_count": PARTS,
        "physical_file_count": 4,
        "total_parameter_count": PARTS * ROWS * DIM,
        "total_payload_bytes": PARTS * ROWS * DIM,
        "conversion": "bitwise extraction; no requantization, dequantization, or rescaling",
        "physical_paths_relative_to": "directory containing ple-manifest.json",
        "hash_topology_reference": {
            "source": ref["source"],
            "manifest_sha256": sha256(args.reference_manifest),
        },
        "logical_parts": [],
        "physical_files": [],
    })

    config = json.loads((args.model_dir / "config.json").read_text())["text_config"]
    for key, expected in {"ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 2560,
                          "ple_layer_ids": [2], "split_ngram_parts": 128}.items():
        if config[key] != expected:
            raise ValueError(f"unexpected source config: {key}")
    controls = []
    for suffix, key, count in [
        ("layer_multipliers", "layer_multipliers", 3),
        ("ngram_heads_offsets", "per_head_offsets", 16),
        ("ngram_heads_vocab_sizes", "per_head_vocabulary_sizes", 16),
    ]:
        name = "model.language_model.layers.1.ple.ple_embedding." + suffix
        path, offset, size = tensor_location(args.model_dir, index, name, "I64", [count])
        with path.open("rb") as handle:
            handle.seek(offset)
            raw = handle.read(size)
        if list(struct.unpack(f"<{count}q", raw)) != result[key]:
            raise ValueError(f"FP8 source differs from BF16 hash topology: {name}")
        controls.append({"source_name": name, "source_shard": path.name,
                         "sha256": hashlib.sha256(raw).hexdigest(), "matches_reference": True})
    result["source_hash_controls"] = controls

    scale_name = PREFIX + "weight_scale"
    scale_path, scale_offset, scale_bytes = tensor_location(args.model_dir, index, scale_name, "BF16", [1])
    with scale_path.open("rb") as handle:
        handle.seek(scale_offset)
        scale = handle.read(scale_bytes)
    scale_value = struct.unpack("<f", b"\0\0" + scale)[0]
    if not math.isfinite(scale_value) or scale_value <= 0:
        raise ValueError("non-positive/non-finite PLE scale")
    scale_file = args.output / "ple-fp8-weight-scale.bf16.bin"
    with scale_file.open("xb") as handle:
        handle.write(scale)
    result["quantization"] = {
        "format": "E4M3FN",
        "scheme": "per_tensor",
        "scale_scope": "one scalar shared by all 128 logical parts",
        "scale": {
            "path": scale_file.name, "dtype": "BF16", "shape": [1],
            "file_bytes": scale_bytes, "sha256": sha256(scale_file),
            "value_float32": scale_value, "bits_hex": f"0x{int.from_bytes(scale, 'little'):04x}",
            "source_name": scale_name, "source_shard": scale_path.name,
            "source_absolute_offset": scale_offset,
        },
        "decode": "BF16(BF16(float8_e4m3fn(code)) * weight_scale_bf16)",
        "scale_is_inverse": False,
        "note": "The model's 128x128 block scales apply to linear weights, not this PLE embedding.",
    }

    for file_index in range(4):
        filename = f"ple-fp8-{file_index + 1:05d}-of-00004.bin"
        final = args.output / filename
        partial = final.with_suffix(".bin.partial")
        composite = hashlib.sha256()
        payload_bytes = 0
        with partial.open("xb") as output:
            for part in range(file_index * 32, (file_index + 1) * 32):
                name = PREFIX + f"shard_{part}.weight"
                source, offset, length = tensor_location(args.model_dir, index, name, "F8_E4M3", [ROWS, DIM])
                padding = -output.tell() % ALIGNMENT
                output.write(b"\0" * padding)
                composite.update(b"\0" * padding)
                destination_offset = output.tell()
                digest = hashlib.sha256()
                with source.open("rb") as handle:
                    handle.seek(offset)
                    remaining = length
                    while remaining:
                        data = handle.read(min(CHUNK, remaining))
                        if not data:
                            raise EOFError(source)
                        output.write(data)
                        composite.update(data)
                        digest.update(data)
                        remaining -= len(data)
                result["logical_parts"].append({
                    "logical_part": part, "global_row_start": part * ROWS,
                    "rows": ROWS, "embedding_row_dimension": DIM, "row_stride_bytes": DIM,
                    "physical_file": filename, "physical_file_index": file_index,
                    "file_offset": destination_offset, "payload_bytes": length,
                    "sha256": digest.hexdigest(), "source_name": name,
                    "source_shard": source.name, "source_absolute_offset": offset,
                })
                payload_bytes += length
                print(f"extracted PLE part {part + 1:03d}/128", flush=True)
            padding = -output.tell() % ALIGNMENT
            output.write(b"\0" * padding)
            composite.update(b"\0" * padding)
            size = output.tell()
            output.flush()
            os.fsync(output.fileno())
        actual_hash = sha256(partial)
        if actual_hash != composite.hexdigest():
            raise ValueError(f"sidecar reread checksum mismatch: {partial}")
        partial.rename(final)
        result["physical_files"].append({
            "index": file_index, "path": filename, "file_bytes": size,
            "payload_bytes": payload_bytes, "sha256": actual_hash, "verified_bytes": size,
        })
        print(f"verified sidecar {filename}", flush=True)

    result["total_file_bytes_including_alignment"] = sum(item["file_bytes"] for item in result["physical_files"])
    result["auxiliary_file_bytes"] = scale_bytes
    result["total_sidecar_bytes_including_scale"] = result["total_file_bytes_including_alignment"] + scale_bytes
    result["checksum_status"] = "verified_source_fp8_and_physical_files"
    manifest = args.output / "ple-manifest.json"
    write_json(manifest, result)
    sums = [f"{item['sha256']}  {item['path']}\n" for item in result["physical_files"]]
    sums += [f"{sha256(p)}  {p.name}\n" for p in [scale_file, manifest]]
    (args.output / "SHA256SUMS").write_text("".join(sums))
    write_json(args.output / "verify-extraction.json", {
        "ok": True, "source": SOURCE, "source_files_verified_against_hub_sha256": verified_sources,
        "logical_parts_checked": PARTS, "source_dtype": "F8_E4M3", "source_shape": [ROWS, DIM],
        "physical_files_reread": 4, "manifest_sha256": sha256(manifest),
        "scale_bytes_preserved": True, "requantized": False,
        "elapsed_seconds": time.monotonic() - started,
    })
    print(f"DONE: {result['total_sidecar_bytes_including_scale']} sidecar bytes", flush=True)


if __name__ == "__main__":
    main()
