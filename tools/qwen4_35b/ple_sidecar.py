#!/usr/bin/env python3
"""Plan and build the Qwen4-35B-A3B SSD PLE sidecar.

The 35B PLE table is 128 checkpoint shards of [1,250,028, 128] BF16. One
shard is one logical part; four physical files hold 32 parts each. Rows are
256 B, every part is padded to a 4096-byte boundary, and the aggregate is
40,960,917,504 payload bytes and 40,961,048,576 file bytes.

The hash controls (layer multipliers, per-head offsets and vocabulary sizes)
come from the checkpoint's I64 tensors, not from the 3.8 values. `--plan`
fetches only those three small tensors when the checkpoint is not local;
`--extract` needs the 128 shard tensors on disk and writes the four files.

Reference layout: the 3.8 sidecar plan under
reproduction/manifests/ssd-ple/ple-manifest.plan.json in
Baekpica/Qwen3.8-Flash-Next-Mixed-Quant-SSD-PLE-GGUF@f92da013.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

PARTS = 128
PARTS_PER_FILE = 32
FILES = 4
ROWS_PER_PART = 1_250_028
ROW_DIM = 128
ROW_BYTES = ROW_DIM * 2
PAGE = 4096
NGRAM = 3
HEADS_PER_NGRAM = 8
HEADS = 16
EMBED_DIM = 2048
VARIANT = "MQ-Q4K-SSD-PLE-BF16"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
SOURCE_REPO = "Qwen/Qwen4-35B-A3B"

I64_NAMES = {
    "multipliers": "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    "offsets": "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
    "sizes": "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
}


def align(value: int, unit: int = PAGE) -> int:
    return (value + unit - 1) // unit * unit


def http_range(shard: str, start: int, stop: int) -> bytes:
    url = f"https://huggingface.co/{SOURCE_REPO}/resolve/{REVISION}/{shard}"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return response.read()


def read_i64(headers: dict, model_dir: Path | None, key: str) -> list[int]:
    name = I64_NAMES[key]
    meta = headers[name]
    shard = meta["shard"]
    begin, end = meta["data_offsets"]
    local = model_dir / shard if model_dir else None
    if local and local.is_file():
        with local.open("rb") as handle:
            head = handle.read(8)
            header_len = struct.unpack("<Q", head)[0]
            handle.seek(8 + header_len + begin)
            payload = handle.read(end - begin)
    else:
        header_len = struct.unpack("<Q", http_range(shard, 0, 7))[0]
        payload = http_range(shard, 8 + header_len + begin, 8 + header_len + end - 1)
    if len(payload) != end - begin:
        raise SystemExit(f"{name}: short read {len(payload)} != {end - begin}")
    return list(struct.unpack(f"<{len(payload) // 8}q", payload))


def plan(model_dir: Path | None, headers: dict) -> dict:
    multipliers = read_i64(headers, model_dir, "multipliers")
    offsets = read_i64(headers, model_dir, "offsets")
    sizes = read_i64(headers, model_dir, "sizes")
    if len(multipliers) != NGRAM or len(offsets) != HEADS or len(sizes) != HEADS:
        raise SystemExit("PLE hash tensors have unexpected lengths")
    for i in range(1, HEADS):
        if offsets[i] != offsets[i - 1] + sizes[i - 1]:
            raise SystemExit(f"head {i} is not contiguous")
    usable = offsets[-1] + sizes[-1]
    padded = PARTS * ROWS_PER_PART
    if usable > padded:
        raise SystemExit(f"usable rows {usable} exceed the {padded} shard rows")

    part_payload = ROWS_PER_PART * ROW_BYTES
    part_stride = align(part_payload)
    file_payload = PARTS_PER_FILE * part_payload
    file_bytes = PARTS_PER_FILE * part_stride

    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    parts = []
    for part in range(PARTS):
        source = (f"model.language_model.layers.1.ple.ple_embedding."
                  f"ngram_embedding.shard_{part}.weight")
        parts.append({
            "logical_part": part,
            "global_row_start": part * ROWS_PER_PART,
            "rows": ROWS_PER_PART,
            "row_stride_bytes": ROW_BYTES,
            "embedding_row_dimension": ROW_DIM,
            "payload_bytes": part_payload,
            "physical_file_index": part // PARTS_PER_FILE,
            "physical_file": f"ple/ple-bf16-{part // PARTS_PER_FILE + 1:05d}-of-00004.bin",
            "file_offset": (part % PARTS_PER_FILE) * part_stride,
            "sha256": None,
            "source_name": source,
            "source_shard": index[source],
        })
    files = [{
        "index": i,
        "path": f"ple/ple-bf16-{i + 1:05d}-of-00004.bin",
        "payload_bytes": file_payload,
        "file_bytes": file_bytes,
        "sha256": None,
    } for i in range(FILES)]
    return {
        "schema_version": 1,
        "source": {"repo": SOURCE_REPO, "revision": REVISION},
        "artifact_variant": VARIANT,
        "format_version": 1,
        "storage": "ssd_backed_bounded_page_cache",
        "storage_dtype": "BF16",
        "byte_order": "little",
        "alignment_bytes": PAGE,
        "checksum_status": "pending_extraction",
        "row_stride_bytes": ROW_BYTES,
        "embedding_row_dimension": ROW_DIM,
        "ple_embedding_dimension": EMBED_DIM,
        "ngram_size": NGRAM,
        "heads_per_ngram": HEADS_PER_NGRAM,
        "number_of_ngram_heads": HEADS,
        "number_of_ple_layers": 1,
        "ple_checkpoint_layer_zero_based": 1,
        "logical_shard_count": PARTS,
        "physical_file_count": FILES,
        "layer_multipliers": multipliers,
        "per_head_offsets": offsets,
        "per_head_vocabulary_sizes": sizes,
        "usable_vocabulary_rows": usable,
        "padded_vocabulary_rows": padded,
        "padding_rows": padded - usable,
        "total_parameter_count": padded * ROW_DIM,
        "total_payload_bytes": PARTS * part_payload,
        "total_file_bytes_including_alignment": FILES * file_bytes,
        "hash_reference": {
            "implementation": "Qwen4-35B-A3B checkpoint I64 tensors",
            "semantics": "per-head splits of the ngram embedding; offsets and sizes are the checkpoint's I64 tensors",
        },
        "logical_parts": parts,
        "physical_files": files,
    }


def extract(model_dir: Path, doc: dict) -> None:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise SystemExit("extract needs safetensors (pip install safetensors)") from error
    import numpy as np
    import torch

    root = model_dir
    output = Path(doc["_out"])
    output.mkdir(parents=True, exist_ok=True)
    handles = {}
    for i, file in enumerate(doc["physical_files"]):
        path = output / Path(file["path"]).name
        if path.exists() and path.stat().st_size != file["file_bytes"]:
            raise SystemExit(f"{path}: wrong size")
        # Readable so the digest can be taken from the same handle.
        with path.open("w+b") as handle:
            for part in doc["logical_parts"]:
                if part["physical_file_index"] != i:
                    continue
                shard = part["source_shard"]
                if shard not in handles:
                    handles[shard] = safe_open(str(root / shard), framework="pt", device="cpu")
                tensor = handles[shard].get_tensor(part["source_name"])
                array = tensor.contiguous().view(ROWS_PER_PART, ROW_DIM)
                if array.dtype != torch.bfloat16:
                    raise SystemExit(f"{part['source_name']}: expected BF16")
                # numpy has no bfloat16; reinterpret the 16-bit elements.
                payload = array.view(torch.int16).numpy().view(np.uint16).tobytes(order="C")
                if len(payload) != part["payload_bytes"]:
                    raise SystemExit(f"{part['source_name']}: payload size mismatch")
                handle.write(payload)
                pad = part["payload_bytes"] % PAGE
                if pad:
                    handle.write(b"\0" * (PAGE - pad))
            handle.flush()
            handle.seek(0)
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(64 << 20), b""):
                digest.update(chunk)
        file["sha256"] = digest.hexdigest()
        print(f"{path.name} {file['file_bytes']} bytes sha256={file['sha256']}", flush=True)
    doc["checksum_status"] = "verified"
    del doc["_out"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--headers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    headers = json.loads(args.headers.read_text())
    doc = plan(args.model_dir, headers)
    if args.extract:
        doc["_out"] = str(args.out)
        extract(args.model_dir, doc)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "ple-manifest.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True) + "\n")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "ple-manifest.plan.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"parts={len(doc['logical_parts'])} files={len(doc['physical_files'])} "
          f"usable_rows={doc['usable_vocabulary_rows']} padded_rows={doc['padded_vocabulary_rows']}")
    print(f"payload={doc['total_payload_bytes']} file_bytes={doc['total_file_bytes_including_alignment']}")
    print(f"multipliers={doc['layer_multipliers']}")
    print(f"head_sizes={doc['per_head_vocabulary_sizes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
