#!/usr/bin/env python3
"""Convert the pinned Qwen3.8-Flash-Next checkpoint to audited GGUF shards.

BF16 is a bit-exact physical reshape of the source BF16 payload. Q8_0 is the
public calibration/reference artifact. The audited ds4 C block writers provide
Q2_K/Q4_K/Q5_K/Q6_K and imatrix-weighted IQ2_XXS payloads; unsupported quant types are
never silently approximated by this Python converter.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


SOURCE_REPO = "Qwen/Qwen3.8-Flash-Next"
SOURCE_REVISION = "f5d08274bafd880402bd16f5e3e6c514136ec06c"
SOURCE_LICENSE = "other"
SOURCE_LICENSE_NAME = "qwen-community-1.0"
SOURCE_LICENSE_URL = (
    f"https://huggingface.co/{SOURCE_REPO}/blob/{SOURCE_REVISION}/LICENSE"
)
SOURCE_LICENSE_SHA256 = "a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08"
ARCH = "qwen4exp"
ALIGNMENT = 32
SUPPORTED_PAYLOAD_TYPES = {
    "BF16",
    "F32",
    "I64",
    "Q8_0",
    "Q4_0",
    "Q5_0",
    "Q5_1",
    "Q2_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "IQ2_XXS",
}
DS4_QUANT_TYPES = {
    "Q2_K": 10,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ2_XXS": 16,
}
IMATRIX_REQUIRED_TYPES = {"IQ2_XXS"}
_DS4_QUANTS: ctypes.CDLL | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source-map", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument(
        "--imatrix",
        type=Path,
        help="Official-model legacy imatrix required by IQ2_XXS payloads.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument(
        "--template-only",
        action="store_true",
        help="Write GGUF metadata/tensor directory only for the C quantizer.",
    )
    parser.add_argument(
        "--split-max-size-gib",
        type=float,
        default=30.0,
        help="Direct-output shard ceiling; ignored by --template-only (default: 30).",
    )
    parser.add_argument("--hash-output", action="store_true")
    parser.add_argument(
        "--sha256sums",
        type=Path,
        help="Write a coreutils-compatible checksum file (requires --hash-output).",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_exact(handle: Any, size: int, label: str) -> bytes:
    payload = handle.read(size)
    if len(payload) != size:
        raise RuntimeError(f"short imatrix read for {label}: {len(payload)} != {size}")
    return payload


def _read_i32(handle: Any, label: str) -> int:
    return int(struct.unpack("<i", _read_exact(handle, 4, label))[0])


def load_imatrix(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load the legacy llama.cpp imatrix format with strict bounds checks."""
    if not path.is_file():
        raise FileNotFoundError(path)
    entries: dict[str, np.ndarray] = {}
    with path.open("rb") as handle:
        entry_count = _read_i32(handle, "entry count")
        if not 1 <= entry_count <= 100_000:
            raise RuntimeError(f"invalid imatrix entry count {entry_count}")
        for index in range(entry_count):
            name_length = _read_i32(handle, f"entry {index} name length")
            if not 1 <= name_length <= 4096:
                raise RuntimeError(
                    f"entry {index}: invalid imatrix name length {name_length}"
                )
            raw_name = _read_exact(handle, name_length, f"entry {index} name")
            try:
                name = raw_name.decode("utf-8")
            except UnicodeDecodeError as error:
                raise RuntimeError(f"entry {index}: imatrix name is not UTF-8") from error
            calls = _read_i32(handle, f"entry {index} calls")
            value_count = _read_i32(handle, f"entry {index} value count")
            if calls < 0 or not 1 <= value_count <= 100_000_000:
                raise RuntimeError(
                    f"entry {index}: invalid calls/value count {calls}/{value_count}"
                )
            raw_values = _read_exact(
                handle, value_count * 4, f"entry {index} values"
            )
            values = np.frombuffer(raw_values, dtype="<f4").copy()
            if not np.isfinite(values).all() or (values < 0).any():
                raise RuntimeError(f"{name}: imatrix values must be finite and non-negative")
            if name in entries:
                raise RuntimeError(f"duplicate imatrix entry {name!r}")
            entries[name] = values

        trailer = handle.read(4)
        chunks: int | None = None
        dataset: str | None = None
        if trailer:
            if len(trailer) != 4:
                raise RuntimeError("truncated imatrix chunks trailer")
            chunks = int(struct.unpack("<i", trailer)[0])
            dataset_length = _read_i32(handle, "dataset length")
            if chunks < 0 or not 0 <= dataset_length <= 1_000_000:
                raise RuntimeError(
                    f"invalid imatrix trailer chunks/dataset length {chunks}/{dataset_length}"
                )
            raw_dataset = _read_exact(handle, dataset_length, "dataset")
            try:
                dataset = raw_dataset.decode("utf-8")
            except UnicodeDecodeError as error:
                raise RuntimeError("imatrix dataset is not UTF-8") from error
        if handle.read(1):
            raise RuntimeError("unexpected trailing bytes in imatrix")

    metadata: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "entries_count": len(entries),
        "chunks_count": chunks,
        "dataset": dataset,
    }
    return entries, metadata


def imatrix_for_tensor(
    row: dict[str, Any], entries: dict[str, np.ndarray]
) -> np.ndarray:
    """Return a contiguous [expert, input-column] matrix for a routed tensor."""
    name = str(row["name"])
    if name not in entries:
        raise RuntimeError(f"missing required imatrix entry {name!r}")
    shape = tuple(int(value) for value in row["shape"])
    if len(shape) != 3:
        raise RuntimeError(f"{name}: IQ2_XXS requires a 3-D routed expert tensor")
    expert_count, _, ncols = shape
    values = entries[name]
    expected = expert_count * ncols
    if values.size != expected:
        raise RuntimeError(
            f"{name}: imatrix has {values.size} values, expected {expected}"
        )
    return np.ascontiguousarray(values.reshape(expert_count, ncols), dtype=np.float32)


def ensure_source_pin(source_map: dict[str, Any]) -> None:
    source = source_map.get("source", {})
    if source.get("repo") != SOURCE_REPO or source.get("revision") != SOURCE_REVISION:
        raise SystemExit(f"source-map pin mismatch: {source!r}")


def ensure_source_license(model_dir: Path) -> None:
    license_path = model_dir / "LICENSE"
    if not license_path.is_file():
        raise SystemExit(f"missing pinned source license: {license_path}")
    digest = sha256_file(license_path)
    if digest != SOURCE_LICENSE_SHA256:
        raise SystemExit(
            f"source LICENSE digest mismatch: {digest} != {SOURCE_LICENSE_SHA256}"
        )


def variant_label(variant: str) -> tuple[str, str, int]:
    from gguf import LlamaFileType

    if variant == "BF16":
        return (
            "Qwen3.8-Flash-Next BF16",
            "BF16-LOSSLESS-SEMANTIC-SPLIT",
            int(LlamaFileType.MOSTLY_BF16),
        )
    if variant == "Q8_0":
        return (
            "Qwen3.8-Flash-Next Q8_0",
            "Q8_0-REFERENCE",
            int(LlamaFileType.MOSTLY_Q8_0),
        )
    if variant == "MQ-NG5-Q2K-Q4-SPLIT-E4":
        return (
            f"Qwen3.8-Flash-Next {variant}",
            variant,
            int(LlamaFileType.MOSTLY_Q2_K),
        )
    if variant == "MQ-Q6-SSD-PLE-BF16":
        return (
            "Qwen3.8-Flash-Next MQ-Q6-SSD-PLE-BF16",
            variant,
            int(LlamaFileType.MOSTLY_Q5_K_M),
        )
    if variant == "MQ-Q5-SSD-PLE-BF16":
        return (
            "Qwen3.8-Flash-Next MQ-Q5-SSD-PLE-BF16",
            variant,
            int(LlamaFileType.MOSTLY_Q4_K_M),
        )
    return (
        f"Qwen3.8-Flash-Next {variant}",
        variant,
        int(LlamaFileType.MOSTLY_IQ2_XXS),
    )


def add_metadata(writer: Any, model_dir: Path, source_map_path: Path, variant: str) -> None:
    config = load_json(model_dir / "config.json")
    text = config["text_config"]
    vision = config["vision_config"]
    generation = load_json(model_dir / "generation_config.json")
    name, quantization, file_type = variant_label(variant)

    writer.add_name(name)
    writer.add_type("model")
    writer.add_basename("Qwen3.8-Flash-Next")
    writer.add_size_label("180B-A6B")
    # Preserve the pinned source repository's model-card license fields.  This
    # checkpoint is not Apache-2.0; redistribution is governed by the Qwen
    # Community License 1.0 included in the source repository.
    writer.add_license(SOURCE_LICENSE)
    writer.add_license_name(SOURCE_LICENSE_NAME)
    writer.add_license_link(SOURCE_LICENSE_URL)
    writer.add_repo_url(f"https://huggingface.co/{SOURCE_REPO}")
    writer.add_source_repo_url(f"https://huggingface.co/{SOURCE_REPO}")
    writer.add_string("general.source.revision", SOURCE_REVISION)
    writer.add_string("general.quantization", quantization)
    writer.add_quantization_version(2)
    writer.add_file_type(file_type)

    writer.add_block_count(int(text["num_hidden_layers"]))
    writer.add_context_length(int(text["max_position_embeddings"]))
    writer.add_embedding_length(int(text["hidden_size"]))
    writer.add_vocab_size(int(text["vocab_size"]))
    writer.add_feed_forward_length(int(text["moe_intermediate_size"]))
    writer.add_head_count(int(text["num_attention_heads"]))
    writer.add_head_count_kv(int(text["num_key_value_heads"]))
    writer.add_key_length(int(text["head_dim"]))
    writer.add_value_length(int(text["head_dim"]))
    writer.add_layer_norm_rms_eps(float(text["rms_norm_eps"]))
    writer.add_rope_freq_base(float(text["rope_parameters"]["rope_theta"]))
    writer.add_rope_dimension_count(int(text["head_dim"] * text["partial_rotary_factor"]))
    writer.add_rope_dimension_sections(list(text["rope_parameters"]["mrope_section"]))
    writer.add_expert_count(int(text["num_experts"]))
    writer.add_expert_used_count(int(text["num_experts_per_tok"]))
    writer.add_expert_feed_forward_length(int(text["moe_intermediate_size"]))
    writer.add_expert_shared_count(1)
    writer.add_expert_shared_feed_forward_length(int(text["shared_expert_intermediate_size"]))
    writer.add_nextn_predict_layers(int(text["mtp_num_hidden_layers"]))
    writer.add_full_attention_interval(int(text["full_attention_interval"]))
    writer.add_indexer_head_count(int(text["indexer_n_heads"]))
    writer.add_indexer_key_length(int(text["indexer_head_dim"]))
    writer.add_indexer_top_k(int(text["indexer_budget"]))

    custom: dict[str, Any] = {
        f"{ARCH}.attention.layer_types": list(text["layer_types"]),
        f"{ARCH}.attention.full_layers": [i for i, kind in enumerate(text["layer_types"]) if kind == "full_attention"],
        f"{ARCH}.attention.linear_key_head_count": int(text["linear_num_key_heads"]),
        f"{ARCH}.attention.linear_value_head_count": int(text["linear_num_value_heads"]),
        f"{ARCH}.attention.linear_key_length": int(text["linear_key_head_dim"]),
        f"{ARCH}.attention.linear_value_length": int(text["linear_value_head_dim"]),
        f"{ARCH}.attention.linear_conv_kernel": int(text["linear_conv_kernel_dim"]),
        f"{ARCH}.attention.output_gate_type": str(text["output_gate_type"]),
        f"{ARCH}.attention.indexer.compress_ratio": int(text["indexer_compress_ratio"]),
        f"{ARCH}.attention.indexer.kv_head_count": int(text["indexer_kv_heads"]),
        f"{ARCH}.hyper_connection.count": int(text["hc_count"]),
        f"{ARCH}.hyper_connection.lowrank": int(text["hc_lowrank"]),
        f"{ARCH}.rms_norm.zero_centered": True,
        f"{ARCH}.ple.layer_ids_one_based": list(text["ple_layer_ids"]),
        f"{ARCH}.ple.checkpoint_layer_ids_zero_based": [int(x) - 1 for x in text["ple_layer_ids"]],
        f"{ARCH}.ple.ngram_size": int(text["ngram_size"]),
        f"{ARCH}.ple.heads_per_ngram": int(text["heads_per_ngram"]),
        f"{ARCH}.ple.ngram_vocab_size_base": int(text["ngram_vocab_size_base"]),
        f"{ARCH}.ple.ngram_parts": int(text["split_ngram_parts"]),
        f"{ARCH}.ple.embedding_length": int(text["ple_embed_dim"]),
        f"{ARCH}.ple.conv_kernel": int(text["ple_conv_kernel_size"]),
        f"{ARCH}.mtp.present": True,
        f"{ARCH}.mtp.block_count": int(text["mtp"]["num_hidden_layers"]),
        f"{ARCH}.vision.present": True,
        f"{ARCH}.vision.block_count": int(vision["depth"]),
        f"{ARCH}.vision.embedding_length": int(vision["hidden_size"]),
        f"{ARCH}.vision.feed_forward_length": int(vision["intermediate_size"]),
        f"{ARCH}.vision.head_count": int(vision["num_heads"]),
        f"{ARCH}.vision.output_embedding_length": int(vision["out_hidden_size"]),
        f"{ARCH}.vision.patch_size": int(vision["patch_size"]),
        f"{ARCH}.vision.temporal_patch_size": int(vision["temporal_patch_size"]),
        f"{ARCH}.vision.spatial_merge_size": int(vision["spatial_merge_size"]),
        f"{ARCH}.vision.position_count": int(vision["num_position_embeddings"]),
        f"{ARCH}.tokenizer.eog_token_ids": list(generation["eos_token_id"]),
        f"{ARCH}.source.config_sha256": sha256_file(model_dir / "config.json"),
        f"{ARCH}.source.index_sha256": sha256_file(model_dir / "model.safetensors.index.json"),
        f"{ARCH}.source.tokenizer_sha256": sha256_file(model_dir / "tokenizer.json"),
        f"{ARCH}.source.chat_template_sha256": sha256_file(model_dir / "chat_template.jinja"),
        f"{ARCH}.source.license_sha256": sha256_file(model_dir / "LICENSE"),
        f"{ARCH}.source.gguf_map_sha256": sha256_file(source_map_path),
    }
    source_map = load_json(source_map_path)
    ple_external = source_map.get("external_artifacts", {}).get("ple")
    if ple_external:
        custom.update(
            {
                f"{ARCH}.ple.weight_storage": str(ple_external["storage"]),
                f"{ARCH}.ple.storage_dtype": str(ple_external["dtype"]),
                f"{ARCH}.ple.resident_weight": False,
                f"{ARCH}.ple.sidecar_manifest": str(ple_external["manifest"]),
                f"{ARCH}.ple.sidecar_payload_bytes": int(ple_external["payload_bytes"]),
                f"{ARCH}.ple.sidecar_alignment": int(ple_external["alignment"]),
            }
        )
    for key, value in custom.items():
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint64(key, value) if value > 0xFFFFFFFF else writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, list):
            writer.add_array(key, value)
        else:
            raise TypeError(f"unsupported metadata value {key}: {type(value)}")


def add_imatrix_metadata(writer: Any, metadata: dict[str, Any]) -> None:
    """Embed the same provenance keys consumed by the ds4 C quantizer."""
    writer.add_string("quantize.imatrix.file", Path(metadata["path"]).name)
    writer.add_uint64("quantize.imatrix.entries_count", int(metadata["entries_count"]))
    if metadata.get("dataset"):
        writer.add_string("quantize.imatrix.dataset", str(metadata["dataset"]))
    if metadata.get("chunks_count") is not None:
        writer.add_uint64("quantize.imatrix.chunks_count", int(metadata["chunks_count"]))
    writer.add_string("quantize.imatrix.sha256", str(metadata["sha256"]))


def add_tokenizer(writer: Any, model_dir: Path) -> None:
    from gguf import TokenType
    from transformers import AutoTokenizer

    config = load_json(model_dir / "config.json")
    generation = load_json(model_dir / "generation_config.json")
    tokenizer_json = load_json(model_dir / "tokenizer.json")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    vocab_size = int(config["text_config"]["vocab_size"])
    reverse = {token_id: token for token, token_id in tokenizer.get_vocab().items()}
    added = {int(row["id"]): row for row in tokenizer_json.get("added_tokens", [])}
    tokens: list[str] = []
    token_types: list[int] = []
    for token_id in range(vocab_size):
        token = reverse.get(token_id)
        if token is None:
            tokens.append(f"[UNUSED_{token_id}]")
            token_types.append(TokenType.UNUSED)
        else:
            tokens.append(token)
            if token_id in added:
                token_types.append(
                    TokenType.CONTROL if added[token_id].get("special") else TokenType.USER_DEFINED
                )
            else:
                token_types.append(TokenType.NORMAL)
    merges = tokenizer_json["model"]["merges"]
    if merges and not isinstance(merges[0], str):
        merges = [" ".join(pair) for pair in merges]
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(int(generation["bos_token_id"]))
    writer.add_eos_token_id(int(generation["eos_token_id"][0]))
    writer.add_pad_token_id(int(generation["pad_token_id"]))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_chat_template((model_dir / "chat_template.jinja").read_text())


class ShardStore:
    """One-tensor cache, enough to reuse the consecutive gate/up and down slices."""

    def __init__(self, model_dir: Path, weight_map: dict[str, str]):
        self.model_dir = model_dir
        self.weight_map = weight_map
        self.cached_name: str | None = None
        self.cached_tensor: torch.Tensor | None = None

    def load(self, name: str) -> torch.Tensor:
        if name == self.cached_name and self.cached_tensor is not None:
            return self.cached_tensor
        shard = self.weight_map[name]
        path = self.model_dir / shard
        if not path.is_file():
            raise FileNotFoundError(path)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(name)
        self.cached_name = name
        self.cached_tensor = tensor
        return tensor

    def clear(self) -> None:
        self.cached_name = None
        self.cached_tensor = None


def materialize_source(row: dict[str, Any], store: ShardStore) -> torch.Tensor:
    tensor = store.load(row["source_name"])
    if list(tensor.shape) != row["source_shape"]:
        raise ValueError(
            f"{row['source_name']}: loaded {list(tensor.shape)} != {row['source_shape']}"
        )
    source_slice = row.get("source_slice")
    if source_slice is not None:
        slices: list[slice] = [slice(None)] * tensor.ndim
        axis = int(source_slice["axis"])
        slices[axis] = slice(int(source_slice["start"]), int(source_slice["stop"]))
        tensor = tensor[tuple(slices)]
    tensor = tensor.contiguous()
    if list(tensor.shape) != row["shape"]:
        raise ValueError(f"{row['name']}: sliced {list(tensor.shape)} != {row['shape']}")
    return tensor


def load_ds4_quants() -> ctypes.CDLL:
    global _DS4_QUANTS
    if _DS4_QUANTS is not None:
        return _DS4_QUANTS
    default = Path(__file__).resolve().parents[2] / "ds4" / "gguf-tools" / "libds4quants.so"
    path = Path(os.environ.get("DS4_QUANTS_LIBRARY", default))
    if not path.is_file():
        raise RuntimeError(
            f"missing ds4 quantization library {path}; run `make -C ds4/gguf-tools libds4quants.so`"
        )
    library = ctypes.CDLL(str(path))
    library.ds4q_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    library.ds4q_row_size.restype = ctypes.c_size_t
    library.ds4q_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    library.ds4q_quantize_chunk.restype = ctypes.c_size_t
    library.ds4q_quantize_init.argtypes = [ctypes.c_int]
    library.ds4q_quantize_init.restype = None
    _DS4_QUANTS = library
    return library


def quantize_ds4(
    f32: np.ndarray,
    qtype_name: str,
    imatrix: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize with ds4's C block writer, including per-expert IQ2 weights."""
    if qtype_name not in DS4_QUANT_TYPES:
        raise ValueError(f"not a ds4 quant type: {qtype_name}")
    if not f32.flags.c_contiguous or f32.dtype != np.float32 or f32.ndim < 1:
        raise ValueError("ds4 quant input must be a contiguous float32 array")
    ncols = int(f32.shape[-1])
    nrows = int(f32.size // ncols)
    type_id = DS4_QUANT_TYPES[qtype_name]
    library = load_ds4_quants()
    library.ds4q_quantize_init(type_id)
    row_size = int(library.ds4q_row_size(type_id, ncols))
    if row_size <= 0:
        raise RuntimeError(f"{qtype_name} does not support row width {ncols}")
    output = np.empty(nrows * row_size, dtype=np.uint8)
    requested = int(os.environ.get("QWEN4EXP_QUANT_THREADS", min(64, os.cpu_count() or 1)))
    source_pointer = ctypes.c_void_p(f32.ctypes.data)
    output_pointer = ctypes.c_void_p(output.ctypes.data)

    if qtype_name in IMATRIX_REQUIRED_TYPES:
        if f32.ndim != 3:
            raise ValueError(
                f"{qtype_name} input must be [expert, row, column], got {f32.shape}"
            )
        expert_count = int(f32.shape[0])
        rows_per_expert = int(f32.shape[1])
        if imatrix is None:
            raise ValueError(f"{qtype_name} requires a per-expert imatrix")
        if (
            imatrix.dtype != np.float32
            or not imatrix.flags.c_contiguous
            or imatrix.shape != (expert_count, ncols)
        ):
            raise ValueError(
                f"{qtype_name} imatrix must be contiguous float32 "
                f"[{expert_count}, {ncols}], got {imatrix.shape}/{imatrix.dtype}"
            )
        if not np.isfinite(imatrix).all() or (imatrix < 0).any():
            raise ValueError(f"{qtype_name} imatrix must be finite and non-negative")

        def quantize_expert(expert: int) -> None:
            start_row = expert * rows_per_expert
            written = int(
                library.ds4q_quantize_chunk(
                    type_id,
                    source_pointer,
                    output_pointer,
                    start_row * ncols,
                    rows_per_expert,
                    ncols,
                    ctypes.c_void_p(imatrix[expert].ctypes.data),
                )
            )
            expected = rows_per_expert * row_size
            if written != expected:
                raise RuntimeError(
                    f"{qtype_name} expert {expert} wrote {written} bytes, expected {expected}"
                )

        workers = max(1, min(requested, expert_count))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(quantize_expert, expert) for expert in range(expert_count)]
            for future in futures:
                future.result()
    else:
        if imatrix is not None:
            raise ValueError(f"{qtype_name} does not accept an imatrix in this converter")
        workers = max(1, min(requested, nrows))
        rows_per_worker = (nrows + workers - 1) // workers

        def quantize_range(start_row: int, stop_row: int) -> None:
            rows = stop_row - start_row
            written = int(
                library.ds4q_quantize_chunk(
                    type_id,
                    source_pointer,
                    output_pointer,
                    start_row * ncols,
                    rows,
                    ncols,
                    None,
                )
            )
            expected = rows * row_size
            if written != expected:
                raise RuntimeError(
                    f"{qtype_name} worker wrote {written} bytes for rows "
                    f"[{start_row}, {stop_row}), expected {expected}"
                )

        ranges = [
            (start, min(nrows, start + rows_per_worker))
            for start in range(0, nrows, rows_per_worker)
        ]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(quantize_range, start, stop) for start, stop in ranges]
            for future in futures:
                future.result()
    return output


def quantize_ds4_k(f32: np.ndarray, qtype_name: str) -> np.ndarray:
    """K-quant entry point used by regression tests."""
    if qtype_name not in {"Q2_K", "Q4_K", "Q5_K", "Q6_K"}:
        raise ValueError(f"not a ds4 K-quant type: {qtype_name}")
    return quantize_ds4(f32, qtype_name)


def payload_array(
    row: dict[str, Any],
    source: torch.Tensor,
    qtype_name: str,
    imatrix_entries: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    from gguf import GGMLQuantizationType
    from gguf.quants import quantize

    if qtype_name == "I64":
        if source.dtype != torch.int64:
            raise TypeError(f"{row['name']}: expected source I64, got {source.dtype}")
        return np.ascontiguousarray(source.numpy(), dtype=np.int64)
    if source.dtype != torch.bfloat16:
        raise TypeError(f"{row['name']}: expected source BF16, got {source.dtype}")
    if qtype_name == "BF16":
        # BF16 values are copied as their original little-endian 16-bit words.
        return np.ascontiguousarray(source.view(torch.uint16).numpy(), dtype=np.uint16)
    f32 = np.ascontiguousarray(source.float().numpy(), dtype=np.float32)
    if qtype_name == "F32":
        return f32
    if qtype_name not in SUPPORTED_PAYLOAD_TYPES:
        raise NotImplementedError(
            f"Python payload generation does not support {qtype_name}; use --template-only and the C quantizer"
        )
    if qtype_name in DS4_QUANT_TYPES:
        importance = None
        if qtype_name in IMATRIX_REQUIRED_TYPES:
            if imatrix_entries is None:
                raise RuntimeError(f"{row['name']}: {qtype_name} requires --imatrix")
            importance = imatrix_for_tensor(row, imatrix_entries)
        return quantize_ds4(f32, qtype_name, importance)
    return quantize(f32, GGMLQuantizationType[qtype_name])


def existing_outputs(path: Path) -> list[Path]:
    matches = []
    if path.exists():
        matches.append(path)
    matches.extend(sorted(path.parent.glob(f"{path.stem}-*-of-*.gguf")))
    return sorted(set(matches))


def main() -> int:
    args = parse_args()
    if args.sha256sums is not None and not args.hash_output:
        raise SystemExit("--sha256sums requires --hash-output")
    from gguf import GGMLQuantizationType, GGUFWriter

    source_map = load_json(args.source_map)
    ensure_source_pin(source_map)
    ensure_source_license(args.model_dir)
    variants = source_map["variants"]
    if args.variant not in variants:
        raise SystemExit(f"unknown variant {args.variant!r}; choose one of {variants}")
    rows: list[dict[str, Any]] = source_map["tensors"]
    if existing := existing_outputs(args.out):
        raise SystemExit(f"refusing to overwrite existing output(s): {existing[:3]}")
    if args.artifact_manifest.exists():
        raise SystemExit(f"refusing to overwrite {args.artifact_manifest}")

    index = load_json(args.model_dir / "model.safetensors.index.json")
    weight_map: dict[str, str] = index["weight_map"]
    missing_index = sorted({row["source_name"] for row in rows} - set(weight_map))
    if missing_index:
        raise SystemExit(f"source map has {len(missing_index)} tensors absent from index: {missing_index[:5]}")
    if not args.template_only:
        absent = sorted(
            {
                weight_map[row["source_name"]]
                for row in rows
                if not (args.model_dir / weight_map[row["source_name"]]).is_file()
            }
        )
        if absent:
            raise SystemExit(f"missing {len(absent)} source shard files: {absent[:5]}")

    payload_bytes = sum(int(row["bytes_by_variant"][args.variant]) for row in rows)
    target_hist: dict[str, int] = {}
    for row in rows:
        qtype = row["target_types"][args.variant]
        target_hist[qtype] = target_hist.get(qtype, 0) + 1
    requires_imatrix = any(
        qtype in IMATRIX_REQUIRED_TYPES for qtype in target_hist
    )
    if requires_imatrix and not args.template_only and args.imatrix is None:
        raise SystemExit(
            f"variant {args.variant} contains IQ2_XXS payloads and requires --imatrix"
        )
    if args.imatrix is not None and not requires_imatrix:
        raise SystemExit(
            f"variant {args.variant} has no imatrix-dependent payloads; omit --imatrix"
        )
    imatrix_entries: dict[str, np.ndarray] | None = None
    imatrix_metadata: dict[str, Any] | None = None
    if args.imatrix is not None:
        imatrix_entries, imatrix_metadata = load_imatrix(args.imatrix)
        for row in rows:
            if row["target_types"][args.variant] in IMATRIX_REQUIRED_TYPES:
                imatrix_for_tensor(row, imatrix_entries)
    print(
        f"plan variant={args.variant} tensors={len(rows)} payload={payload_bytes / 2**30:.6f} GiB "
        f"types={dict(sorted(target_hist.items()))} template_only={args.template_only}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    split_max_size = 0 if args.template_only else int(args.split_max_size_gib * 2**30)
    writer = GGUFWriter(
        args.out,
        ARCH,
        use_temp_file=False,
        split_max_size=split_max_size,
    )
    writer.add_custom_alignment(ALIGNMENT)
    add_metadata(writer, args.model_dir, args.source_map, args.variant)
    if imatrix_metadata is not None:
        add_imatrix_metadata(writer, imatrix_metadata)
    add_tokenizer(writer, args.model_dir)
    for row in rows:
        qtype_name = row["target_types"][args.variant]
        tensor_dtype = np.dtype(np.int64) if qtype_name == "I64" else np.dtype(np.float32)
        writer.add_tensor_info(
            row["name"],
            row["shape"],
            tensor_dtype,
            int(row["bytes_by_variant"][args.variant]),
            raw_dtype=GGMLQuantizationType[qtype_name],
        )
    output_paths = writer.format_shard_names(args.out)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    started = time.time()
    if not args.template_only:
        store = ShardStore(args.model_dir, weight_map)
        for index_row, row in enumerate(rows, 1):
            qtype_name = row["target_types"][args.variant]
            source = materialize_source(row, store)
            payload = payload_array(row, source, qtype_name, imatrix_entries)
            expected_bytes = int(row["bytes_by_variant"][args.variant])
            if payload.nbytes != expected_bytes:
                raise RuntimeError(
                    f"{row['name']}: generated {payload.nbytes} bytes != planned {expected_bytes}"
                )
            writer.write_tensor_data(payload)
            if index_row == 1 or index_row % 25 == 0 or index_row == len(rows):
                print(
                    f"[{index_row}/{len(rows)}] {row['name']} {qtype_name} "
                    f"{expected_bytes / 2**20:.1f} MiB elapsed={(time.time()-started)/60:.1f} min",
                    flush=True,
                )
            del source, payload
        store.clear()
    writer.close()

    files = []
    for path in output_paths:
        entry: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size}
        if args.hash_output:
            entry["sha256"] = sha256_file(path)
        files.append(entry)
    manifest = {
        "schema_version": 1,
        "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION},
        "architecture": ARCH,
        "variant": args.variant,
        "template_only": args.template_only,
        "source_map": str(args.source_map),
        "source_map_sha256": sha256_file(args.source_map),
        "gguf_tensor_count": len(rows),
        "logical_parameters": int(
            source_map.get(
                "logical_parameters",
                sum(int(np.prod(row["shape"], dtype=np.int64)) for row in rows),
            )
        ),
        "planned_payload_bytes": payload_bytes,
        "target_type_counts": dict(sorted(target_hist.items())),
        "imatrix": imatrix_metadata,
        "elapsed_seconds": time.time() - started,
        "files": files,
    }
    args.artifact_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.artifact_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if args.sha256sums is not None:
        args.sha256sums.parent.mkdir(parents=True, exist_ok=True)
        args.sha256sums.write_text(
            "".join(
                f"{entry['sha256']}  {Path(entry['path']).name}\n"
                for entry in files
            ),
            encoding="utf-8",
        )
    print(f"wrote {len(files)} file(s); manifest -> {args.artifact_manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
