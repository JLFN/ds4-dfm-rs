#!/usr/bin/env python3
"""Parse GGUF v3 headers without mapping tensor payloads and audit a shard set."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO


GGUF_MAGIC = 0x46554747
SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE_LAYOUT = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    27: ("I64", 1, 8),
    30: ("BF16", 1, 2),
}
CAPTURE_KEYS = {
    "general.architecture",
    "general.name",
    "general.license",
    "general.license.name",
    "general.license.link",
    "general.quantization",
    "general.alignment",
    "split.no",
    "split.count",
    "split.tensors.count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--allow-template", action="store_true")
    parser.add_argument("--source-map", type=Path)
    parser.add_argument("--variant")
    # ds4 deviation: the 3.8 artifact is qwen-community-1.0, the 35B
    # artifact is Apache-2.0. Without the flag the original tuple stands.
    parser.add_argument(
        "--license",
        nargs=3,
        metavar=("SPDX", "NAME", "LINK"),
        default=("other", "qwen-community-1.0",
                 "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/"
                 "f5d08274bafd880402bd16f5e3e6c514136ec06c/LICENSE"),
    )
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def read_exact(handle: BinaryIO, n: int) -> bytes:
    data = handle.read(n)
    if len(data) != n:
        raise EOFError(f"short read at offset {handle.tell()}: wanted {n}, got {len(data)}")
    return data


def unpack(handle: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize("<" + fmt)
    values = struct.unpack("<" + fmt, read_exact(handle, size))
    return values[0] if len(values) == 1 else values


def read_string(handle: BinaryIO) -> str:
    length = unpack(handle, "Q")
    return read_exact(handle, length).decode("utf-8")


def read_scalar(handle: BinaryIO, value_type: int) -> Any:
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    return unpack(handle, formats[value_type])


def skip_value(handle: BinaryIO, value_type: int, capture: bool = False) -> Any:
    if value_type in SCALAR_BYTES:
        return read_scalar(handle, value_type) if capture else handle.seek(SCALAR_BYTES[value_type], os.SEEK_CUR)
    if value_type == 8:
        value = read_string(handle)
        return value if capture else None
    if value_type == 9:
        elem_type = unpack(handle, "I")
        length = unpack(handle, "Q")
        if elem_type in SCALAR_BYTES and not capture:
            handle.seek(length * SCALAR_BYTES[elem_type], os.SEEK_CUR)
            return None
        values = [] if capture else None
        for _ in range(length):
            value = skip_value(handle, elem_type, capture)
            if capture:
                values.append(value)
        return values
    raise ValueError(f"unsupported GGUF metadata type {value_type}")


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass
class TensorInfo:
    name: str
    dims: list[int]
    type_id: int
    offset: int
    nbytes: int

    @property
    def source_shape(self) -> list[int]:
        return list(reversed(self.dims))


def tensor_bytes(dims: list[int], type_id: int) -> int:
    if type_id not in TYPE_LAYOUT:
        raise ValueError(f"unsupported tensor type id {type_id}")
    _, block, block_bytes = TYPE_LAYOUT[type_id]
    if not dims or dims[0] % block:
        raise ValueError(f"ne[0]={dims[0] if dims else None} is not aligned for type {type_id}")
    return math.prod(dims[1:]) * (dims[0] // block) * block_bytes


def parse_file(path: Path, allow_template: bool) -> dict[str, Any]:
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        magic = unpack(handle, "I")
        version = unpack(handle, "I")
        n_tensors = unpack(handle, "Q")
        n_kv = unpack(handle, "Q")
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: bad GGUF magic {magic:#x}")
        if version != 3:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_string(handle)
            value_type = unpack(handle, "I")
            value = skip_value(handle, value_type, key in CAPTURE_KEYS)
            if key in CAPTURE_KEYS:
                metadata[key] = value
        tensors = []
        seen: set[str] = set()
        for _ in range(n_tensors):
            name = read_string(handle)
            if name in seen:
                raise ValueError(f"{path}: duplicate tensor name {name}")
            seen.add(name)
            n_dims = unpack(handle, "I")
            dims = [unpack(handle, "Q") for _ in range(n_dims)]
            type_id = unpack(handle, "I")
            offset = unpack(handle, "Q")
            tensors.append(TensorInfo(name, dims, type_id, offset, tensor_bytes(dims, type_id)))
        alignment = int(metadata.get("general.alignment", 32))
        data_offset = align(handle.tell(), alignment)

    end = max((data_offset + tensor.offset + tensor.nbytes for tensor in tensors), default=data_offset)
    template = file_size < end
    if template and not allow_template:
        raise ValueError(f"{path}: payload ends at {end}, beyond file size {file_size}")
    if not template and file_size < end:
        raise AssertionError("unreachable bounds condition")
    return {
        "path": str(path),
        "file_bytes": file_size,
        "version": version,
        "metadata_count": n_kv,
        "metadata": metadata,
        "tensor_count": n_tensors,
        "data_offset": data_offset,
        "declared_end": end,
        "template_only": template,
        "tensors": tensors,
    }


def audit(paths: list[Path], allow_template: bool, source_map_path: Path | None, variant: str | None,
          expected_license: tuple[str, str, str]) -> dict[str, Any]:
    parsed = [parse_file(path, allow_template) for path in paths]
    errors: list[str] = []
    all_tensors: dict[str, TensorInfo] = {}
    architectures = {
        item["metadata"].get("general.architecture")
        for item in parsed
        if item["metadata"].get("general.architecture") is not None
    }
    if architectures != {"qwen4exp"}:
        errors.append(f"architecture mismatch: {architectures}")
    licenses = {
        (
            item["metadata"].get("general.license"),
            item["metadata"].get("general.license.name"),
            item["metadata"].get("general.license.link"),
        )
        for item in parsed
        if item["metadata"].get("general.license") is not None
    }
    expected_license = {tuple(expected_license)}
    if licenses != expected_license:
        errors.append(f"license mismatch: {licenses} != {expected_license}")
    split_counts = {item["metadata"].get("split.count", 1) for item in parsed}
    expected_shards = next(iter(split_counts)) if len(split_counts) == 1 else None
    if expected_shards is None or expected_shards != len(parsed):
        errors.append(f"split count mismatch: metadata={split_counts}, files={len(parsed)}")
    split_numbers = [item["metadata"].get("split.no", 0) for item in parsed]
    if sorted(split_numbers) != list(range(len(parsed))):
        errors.append(f"split numbers are not contiguous: {split_numbers}")
    for item in parsed:
        for tensor in item["tensors"]:
            if tensor.name in all_tensors:
                errors.append(f"duplicate tensor across shards: {tensor.name}")
            all_tensors[tensor.name] = tensor
    total_declarations = {
        item["metadata"].get("split.tensors.count", len(all_tensors)) for item in parsed
    }
    if total_declarations != {len(all_tensors)}:
        errors.append(f"split total tensor declaration mismatch: {total_declarations} != {len(all_tensors)}")

    expected_map = None
    if source_map_path is not None:
        if variant is None:
            errors.append("--variant is required with --source-map")
        else:
            expected_map = json.loads(source_map_path.read_text())
            expected_rows = {row["name"]: row for row in expected_map["tensors"]}
            missing = sorted(set(expected_rows) - set(all_tensors))
            extra = sorted(set(all_tensors) - set(expected_rows))
            if missing:
                errors.append(f"missing mapped tensors: {len(missing)}; first={missing[:5]}")
            if extra:
                errors.append(f"unexpected tensors: {len(extra)}; first={extra[:5]}")
            for name in sorted(set(expected_rows) & set(all_tensors)):
                row = expected_rows[name]
                tensor = all_tensors[name]
                if tensor.source_shape != row["shape"]:
                    errors.append(f"shape mismatch {name}: {tensor.source_shape} != {row['shape']}")
                type_name = TYPE_LAYOUT[tensor.type_id][0]
                want_type = row["target_types"].get(variant)
                if type_name != want_type:
                    errors.append(f"type mismatch {name}: {type_name} != {want_type}")
                if tensor.nbytes != row["bytes_by_variant"].get(variant):
                    errors.append(
                        f"byte mismatch {name}: {tensor.nbytes} != {row['bytes_by_variant'].get(variant)}"
                    )

    type_counts: dict[str, int] = {}
    type_bytes: dict[str, int] = {}
    for tensor in all_tensors.values():
        type_name = TYPE_LAYOUT[tensor.type_id][0]
        type_counts[type_name] = type_counts.get(type_name, 0) + 1
        type_bytes[type_name] = type_bytes.get(type_name, 0) + tensor.nbytes
    return {
        "schema_version": 1,
        "ok": not errors,
        "errors": errors,
        "files": [
            {
                key: value
                for key, value in item.items()
                if key != "tensors"
            }
            for item in parsed
        ],
        "shard_count": len(parsed),
        "tensor_count": len(all_tensors),
        "type_counts": dict(sorted(type_counts.items())),
        "type_bytes": dict(sorted(type_bytes.items())),
        "source_map": str(source_map_path) if source_map_path else None,
        "variant": variant,
    }


def main() -> int:
    args = parse_args()
    result = audit(args.paths, args.allow_template, args.source_map, args.variant,
                   tuple(args.license))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
