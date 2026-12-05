#!/usr/bin/env python3
"""Cache every safetensors header of a local checkpoint as one JSON map.

The source map and the PLE planner index tensors by name, shard and byte
range. Each shard's header is the 8-byte little-endian length followed by
that many bytes of JSON, so this reads headers only and never the payload:

    python3 read_headers.py --model-dir checkpoint --out headers.json
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def read_shard(path: Path) -> dict:
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    return {name: meta for name, meta in header.items() if name != "__metadata__"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    shards = sorted(args.model_dir.glob("model-*.safetensors"))
    if not shards:
        raise SystemExit(f"{args.model_dir}: no model-*.safetensors shards")

    headers = {}
    for shard in shards:
        for name, meta in read_shard(shard).items():
            if name in headers:
                raise SystemExit(f"{name}: present in two shards")
            headers[name] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "shard": shard.name,
                "data_offsets": meta["data_offsets"],
                "header_bytes": None,
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(sorted(headers.items())), indent=1) + "\n")
    print(f"{len(headers)} tensors from {len(shards)} shards -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
