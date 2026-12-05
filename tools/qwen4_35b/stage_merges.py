#!/usr/bin/env python3
"""Materialise the 143 merged Qwen4-35B tensors into staged.safetensors.

The vendored converter reads one source tensor per row. The 35B GGUF merges
four kinds of pairs:

- blk.N.hc_{attn,ffn}_down_inject  = input_mix_weight_down + block_inject
- blk.N.attn_qkv_gate              = in_proj_qkv + in_proj_z
- blk.N.ssm_beta_alpha             = in_proj_b + in_proj_a
- blk.40.nextn.eh_proj             = fc_embedding + fc_hidden

The first three concatenate on the torch out axis (0).  eh_proj feeds one
matmul from the concatenated [embedding; hidden] input, so it concatenates
on the input axis (1): fc_embedding [2048, 2048] + fc_hidden [2048, 2048]
gives [2048, 4096], which gguf-py writes as ne [4096, 2048], the upstream
qwen4exp eh_proj width.  The axis comes from each merge row's `staging`.

This script loads each component from the pinned checkpoint, applies its
slice, concatenates along the row's axis and writes one staged safetensors.
It also writes a staging model directory whose index adds the staged names,
so the unmodified converter sees them as ordinary checkpoint tensors.

The reshape (1-D norm to [hc, n_embd]) and slice rows are not staged;
convert_35b.py materialises those directly.

Run only after every checkpoint shard is complete:

    python3 stage_merges.py --checkpoint /data/qwen4-35B-src/checkpoint \
      --meta /data/qwen4-35B-src/meta \
      --source-map /data/qwen4-35B-art/manifests/main-gguf-source-map.json \
      --out /data/qwen4-35B-art/staged-model
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_component(handles: dict, model_dir: Path, component: dict):
    import torch

    shard = component["shard"]
    if shard not in handles:
        from safetensors import safe_open
        path = model_dir / shard
        if not path.is_file():
            raise SystemExit(f"missing checkpoint shard {path}")
        handles[shard] = safe_open(str(path), framework="pt", device="cpu")
    tensor = handles[shard].get_tensor(component["name"])
    piece = component.get("slice")
    if piece:
        index = [slice(None)] * tensor.ndim
        axis = int(piece["axis"])
        index[axis] = slice(int(piece["start"]), int(piece["stop"]))
        tensor = tensor[tuple(index)]
    if tensor.dtype != torch.bfloat16:
        raise SystemExit(f"{component['name']}: expected BF16, got {tensor.dtype}")
    return tensor.contiguous()


def stage(checkpoint: Path, meta: Path, source_map: Path, out: Path) -> dict:
    import torch
    from safetensors.torch import save_file

    doc = json.loads(source_map.read_text())
    rows = [row for row in doc["tensors"] if "staging" in row]
    if not rows:
        raise SystemExit("source map has no staged rows")
    out.mkdir(parents=True, exist_ok=True)

    handles: dict = {}
    tensors = {}
    for index, row in enumerate(rows, 1):
        pieces = [load_component(handles, checkpoint, c)
                  for c in row["staging"]["components"]]
        merged = torch.cat(pieces, dim=int(row["staging"]["axis"]))
        if list(merged.shape) != row["shape"]:
            raise SystemExit(
                f"{row['name']}: merged {list(merged.shape)} != planned {row['shape']}")
        if list(merged.shape) != row["source_shape"]:
            raise SystemExit(
                f"{row['name']}: staged shape differs from source_shape")
        tensors[row["source_name"]] = merged
        if index % 25 == 0 or index == len(rows):
            print(f"[{index}/{len(rows)}] {row['name']} {tuple(merged.shape)}",
                  flush=True)
        del pieces, merged

    staged = out / "staged.safetensors"
    save_file(tensors, str(staged))
    del tensors

    checkpoint_index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    weight_map = dict(checkpoint_index["weight_map"])
    for row in rows:
        weight_map[row["source_name"]] = "staged.safetensors"
    index_doc = dict(checkpoint_index)
    index_doc["weight_map"] = weight_map
    (out / "model.safetensors.index.json").write_text(
        json.dumps(index_doc, indent=1, sort_keys=True) + "\n")

    for name in ("config.json", "generation_config.json", "LICENSE",
                 "preprocessor_config.json", "processor_config.json",
                 "video_preprocessor_config.json", "tokenizer_config.json"):
        source = meta / name
        if source.is_file():
            target = out / name
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(source)
    compat = out / "tokenizer-compat"
    if compat.exists() or compat.is_symlink():
        compat.unlink()
    compat.symlink_to(meta / "tokenizer-compat")

    for shard in sorted({row["source_shard"] for row in rows
                         if row["source_shard"] != "staged.safetensors"}):
        source = checkpoint / shard
        target = out / shard
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(source)
    # The converter may need the other shards too; link every one it can see.
    for source in sorted(checkpoint.glob("model-*.safetensors")):
        target = out / source.name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(source)

    return {"staged_tensors": len(rows), "file": str(staged),
            "bytes": staged.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--source-map", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = stage(args.checkpoint, args.meta, args.source_map, args.out)
    print(f"staged {summary['staged_tensors']} tensors, "
          f"{summary['bytes'] / 2**30:.2f} GiB -> {summary['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
