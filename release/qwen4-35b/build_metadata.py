#!/usr/bin/env python3
"""Build the release metadata for the Qwen4-35B-A3B deploy lanes.

Reads the digests the artifact already publishes (SHA256SUMS.main for the
backbone, ple/ple-manifest.json for the sidecar) and the lane files on disk,
then writes release.json, files.json and SHA256SUMS beside the lanes.

    build_metadata.py --root /path/to/repo-root [--lane ...]

--root is the model repository root: it holds MQ-Q4K-SSD-PLE-BF16/ and the
deploy-linux-*/ lanes. Nothing here re-hashes the 63 GB of weights; the
manifest digests are the source of truth for those bytes.
"""

import argparse
import hashlib
import json
import pathlib
import sys

VARIANT = "MQ-Q4K-SSD-PLE-BF16"
BACKBONE = "Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf"
# Rows and limits the lane READMEs publish, per lane, so one run of this script
# refreshes every number the repository claims.
MEASURED = {
    "deploy-linux-x86_64-sm89": {
        "platform": "linux-x86_64",
        "sm": "89",
        "device": "RTX 4070 SUPER, 12,282 MiB",
        "context_length": 131072,
        "prefill_tok_s": 931.7,
        "decode_tok_s": 45.7,
        "prompt_tokens": 2989,
        "max_tokens": 96,
        "moe_cache_mib": 3584,
        "ple_cache_mib": 512,
        "prefill_chunk": 1024,
    },
    "deploy-linux-aarch64-sm121": {
        "platform": "linux-aarch64",
        "sm": "121",
        "device": "GB10, 121 GiB unified",
        "context_length": 131072,
        "prefill_tok_s": 1160.7,
        "decode_tok_s": 32.2,
        "prompt_tokens": 2989,
        "max_tokens": 96,
        "moe_cache_mib": 17280,
        "ple_cache_mib": 2048,
        "prefill_chunk": 2048,
    },
}


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_backbone(variant: pathlib.Path) -> dict:
    sums = variant / "SHA256SUMS.main"
    line = sums.read_text().strip().splitlines()[0]
    digest, name = line.split()
    path = variant / name
    return {"path": f"{variant.name}/{name}", "bytes": path.stat().st_size, "sha256": digest}


def read_sidecar(directory: pathlib.Path, prefix: str) -> dict:
    """Read one sidecar manifest and the file records it publishes."""
    manifest = json.loads((directory / "ple-manifest.json").read_text())
    files = [
        {
            "path": f"{prefix}/{entry['path']}",
            "bytes": int(entry["file_bytes"]),
            "sha256": entry["sha256"],
        }
        for entry in manifest["physical_files"]
    ]
    return {"files": files, "manifest": manifest}


def lane_files(lane: pathlib.Path) -> list:
    entries = []
    for name in ("bin/ds4-server", "start.sh", "README.md"):
        path = lane / name
        entries.append(
            {"path": f"{lane.name}/{name}", "bytes": path.stat().st_size, "sha256": sha256_of(path)}
        )
    return entries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="model repository root")
    args = parser.parse_args()

    root = pathlib.Path(args.root).resolve()
    variant = root / VARIANT
    lanes = sorted(p for p in root.glob("deploy-linux-*") if p.is_dir())
    if not variant.is_dir() or not lanes:
        print(f"error: need {VARIANT}/ and a deploy-linux-* lane under {root}", file=sys.stderr)
        return 2

    backbone = read_backbone(variant)
    ple = read_sidecar(variant / "ple", f"{variant.name}/ple")
    manifest = ple["manifest"]
    ple_bytes = sum(f["bytes"] for f in ple["files"])

    sidecars = [{
        "bytes": ple_bytes,
        "files": [
            {"bytes": f["bytes"], "path": f["path"], "sha256": f["sha256"]}
            for f in ple["files"]
        ],
        "manifest": f"{variant.name}/ple/ple-manifest.json",
        "required": True,
        "residency": "ssd-rows",
        "role": "ple",
        "storage_dtype": manifest.get("storage_dtype"),
        "row_width": manifest.get("embedding_row_dimension"),
        "row_stride_bytes": manifest.get("row_stride_bytes"),
        "usable_rows": manifest.get("usable_vocabulary_rows"),
    }]

    # An FP8 twin, when present, is the same table at one byte per column and
    # is published beside the backbone rather than at the trunk's default path.
    fp8_dir = root / "PLE-FP8"
    if (fp8_dir / "ple-manifest.json").exists():
        fp8 = read_sidecar(fp8_dir, fp8_dir.name)
        fp8_manifest = fp8["manifest"]
        sidecars.append({
            "bytes": sum(f["bytes"] for f in fp8["files"]),
            "files": [
                {"bytes": f["bytes"], "path": f["path"], "sha256": f["sha256"]}
                for f in fp8["files"]
            ],
            "manifest": f"{fp8_dir.name}/ple-manifest.json",
            "required": False,
            "residency": "ssd-rows",
            "role": "ple-fp8",
            "scale": fp8_manifest["quantization"]["scale"],
            "storage_dtype": fp8_manifest.get("storage_dtype"),
            "row_width": fp8_manifest.get("embedding_row_dimension"),
            "row_stride_bytes": fp8_manifest.get("row_stride_bytes"),
            "usable_rows": fp8_manifest.get("usable_vocabulary_rows"),
        })

    release = {
        "architecture": "qwen4exp",
        "bytes": backbone["bytes"] + ple_bytes,
        "context_length": 1048576,
        "dry_run": False,
        "entrypoint": "release.json",
        "format": "qwen4-mq-q4k-ssd-ple-bf16",
        "format_version": 1,
        "recipe_id": "qwen4-35b-a3b-mixed-quant-ssd-ple",
        "source_model_type": "qwen4exp",
        "source_revision": "849378c8db0d4537b7c6731738147378729d8920",
        "test_subset": False,
        "tensors": 911,
        "variant": VARIANT,
        "parts": [
            {
                "bytes": backbone["bytes"],
                "path": backbone["path"],
                "required": True,
                "residency": "mmap-backbone-with-pooled-experts",
                "role": "trunk",
                "sha256": backbone["sha256"],
                "tensors": 911,
            }
        ],
        "sidecars": sidecars,
        "deploy": [
            dict(lane=lane.name, **MEASURED.get(lane.name, {}),
                 files=[f["path"] for f in lane_files(lane)])
            for lane in lanes
        ],
    }

    listed = [{"path": backbone["path"], "bytes": backbone["bytes"], "sha256": backbone["sha256"]}]
    listed += ple["files"]
    for extra in sidecars[1:]:
        listed += extra["files"]
    listed.append(
        {"path": f"{variant.name}/ple/ple-manifest.json",
         "bytes": (variant / "ple" / "ple-manifest.json").stat().st_size,
         "sha256": sha256_of(variant / "ple" / "ple-manifest.json")}
    )
    for lane in lanes:
        listed += lane_files(lane)
    files = {"files": sorted(listed, key=lambda e: e["path"])}

    (root / "release.json").write_text(json.dumps(release, indent=2) + "\n")
    (root / "files.json").write_text(json.dumps(files, indent=2) + "\n")

    sums = [f'{e["sha256"]}  {e["path"]}' for e in files["files"]]
    sums.append(f"{sha256_of(root / 'release.json')}  release.json")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    print(f"wrote release.json, files.json, SHA256SUMS under {root}")
    print(f"  backbone {backbone['bytes']} B, sidecars "
          f"{[(s['role'], s['bytes']) for s in sidecars]}, lanes {[l.name for l in lanes]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
