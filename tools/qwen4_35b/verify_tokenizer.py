#!/usr/bin/env python3
"""Verify that a Qwen4 GGUF carries the source special tokens.

The converter writes one token row per id up to config.text_config.vocab_size.
Qwen's tokenizer.json keeps its control tokens outside model.vocab, so a
converter that reads only model.vocab writes [UNUSED_<id>] placeholders and
the artifact can neither render a chat turn nor stop on eos.  This check
asserts that every added token in tokenizer.json is present, byte for byte,
at its declared id, and that the declared bos/eos/pad ids resolve to the
expected strings.

Usage:
  verify_tokenizer.py GGUF --tokenizer-dir DIR [--json OUT]

Exit status is 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gguf


def token_strings(reader: gguf.GGUFReader) -> list[str]:
    field = reader.fields["tokenizer.ggml.tokens"]
    # gguf-py stores each string as a memmap slice; the array's own header
    # occupies the first six parts (key length/name/type/count ...).
    parts = field.parts
    start = next(
        index for index, part in enumerate(parts)
        if bytes(part) == b"tokenizer.ggml.tokens"
    ) + 1
    out = []
    index = start + 4
    while index < len(parts) and len(out) < len(field.data):
        out.append(bytes(parts[index]).decode("utf-8", "replace"))
        index += 2
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf_file", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    source = json.loads((args.tokenizer_dir / "tokenizer.json").read_text())
    generation_path = args.tokenizer_dir / "generation_config.json"
    if not generation_path.exists():
        generation_path = args.tokenizer_dir.parent / "generation_config.json"
    generation = json.loads(generation_path.read_text())
    reader = gguf.GGUFReader(str(args.gguf_file))
    tokens = token_strings(reader)

    errors: list[str] = []
    for row in source.get("added_tokens", []):
        token_id = int(row["id"])
        expected = row["content"]
        if token_id >= len(tokens):
            errors.append(f"id {token_id} is past the {len(tokens)}-row table")
            continue
        if tokens[token_id] != expected:
            errors.append(
                f"id {token_id}: {tokens[token_id]!r} != {expected!r}"
            )

    ids = {
        "bos": int(generation["bos_token_id"]),
        "eos": int(generation["eos_token_id"][0]),
        "pad": int(generation["pad_token_id"]),
    }
    decoded = {row["content"] for row in source.get("added_tokens", [])}
    for name, token_id in ids.items():
        if token_id >= len(tokens) or tokens[token_id] not in decoded:
            errors.append(f"{name}_token_id {token_id} is not a special token")

    result = {
        "file": str(args.gguf_file),
        "added_tokens": len(source.get("added_tokens", [])),
        "vocab_rows": len(tokens),
        "bos": tokens[ids["bos"]] if ids["bos"] < len(tokens) else None,
        "eos": tokens[ids["eos"]] if ids["eos"] < len(tokens) else None,
        "pad": tokens[ids["pad"]] if ids["pad"] < len(tokens) else None,
        "errors": errors,
        "ok": not errors,
    }
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
