#!/usr/bin/env python3
"""One cold prefill at a target size, non-stream, one generated token.

The server's own ttft covers the whole prompt, so `prefill_tok_s` is the
cold rate; match a profile to this request by its wall time.

    probe_prefill.py --port 8120 --words 87818
"""
import argparse
import json
import os
import time
import urllib.request

WORDS = (
    "the ocean is deep and wide and the wind moves over it in long slow "
    "lines while the light changes and the water keeps its own time "
).split()


def filler(words: int) -> str:
    return " ".join(WORDS[i % len(WORDS)] for i in range(words))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8120)
    parser.add_argument("--words", type=int, default=87818)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--base", default=None)
    args = parser.parse_args()
    base = args.base or os.environ.get(
        "DS4_BASE", f"http://127.0.0.1:{args.port}/v1")

    text = filler(args.words) + "\n\nReply with one short sentence."
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": args.tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    wall = time.perf_counter() - t0
    use = out.get("usage", {})
    tim = out.get("timings", {})
    print(f"wall {wall:8.2f}s prompt {use.get('prompt_tokens')} "
          f"gen {use.get('completion_tokens')} "
          f"ttft {tim.get('ttft_ms', 0)/1000:8.2f}s "
          f"prefill {tim.get('prefill_tok_s', 0):8.1f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
