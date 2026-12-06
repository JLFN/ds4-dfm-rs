#!/usr/bin/env python3
"""Cold prefill, exact-prefix extension and identical resend over HTTP.

The request text is instruction-first so each prompt is a strict string
prefix of the next. `cached` comes from the server's own timings, so the
run says whether the engine reused rows or re-prefilled the prompt.

    probe_reuse.py --port 8120 --words 30000 --grow 1500
"""
import argparse
import json
import os
import time
import urllib.request

HEAD = "Reply with one short sentence.\n\n"
WORDS = (
    "the ocean is deep and wide and the wind moves over it in long slow "
    "lines while the light changes and the water keeps its own time "
).split()


def filler(words: int) -> str:
    return " ".join(WORDS[i % len(WORDS)] for i in range(words))


def ask(base: str, text: str, max_tokens: int) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    tim = out.get("timings", {})
    use = out.get("usage", {})
    detail = use.get("prompt_tokens_details", {}) or {}
    return {
        "wall": time.perf_counter() - t0,
        "prompt": use.get("prompt_tokens", 0),
        "cached": detail.get("cached_tokens", tim.get("prefill_cached_tokens", 0)),
        "ttft": tim.get("ttft_ms", 0) / 1000.0,
        "prefill": tim.get("prefill_tok_s", 0.0),
    }


def show(label: str, row: dict) -> None:
    print(f"{label:>10} wall {row['wall']:7.2f}s prompt {row['prompt']:6d} "
          f"cached {row['cached']:6d} ttft {row['ttft']:7.2f}s "
          f"prefill {row['prefill']:8.1f} tok/s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8120)
    parser.add_argument("--words", type=int, default=30000)
    parser.add_argument("--grow", type=int, default=1500)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--base", default=None)
    args = parser.parse_args()
    base = args.base or os.environ.get(
        "DS4_BASE", f"http://127.0.0.1:{args.port}/v1")

    cold = HEAD + filler(args.words)
    grown = HEAD + filler(args.words + args.grow)

    show("cold", ask(base, cold, args.tokens))
    show("grow", ask(base, grown, args.tokens))
    show("resend", ask(base, grown, args.tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
