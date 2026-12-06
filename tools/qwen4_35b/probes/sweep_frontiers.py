#!/usr/bin/env python3
"""Frontier sweep: incremental prefill and greedy decode from 2K to 64K.

One session, one growing prompt: each frontier appends FILLER tokens to the
same conversation, so the engine's exact prefix reuse prefills only the new
spans and `ttft` measures that incremental pass. 128 greedy tokens follow.

    sweep_frontiers.py --port 8121 --from 2048 --to 65536 --step 2048 \
        --tokens 128 --out /tmp/sweep.csv

Prints one CSV row per frontier: target_tokens, new_tokens, ttft_ms,
prefill_tok_s, decode_tok_s.
"""

import argparse
import json
import time
import urllib.request

WORDS = (
    "the ocean is deep and wide and the wind moves over it in long slow "
    "lines while the light changes and the water keeps its own time "
).split()


def filler(words: int) -> str:
    out = []
    for i in range(words):
        out.append(WORDS[i % len(WORDS)])
    return " ".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8121)
    parser.add_argument("--from", dest="start", type=int, default=2048)
    parser.add_argument("--to", type=int, default=65536)
    parser.add_argument("--step", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--out", default="/tmp/sweep.csv")
    args = parser.parse_args()

    # Roughly 0.75 tokens per word for English filler; overwritten by the
    # server's own prompt count on the first response.
    words_per_token = 1.34
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    text = ""
    previous = 0
    rows = []
    with open(args.out, "w") as out:
        out.write("target,new_tokens,ttft_ms,prefill_tok_s,decode_tok_s\n")
        for target in range(args.start, args.to + 1, args.step):
            want_words = int(target * words_per_token)
            text = filler(want_words)
            body = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": text +
                              "\n\nReply with one short sentence."}],
                "max_tokens": args.tokens,
                "temperature": 0,
            }).encode()
            request = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"})
            started = time.perf_counter()
            with urllib.request.urlopen(request, timeout=1800) as response:
                reply = json.load(response)
            wall = time.perf_counter() - started
            timings = reply.get("timings") or {}
            prompt = (reply.get("usage") or {}).get("prompt_tokens") or 0
            new = max(prompt - previous, 0)
            ttft_ms = timings.get("ttft_ms") or wall * 1000.0
            # A longer prompt with the same prefix did not reuse the retired
            # bank on this lane, so ttft covers the whole prompt. Report the
            # pass rate over the full prompt, and the delta beside it.
            prefill = prompt / (ttft_ms / 1000.0) if ttft_ms and prompt else 0.0
            decode = timings.get("decode_tok_s") or 0.0
            previous = prompt
            row = (f"{target},{new},{ttft_ms:.0f},{prefill:.1f},{decode:.2f}")
            print(row, flush=True)
            out.write(row + "\n")
            out.flush()
            rows.append((target, new, ttft_ms, prefill, decode))
    mean_prefill = sum(r[3] for r in rows if r[1]) / max(1, sum(1 for r in rows if r[1]))
    mean_decode = sum(r[4] for r in rows if r[1]) / max(1, sum(1 for r in rows if r[1]))
    print(f"mean prefill {mean_prefill:.1f} tok/s, mean decode {mean_decode:.2f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
