#!/usr/bin/env python3
"""Agent-shaped reuse: turn 1, then turn 2 resends the assistant reply.

Turn 2a sends the assistant content only, 2b adds reasoning_content, 2c
repeats turn 1 exactly. A cached hit here is what an agent client gets on
its next turn; a miss means every turn re-prefills the whole conversation.

    probe_turns.py --port 8120 --words 12000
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


def ask(base: str, messages: list, max_tokens: int = 16) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": messages,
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
    row = {
        "wall": time.perf_counter() - t0,
        "prompt": use.get("prompt_tokens", 0),
        "cached": detail.get("cached_tokens", tim.get("prefill_cached_tokens", 0)),
        "ttft": tim.get("ttft_ms", 0) / 1000.0,
    }
    return {"row": row, "message": out["choices"][0]["message"]}


def show(label: str, row: dict) -> None:
    print(f"{label:>10} wall {row['wall']:7.2f}s prompt {row['prompt']:6d} "
          f"cached {row['cached']:6d} ttft {row['ttft']:7.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8120)
    parser.add_argument("--words", type=int, default=12000)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--base", default=None)
    args = parser.parse_args()
    base = args.base or os.environ.get(
        "DS4_BASE", f"http://127.0.0.1:{args.port}/v1")

    first = [{"role": "user", "content": HEAD + filler(args.words)}]
    cold = ask(base, first, args.tokens)
    show("turn1", cold["row"])
    content = cold["message"].get("content") or ""
    reasoning = cold["message"].get("reasoning_content") or ""
    print(f"{'':>10} content {len(content)}b reasoning {len(reasoning)}b")

    follow = {"role": "user", "content": "Name that body of water in one word."}
    show("turn2a", ask(base, first + [
        {"role": "assistant", "content": content}, follow])["row"])
    show("turn2b", ask(base, first + [
        {"role": "assistant", "content": content,
         "reasoning_content": reasoning}, follow])["row"])
    show("turn2c", ask(base, first, args.tokens)["row"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
