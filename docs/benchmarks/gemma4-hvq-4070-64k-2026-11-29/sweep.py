#!/usr/bin/env python3
"""Three full-prompt server sweeps of the Gemma-4 26B A4B hVQ release.

The server must be the launcher at
/app/hvq/work/release-hvq/start-gemma4-hvq.sh with CTX=65536, MTP on draft 2,
FP8 full-layer KV and the 5,856 MiB expert pool. Each request carries a unique
nonce, so the measured prefill is cold user content; only the chat template's
four-token prefix is reused. The 64K point uses a 64,000-token prompt so the
128 generated tokens fit the 65,536 context.
"""
import csv
import json
import time
import urllib.request
from pathlib import Path

SERVER = "http://127.0.0.1:8099/v1/chat/completions"
MODEL = "gemma-4-26b-a4b-hvq"
CORPUS = Path("/data/ds4-dfm-rs/speed-bench/promessi_sposi.txt").read_bytes()
BYTES_PER_TOKEN = 3.44
FRONTIERS = list(range(2048, 65537, 2048))
GEN = 128
RUNS = 3
OUT = Path(__file__).resolve().parent


def post(prompt, max_tokens=GEN):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }).encode()
    request = urllib.request.Request(SERVER, data=body,
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        data = json.load(response)
    wall = time.perf_counter() - started
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "prefill_tokens": int(timings.get("prefill_tokens", usage.get("prompt_tokens", 0))),
        "prefill_cached_tokens": int(timings.get("prefill_cached_tokens", 0)),
        "gen_tokens": int(usage.get("completion_tokens", 0)),
        "prefill_tps": float(timings.get("prefill_tok_s", 0.0)),
        "gen_tps": float(timings.get("decode_tok_s", 0.0)),
        "ttft_ms": float(timings.get("ttft_ms", 0.0)),
        "tok_per_step": float(timings.get("tok_per_step", 0.0)),
        "actual_prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "wall_s": wall,
    }


def make_prompt(run, frontier):
    target = 64000 if frontier >= 65536 else frontier
    nbytes = int(target * BYTES_PER_TOKEN)
    nonce = f"benchmark run {run} frontier {frontier} nonce {time.time_ns()}\n"
    return nonce + CORPUS[:nbytes].decode("utf-8", errors="replace")


def header():
    return ["ctx_tokens", "prefill_tokens", "prefill_cached_tokens", "gen_tokens",
            "prefill_tps", "gen_tps", "ttft_ms", "tok_per_step",
            "actual_prompt_tokens", "wall_s"]


def write_row(path, row):
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def sweep():
    for run in range(1, RUNS + 1):
        path = OUT / f"run-{run}.csv"
        if path.exists():
            path.unlink()
        for frontier in FRONTIERS:
            row = {"ctx_tokens": frontier}
            row.update(post(make_prompt(run, frontier)))
            write_row(path, row)
            print(f"run {run} ctx {frontier:5d} actual {row['actual_prompt_tokens']:6d} "
                  f"prefill {row['prefill_tps']:7.1f} gen {row['gen_tps']:6.1f} "
                  f"ttft {row['ttft_ms'] / 1000:6.2f}s step {row['tok_per_step']:.2f}",
                  flush=True)


def refill():
    path = OUT / "refill.csv"
    if path.exists():
        path.unlink()
    nonce = f"refill probe {time.time_ns()}\n"
    base = nonce + CORPUS[:int(8192 * BYTES_PER_TOKEN)].decode("utf-8", errors="replace")
    extended = nonce + CORPUS[:int(10240 * BYTES_PER_TOKEN)].decode("utf-8", errors="replace")
    for label, text in (("base", base), ("resend", base), ("extended", extended)):
        row = {"case": label}
        row.update(post(text))
        with path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["case"] + header()[1:])
            if path.stat().st_size == 0 or handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(f"refill {label:8s} actual {row['actual_prompt_tokens']:6d} "
              f"cached {row['prefill_cached_tokens']:6d} ttft {row['ttft_ms'] / 1000:6.2f}s "
              f"prefill {row['prefill_tps']:7.1f}", flush=True)


if __name__ == "__main__":
    sweep()
    refill()
