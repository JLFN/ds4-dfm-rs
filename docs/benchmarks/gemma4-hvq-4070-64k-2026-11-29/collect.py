#!/usr/bin/env python3
"""Collect the Gemma-4 26B A4B hVQ 2K-64K full-prompt sweep on one 12 GiB card.

One fresh ds4-bench process per frontier and pass, so every request prefills
its whole prompt with zero reuse. Writes run-{pass}.csv in the schema the
plot script reads, plus clocks.csv from nvidia-smi around each request.

usage:
  collect.py --bin /data/ds4-mma-4070/ds4-bench \
             --model /app/hvq/work/release-hvq \
             --corpus speed-bench/promessi_sposi.txt --out .
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

FRONTIERS = list(range(2048, 65537, 2048))
FIELDS = ["ctx_tokens", "prefill_tokens", "prefill_cached_tokens", "prefill_tps",
          "gen_tokens", "gen_tps", "first_token_sec", "kvcache_bytes"]


def clocks():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip()
    return [float(x) for x in out.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--tok", type=int, default=32)
    ap.add_argument("--pool", default="4.3GB")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ,
               DS4_GEMMA4_PREFILL_CHUNK=str(args.chunk),
               DS4_GEMMA4_Q8_DOWN_TOK=str(args.tok))

    with (out / "clocks.csv").open("w", newline="") as clock_file:
        clock_writer = csv.writer(clock_file)
        clock_writer.writerow(["utc", "pass", "ctx", "sm_mhz", "mem_mhz", "temp_c", "power_w"])
        for run in range(1, args.runs + 1):
            with (out / f"run-{run}.csv").open("w", newline="") as run_file:
                writer = csv.DictWriter(run_file, fieldnames=FIELDS)
                writer.writeheader()
                for ctx in FRONTIERS:
                    tmp = out / f"tmp-{run}-{ctx}.csv"
                    cmd = [args.bin, "--cuda", "-m", args.model,
                           "--prompt-file", args.corpus,
                           "--ctx-start", str(ctx), "--ctx-max", str(ctx),
                           "--gen-tokens", str(args.gen),
                           "--ssd-streaming", "--ssd-streaming-cache-experts", args.pool,
                           "--csv", str(tmp)]
                    log = out / f"run-{run}-{ctx}.log"
                    started = time.time()
                    with log.open("w") as handle:
                        proc = subprocess.run(cmd, env=env, stdout=handle,
                                              stderr=subprocess.STDOUT)
                    if proc.returncode:
                        sys.exit(f"pass {run} ctx {ctx} exit {proc.returncode}; see {log}")
                    row = list(csv.DictReader(tmp.open()))[-1]
                    writer.writerow({
                        "ctx_tokens": ctx,
                        "prefill_tokens": row["prefill_tokens"],
                        "prefill_cached_tokens": 0,
                        "prefill_tps": row["prefill_tps"],
                        "gen_tokens": row["gen_tokens"],
                        "gen_tps": row["gen_tps"],
                        "first_token_sec": row["first_token_sec"],
                        "kvcache_bytes": row["kvcache_bytes"],
                    })
                    run_file.flush()
                    clock_writer.writerow(
                        [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), run, ctx] +
                        [f"{x:g}" for x in clocks()])
                    print(f"pass {run} {ctx}: prefill {float(row['prefill_tps']):.1f} "
                          f"decode {float(row['gen_tps']):.2f} "
                          f"({time.time() - started:.0f}s)", flush=True)
                    tmp.unlink()
    print("done")


if __name__ == "__main__":
    main()
