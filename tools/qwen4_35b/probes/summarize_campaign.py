#!/usr/bin/env python3
"""Summarize a Qwen4-35B frontier campaign: per-frontier medians over runs.

Reads sweep-{bf16,fp8}-run*.csv as written by spark_campaign.sh and
sweep_frontiers.py. Rows whose new_tokens is zero are the cold or
fully-cached ones and carry no prefill rate, so they are dropped.

usage:
    ./summarize_campaign.py ~/qwen4-measure/2026-12-06
"""
import csv
import glob
import statistics
import sys


def read_run(path):
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["new_tokens"]) <= 0:
                continue
            rows[int(row["target"])] = row
    return rows


def median(values):
    return int(statistics.median(values))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    for variant in ("bf16", "fp8"):
        runs = [read_run(p) for p in
                sorted(glob.glob(f"{out}/sweep-{variant}-run*.csv"))]
        runs = [r for r in runs if r]
        if not runs:
            print(f"{variant}: no runs")
            continue
        targets = sorted(set.intersection(*(set(r) for r in runs)))
        pre = [statistics.mean(float(r[t]["prefill_tok_s"]) for t in targets)
               for r in runs]
        dec = [statistics.mean(float(r[t]["decode_tok_s"]) for t in targets)
               for r in runs]
        print(f"\n{variant}: {len(runs)} runs, {len(targets)} frontiers")
        print(f"  run-mean prefill {statistics.median(pre):.1f} tok/s "
              f"(min {min(pre):.1f}, max {max(pre):.1f})")
        print(f"  run-mean decode  {statistics.median(dec):.2f} tok/s "
              f"(min {min(dec):.2f}, max {max(dec):.2f})")
        print("  target  prompt  prefill(med)  min  max   decode(med)  min  max  cached")
        for t in targets:
            p = [float(r[t]["prefill_tok_s"]) for r in runs]
            d = [float(r[t]["decode_tok_s"]) for r in runs]
            c = [int(r[t]["cached"]) for r in runs]
            print(f"  {t:6d}  {int(runs[0][t]['prompt']):6d}  "
                  f"{statistics.median(p):10.1f}  {min(p):.0f}  {max(p):.0f}  "
                  f"{statistics.median(d):10.2f}  {min(d):.1f}  {max(d):.1f}  "
                  f"{median(c)}")


if __name__ == "__main__":
    main()
