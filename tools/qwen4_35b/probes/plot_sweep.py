#!/usr/bin/env python3
"""Render the 2K-64K frontier sweep as the repository's throughput chart.

    plot_sweep.py --csv sweep.csv --png assets/qwen4-2k-64k-throughput.png \
        --svg assets/qwen4-2k-64k-throughput.svg --label "DGX Spark, 256K, Q4_K, MTP draft 2"

Two panels share the x axis: incremental prefill tok/s and greedy decode tok/s.
The subtitle states the protocol, because a curve without it is not evidence.
"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--png", required=True)
    parser.add_argument("--svg", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--title", default="Qwen4-35B-A3B Mixed-Quant SSD-PLE: 2K-64K frontier sweep")
    args = parser.parse_args()

    target, prefill, decode = [], [], []
    with open(args.csv) as handle:
        for row in csv.DictReader(handle):
            if not row["new_tokens"] or int(row["new_tokens"]) <= 0:
                continue
            target.append(int(row["target"]) / 1024)
            prefill.append(float(row["prefill_tok_s"]))
            decode.append(float(row["decode_tok_s"]))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    top.plot(target, prefill, color="#1f6feb", marker="o", markersize=3, linewidth=1.6)
    top.set_ylabel("incremental prefill (tok/s)")
    top.set_title(args.title, fontsize=12, loc="left")
    top.grid(alpha=0.25)

    bottom.plot(target, decode, color="#d29922", marker="o", markersize=3, linewidth=1.6)
    bottom.set_ylabel("greedy decode (tok/s)")
    bottom.set_xlabel("context frontier (K tokens)")
    bottom.grid(alpha=0.25)

    subtitle = args.label or ""
    if subtitle:
        fig.text(0.01, 0.005, subtitle, fontsize=8, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.png, dpi=150)
    fig.savefig(args.svg)
    mean_p = sum(prefill) / max(1, len(prefill))
    mean_d = sum(decode) / max(1, len(decode))
    print(f"{len(target)} frontiers, mean prefill {mean_p:.1f} tok/s, mean decode {mean_d:.2f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
