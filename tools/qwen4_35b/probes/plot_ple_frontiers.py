#!/usr/bin/env python3
"""Render BF16-vs-FP8 PLE frontier sweeps as one card chart.

Each --bf16/--fp8 argument takes one or more per-run CSVs from
sweep_frontiers.py (repeat the flag or pass a glob). Curves are per-frontier
medians across runs; bands are the observed min-max, so a single lucky run
cannot flatten the shape.

    plot_ple_frontiers.py \
        --bf16 'out/rtx4070-bf16-run*.csv' --fp8 'out/rtx4070-fp8-run*.csv' \
        --host "RTX 4070 SUPER / AD104" --date 2026-12-06 \
        --shape "131K, chunk 1024, q8_0 KV, PLE cache 512 MiB, 10 workers" \
        --png assets/qwen4-2k-64k-rtx4070.png --svg assets/qwen4-2k-64k-rtx4070.svg
"""

import argparse
import csv
import glob
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BF16 = "#6b7280"
FP8 = "#0f766e"


def read_run(path):
    """Return {target: (prompt, prefill, decode)} for one sweep CSV."""
    rows = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            if not row["new_tokens"] or int(row["new_tokens"]) <= 0:
                continue
            target = int(row["target"])
            prompt = int(row.get("prompt") or target)
            rows[target] = (prompt,
                            float(row["prefill_tok_s"]),
                            float(row["decode_tok_s"]))
    return rows


def load(paths):
    runs = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            run = read_run(path)
            if run:
                runs.append(run)
    if not runs:
        raise SystemExit(f"no sweep rows under {paths}")
    return runs


def median(values):
    return statistics.median(values)


def band(runs, index):
    """Per-target median, min and max across runs, x in K tokens."""
    targets = sorted(set.intersection(*(set(r) for r in runs)))
    xs = [median([r[t][0] for r in runs]) / 1024 for t in targets]
    mid = [median([r[t][index] for r in runs]) for t in targets]
    low = [min(r[t][index] for r in runs) for t in targets]
    high = [max(r[t][index] for r in runs) for t in targets]
    means = [statistics.mean(r[t][index] for t in r) for r in runs]
    return xs, mid, low, high, median(means)


def draw(ax, runs, index, color, label, unit):
    xs, mid, low, high, run_mean = band(runs, index)
    ax.plot(xs, mid, color=color, linewidth=1.8, label=f"{label} · {run_mean:,.1f} {unit}")
    ax.fill_between(xs, low, high, color=color, alpha=0.16, linewidth=0)
    ax.grid(alpha=0.22)
    return run_mean


def gain(bf16, fp8):
    return (fp8 / bf16 - 1.0) * 100.0 if bf16 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16", nargs="+", required=True)
    parser.add_argument("--fp8", nargs="+", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--png", required=True)
    parser.add_argument("--svg", required=True)
    args = parser.parse_args()

    bf16 = load(args.bf16)
    fp8 = load(args.fp8)
    if len(bf16) != len(fp8):
        print(f"warning: {len(bf16)} BF16 runs against {len(fp8)} FP8 runs")

    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.titlesize": 11})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.2, 8.0), sharex=True)
    fig.subplots_adjust(top=0.83, bottom=0.16, left=0.09, right=0.97, hspace=0.32)

    fig.suptitle("Qwen4-35B-A3B · Q4_K + SSD-PLE", fontsize=17, y=0.965)
    fig.text(0.5, 0.925, f"One {args.host} · 2K–64K card protocol · {args.date}",
             ha="center", fontsize=10.5, color="#444444")

    p_bf16 = draw(top, bf16, 1, BF16, "BF16 PLE", "tok/s")
    p_fp8 = draw(top, fp8, 1, FP8, "FP8 PLE", "tok/s")
    top.set_title(f"Incremental prefill · FP8 +{gain(p_bf16, p_fp8):.1f}%",
                  loc="left", pad=8)
    top.set_ylabel("Tokens / second")
    top.legend(loc="lower right", frameon=True)

    d_bf16 = draw(bottom, bf16, 2, BF16, "BF16 PLE", "tok/s")
    d_fp8 = draw(bottom, fp8, 2, FP8, "FP8 PLE", "tok/s")
    bottom.set_title(f"Decode (MTP draft 2) · FP8 +{gain(d_bf16, d_fp8):.1f}%",
                     loc="left", pad=8)
    bottom.set_ylabel("Tokens / second")
    bottom.set_xlabel("Context tokens (K = 1,024)")
    bottom.legend(loc="lower right", frameon=True)
    xs = band(bf16, 1)[0] + band(fp8, 1)[0]
    bottom.set_xlim(min(xs) - 1, max(xs) + 1)
    ticks = [2, 8, 16, 24, 32, 40, 48, 56, 64]
    bottom.set_xticks([t for t in ticks if t <= max(xs) + 1])

    caption = [
        f"Curves: per-frontier medians; bands: observed min–max of {len(bf16)} fresh runs.",
        f"Legend: median of run means. 2,048-token incremental prefill + 128 greedy",
        f"tokens per frontier. Same binary and main GGUF · {args.shape}.",
    ]
    if args.note:
        caption.append(args.note)
    fig.text(0.09, 0.045, "\n".join(caption), fontsize=8.2, color="#555555")

    fig.savefig(args.png, dpi=150)
    fig.savefig(args.svg)

    print(f"prefill BF16 {p_bf16:,.1f} FP8 {p_fp8:,.1f} "
          f"({gain(p_bf16, p_fp8):+.1f}%)")
    print(f"decode  BF16 {d_bf16:,.2f} FP8 {d_fp8:,.2f} "
          f"({gain(d_bf16, d_fp8):+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
