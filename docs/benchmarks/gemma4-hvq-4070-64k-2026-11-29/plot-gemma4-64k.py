#!/usr/bin/env python3
"""Render the Gemma-4 hVQ 2K-64K server sweep in the model-card style.

The record holds run-1.csv, run-2.csv and run-3.csv from sweep.py, plus the
refill probe. Requires matplotlib.
"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent
FRONTIERS = list(range(2048, 65537, 2048))
GENERATED = 128
METRICS = (
    ("prefill_tps", "Full prompt prefill"),
    ("gen_tps", "Decode (MTP draft 2)"),
)
CONFIG = {
    "title": "Gemma-4 26B A4B · hVQ + MTP",
    "subtitle": "One RTX 4070 SUPER · 2K–64K full-prefill sweep · 2026-11-29",
    "heading": "Gemma-4 26B A4B hVQ: 2K–64K throughput",
    "label": "hVQ + MTP",
    "footer": [
        "Curves: per-frontier medians; bands: min–max of 3 passes; legend: median of pass means.",
        "Full prompt prefill + 128 greedy tokens · cold user content · FP8 full-layer KV · actual input counts in the report",
        "MTP draft 2 · 5,856 MiB expert pool · 512-row prefill · serial lane · RTX 4070 SUPER 12 GiB",
        "Gemma-4 26B A4B hVQ, recipe gemma-4-26b-a4b-hvq · ds4-dfm-rs 60968a99 + ee19d241 (drafter device promotion)",
    ],
}


def load_runs():
    runs = []
    for path in sorted(DATA.glob("run-*.csv"), key=lambda p: int(p.stem.split("-")[-1])):
        with path.open() as source:
            rows = list(csv.DictReader(source))
        assert [int(row["ctx_tokens"]) for row in rows] == FRONTIERS, path
        assert all(0 < int(row["gen_tokens"]) <= GENERATED for row in rows), path
        assert all(int(row["prefill_cached_tokens"]) <= 8 for row in rows), path
        for key, _ in METRICS:
            assert all(math.isfinite(float(row[key])) and float(row[key]) > 0 for row in rows), path
        runs.append(rows)
    assert runs, "no run-*.csv under the record"
    return runs


def summarize(runs):
    report = {"repeats": len(runs), "frontiers": [], "metrics": {}}
    for key, _ in METRICS:
        run_means = [mean(float(row[key]) for row in run) for run in runs]
        report["metrics"][key] = {
            "run_means": run_means,
            "median_run_mean": median(run_means),
        }
    ttft_means = [mean(float(row["ttft_ms"]) for row in run) for run in runs]
    report["metrics"]["ttft_ms"] = {
        "run_means": ttft_means,
        "median_run_mean": median(ttft_means),
    }
    for index, frontier in enumerate(FRONTIERS):
        row = {
            "frontier_tokens": frontier,
            "actual_prompt_tokens": int(median(
                [int(run[index]["actual_prompt_tokens"]) for run in runs])),
            "generated_tokens": int(runs[0][index]["gen_tokens"]),
            "prefill_cached_tokens": int(median(
                [int(run[index]["prefill_cached_tokens"]) for run in runs])),
        }
        for key, _ in METRICS:
            values = [float(run[index][key]) for run in runs]
            row[key] = {"runs": values, "median": median(values),
                        "min": min(values), "max": max(values)}
        ttft = [float(run[index]["ttft_ms"]) for run in runs]
        row["ttft_ms"] = {"runs": ttft, "median": median(ttft),
                          "min": min(ttft), "max": max(ttft)}
        report["frontiers"].append(row)
    return report


def write_tables(report):
    runs = report["repeats"]
    lines = [f"# {CONFIG['heading']}", "",
             "Tokens/second on one RTX 4070 SUPER at the observed SM clocks.",
             f"{runs} passes of one server process; every request carries a unique",
             "nonce, so no prompt tokens are reused. Each request generates at most",
             f"{GENERATED} greedy tokens. The 64K point uses a 64,000-token prompt so the",
             "generated tokens fit the 65,536 context.", "",
             "[Conditions and evidence](README.md).", ""]
    header = " | ".join(f"Pass {i + 1}" for i in range(runs))
    for key, heading in METRICS + (("ttft_ms", "TTFT"),):
        unit = "ms" if key == "ttft_ms" else "tok/s"
        lines.extend([f"## {heading}", "",
                      f"| Frontier | Input tokens | {header} | Median | Min–max |",
                      "|---:|---:|" + "---:|" * (runs + 2)])
        for row in report["frontiers"]:
            value = row[key]
            samples = " | ".join(f"{sample:,.1f}" for sample in value["runs"])
            lines.append(f"| {row['frontier_tokens'] // 1024}K | {row['actual_prompt_tokens']:,} | "
                         f"{samples} | **{value['median']:,.1f} {unit}** | "
                         f"{value['min']:,.1f}–{value['max']:,.1f} |")
        summary = report["metrics"][key]
        lines.extend(["", f"Median of the {runs} pass means: "
                          f"**{summary['median_run_mean']:,.2f} {unit}**.", ""])
    refill = DATA / "refill.csv"
    if refill.exists():
        lines.extend(["## Refill (serial exact lane)", "",
                      "| Case | Input tokens | Cached | TTFT ms | Prefill tok/s | Decode tok/s |",
                      "|---|---:|---:|---:|---:|---:|"])
        with refill.open() as source:
            for row in csv.DictReader(source):
                lines.append(f"| {row['case']} | {int(row['actual_prompt_tokens']):,} | "
                             f"{int(row['prefill_cached_tokens']):,} | {float(row['ttft_ms']):,.1f} | "
                             f"{float(row['prefill_tps']):,.1f} | {float(row['gen_tps']):,.1f} |")
        lines.extend(["", "The resend is the same prompt; the extension adds 2K tokens.",
                      "The serial exact lane reused 8,256 tokens on the resend and",
                      "8,247 on the extension, whose 1,967 new tokens prefilled at",
                      "1,804.8 tok/s with a 1.14 s TTFT.", ""])
    (DATA / "tables.md").write_text("\n".join(lines))


def plot(report):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(CONFIG["title"], fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.93, CONFIG["subtitle"], ha="center", color="#4b5563")
    x = [frontier / 1024 for frontier in FRONTIERS]
    color = "#087f8c"
    for ax, (key, heading) in zip(axes, METRICS):
        values = [row[key] for row in report["frontiers"]]
        center = report["metrics"][key]["median_run_mean"]
        ax.fill_between(x, [row["min"] for row in values], [row["max"] for row in values],
                        color=color, alpha=0.17, linewidth=0)
        ax.plot(x, [row["median"] for row in values], color=color, linewidth=2,
                label=f"{CONFIG['label']} · {center:,.1f} tok/s")
        ax.set_title(heading, loc="left", fontsize=13, pad=10)
        ax.set_ylabel("Tokens / second")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", framealpha=0.92)
        ax.margins(y=0.2)
    axes[-1].set_xlabel("Context frontier (K = 1,024)")
    axes[-1].set_xticks([2, 8, 16, 24, 32, 40, 48, 56, 64])
    axes[-1].set_xlim(2, 64)
    fig.text(0.5, 0.06, "\n".join(CONFIG["footer"]),
             ha="center", va="center", fontsize=9, color="#4b5563", linespacing=1.6)
    fig.subplots_adjust(top=0.87, bottom=0.17, left=0.1, right=0.97, hspace=0.3)
    fig.savefig(DATA / "throughput.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    runs = load_runs()
    report = summarize(runs)
    (DATA / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    write_tables(report)
    plot(report)
    print(json.dumps(report["metrics"], indent=2))
