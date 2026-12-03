#!/usr/bin/env python3
"""Two-build frontier chart for the Gemma-4 26B A4B hVQ 12 GiB E4M3 lane.

The published chart (throughput-fp8-128k.png on the model card) is the
2K-128K sweep: full prompt per request, MTP draft 2 from the device, E4M3
full-layer rows, a 4,096 MiB expert pool and a 1,024-row chunk. This script
draws that lane twice, plus the per-frontier change, so a difference is
visible even when the two builds overlap. Dependency-free SVG, following
speed-bench/plot_speed.py.

  --base  the published record's passes (rtx4070_super_..._1..3.csv)
  --new   this build's passes, same protocol

Each point is the median across passes at that frontier, which is the
statistic the record and the model card quote. Decode dips are MTP draft
acceptance on that continuation, not a kernel change.

Usage:
  plot_fp8_128k_compare.py \\
      --base speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_1.csv ... \\
      --new speed-bench/rtx4070_super_gemma4_hvq_fp8_lazy_f7c65606.csv \\
      -o speed-bench/rtx4070_fp8_128k_lazy_logits.svg
"""
import argparse
import csv
import html
import math
import statistics
from pathlib import Path

BASE_COLOR = "#94a3b8"
PREFILL_COLOR = "#2563eb"
DECODE_COLOR = "#dc2626"
TEXT = "#1f2933"
MUTED = "#64748b"
GRID = "#e2e8f0"
AXIS = "#334155"
GAIN = "#15803d"
LOSS = "#b91c1c"


def nice_ceil(value):
    if value <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 2.5, 3, 4, 5, 10):
        if value / mag <= step:
            return step * mag
    return 10 * mag


def ticks(lo, hi, target=5):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = 10 * mag
    for cand in (1, 2, 2.5, 5, 10):
        if raw / mag <= cand:
            step = cand * mag
            break
    out, tick = [], math.ceil(lo / step) * step
    while tick <= hi + step * 0.001:
        out.append(round(tick, 10))
        tick += step
    return out


def load(paths):
    """Frontier -> (prefill, decode) medians across every pass given.

    A record CSV is a whole sweep in one file; a fresh sweep may also arrive
    as one file per frontier, so the passes are unioned rather than
    intersected and the median is taken per frontier over whatever passes
    report it.
    """
    seen = {}
    passes = 0
    for path in paths:
        rows = {}
        with open(path) as handle:
            for row in csv.DictReader(handle):
                rows[int(row["ctx_tokens"])] = (float(row["prefill_tps"]),
                                                float(row["gen_tps"]))
        if not rows:
            continue
        passes += 1
        for ctx, values in rows.items():
            seen.setdefault(ctx, []).append(values)
    if not seen:
        raise SystemExit("no CSV rows in the given files")
    frontiers = sorted(seen)
    return (frontiers,
            [statistics.median(v[0] for v in seen[c]) for c in frontiers],
            [statistics.median(v[1] for v in seen[c]) for c in frontiers])


def fmt_ctx(value):
    return f"{value // 1024}K" if value >= 1024 else str(int(value))


def fmt_tick(value):
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.0f}"
    return f"{value:g}"


def x_at(idx, count, panel, offset=0.0):
    """Equal spacing per frontier: the published chart is categorical too.

    `offset` nudges a series inside its slot so two overlapping builds both
    show their markers instead of one hiding the other.
    """
    return panel["left"] + (idx + 0.5 + offset) / count * panel["w"]


def y_at(value, panel):
    return panel["top"] + panel["h"] - value / panel["span"] * panel["h"]


def series_path(values, panel, count, offset=0.0):
    return " ".join(f"{x_at(i, count, panel, offset):.2f},{y_at(v, panel):.2f}"
                    for i, v in enumerate(values))


def markers(values, panel, count, color, shape="o", size=4.0, offset=0.0):
    out = []
    for i, v in enumerate(values):
        cx, cy = x_at(i, count, panel, offset), y_at(v, panel)
        if shape == "s":
            out.append(f'<rect x="{cx - size:.2f}" y="{cy - size:.2f}" '
                       f'width="{2 * size:.2f}" height="{2 * size:.2f}" '
                       f'fill="#ffffff" stroke="{color}" stroke-width="1.8"/>')
        else:
            out.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{size:.2f}" '
                       f'fill="#ffffff" stroke="{color}" stroke-width="1.8"/>')
    return out


def render(panels, frontiers, series, delta, title, footnote,
           width=1240, height=500):
    left, top, bottom = 88, 118, height - 84
    gap = 44
    panel_w = (width - left - 56 - 2 * gap) / 3
    plot_h = bottom - top
    count = len(frontiers)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        f".title {{ font-size: 18px; font-weight: 700; fill: {TEXT}; }}",
        f".panel {{ font-size: 12.5px; font-weight: 700; fill: {TEXT}; }}",
        f".axis {{ font-size: 11px; font-weight: 600; fill: {AXIS}; }}",
        f".tick {{ font-size: 10.5px; fill: {MUTED}; }}",
        f".legend {{ font-size: 11.5px; font-weight: 600; fill: {TEXT}; }}",
        f".note {{ font-size: 10.5px; fill: #475569; }}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text class="title" x="{width / 2:.0f}" y="30" text-anchor="middle">'
        f'{html.escape(title)}</text>',
    ]

    # Legend, centred under the title and clear of every panel.
    labels = [(label, color, dash, shape) for label, color, dash, shape, _ in series]
    widths = [30 + 6.6 * len(label) + 22 for label, *_ in labels]
    lx = (width - sum(widths)) / 2
    for (label, color, dash, shape), w in zip(labels, widths):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx:.1f}" y1="60" x2="{lx + 26:.1f}" y2="60" '
                     f'stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        if shape == "s":
            parts.append(f'<rect x="{lx + 9:.1f}" y="56" width="8" height="8" '
                         f'fill="#ffffff" stroke="{color}" stroke-width="1.8"/>')
        else:
            parts.append(f'<circle cx="{lx + 13:.1f}" cy="60" r="4" fill="#ffffff" '
                         f'stroke="{color}" stroke-width="1.8"/>')
        parts.append(f'<text class="legend" x="{lx + 33:.1f}" y="64">'
                     f'{html.escape(label)}</text>')
        lx += w

    specs = [
        ("Prefill", "prefill t/s", [s[4][1] for s in series], None),
        ("Decode (greedy generation)", "decode t/s", [s[4][2] for s in series], None),
        ("Change vs published record", "%", None, delta),
    ]

    for index, (heading, ylabel, curves, change) in enumerate(specs):
        panel = {"left": left + index * (panel_w + gap), "top": top,
                 "w": panel_w, "h": plot_h}

        if change is None:
            values = [v for curve in curves for v in curve]
            span = nice_ceil(max(values) * 1.10)
            lo = 0.0
        else:
            reach = max(1.0, max(abs(v) for pair in change for v in pair) * 1.35)
            span = math.ceil(reach) * 2 if reach > 3 else 6.0
            lo = -span / 2
        panel["span"] = span
        panel["lo"] = lo

        def yv(value, panel=panel):
            return panel["top"] + panel["h"] - (value - panel["lo"]) / panel["span"] * panel["h"]

        parts.append(f'<text class="panel" x="{panel["left"] + panel_w / 2:.0f}" '
                     f'y="{top - 22}" text-anchor="middle">{html.escape(heading)}</text>')

        for tick in ticks(lo, lo + span):
            y = yv(tick)
            weight = "1.4" if abs(tick) < 1e-9 else "1"
            colour = AXIS if abs(tick) < 1e-9 else GRID
            parts.append(f'<line x1="{panel["left"]:.2f}" y1="{y:.2f}" '
                         f'x2="{panel["left"] + panel_w:.2f}" y2="{y:.2f}" '
                         f'stroke="{colour}" stroke-width="{weight}"/>')
            parts.append(f'<text class="tick" x="{panel["left"] - 8:.2f}" '
                         f'y="{y + 3.5:.2f}" text-anchor="end">{fmt_tick(tick)}</text>')

        for i, ctx in enumerate(frontiers):
            x = x_at(i, count, panel)
            parts.append(f'<text class="tick" x="{x:.2f}" y="{bottom + 18}" '
                         f'text-anchor="middle">{fmt_ctx(ctx)}</text>')

        parts.append(f'<line x1="{panel["left"]:.2f}" y1="{top}" '
                     f'x2="{panel["left"]:.2f}" y2="{bottom}" stroke="{AXIS}" '
                     f'stroke-width="1.2"/>')
        parts.append(f'<line x1="{panel["left"]:.2f}" y1="{bottom}" '
                     f'x2="{panel["left"] + panel_w:.2f}" y2="{bottom}" '
                     f'stroke="{AXIS}" stroke-width="1.2"/>')
        parts.append(f'<text class="axis" x="{panel["left"] - 50:.0f}" '
                     f'y="{top + plot_h / 2:.0f}" text-anchor="middle" '
                     f'transform="rotate(-90 {panel["left"] - 50:.0f} '
                     f'{top + plot_h / 2:.0f})">{html.escape(ylabel)}</text>')

        if change is None:
            for order, (label, color, dash, shape, values) in enumerate(series):
                curve = values[1] if heading == "Prefill" else values[2]
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                offset = (order - (len(series) - 1) / 2) * 0.16
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2"'
                             f'{dash_attr} stroke-linejoin="round" opacity="0.85" '
                             f'points="{series_path(curve, panel, count, offset)}"/>')
                parts.extend(markers(curve, panel, count, color, shape, offset=offset))
        else:
            for i, (pref_pct, dec_pct) in enumerate(change):
                x = x_at(i, count, panel)
                half = panel_w / count * 0.30
                for value, colour in ((pref_pct, PREFILL_COLOR),
                                      (dec_pct, DECODE_COLOR)):
                    y0, y1 = yv(0.0), yv(value)
                    top_y, height_y = min(y0, y1), abs(y1 - y0)
                    parts.append(f'<rect x="{x - half if value is pref_pct else x + 2:.2f}" '
                                 f'y="{top_y:.2f}" width="{half - 2:.2f}" '
                                 f'height="{max(height_y, 0.8):.2f}" fill="{colour}" '
                                 f'opacity="0.85"/>')
            for i, (pref_pct, dec_pct) in enumerate(change):
                x = x_at(i, count, panel)
                for value in (pref_pct, dec_pct):
                    parts.append(f'<text class="tick" x="{x + (panel_w / count) * 0.15:.2f}" '
                                 f'y="{yv(value) - 4:.2f}" text-anchor="middle">'
                                 f'{value:+.1f}</text>')

    parts.append(f'<text class="axis" x="{width / 2:.0f}" y="{height - 44}" '
                 f'text-anchor="middle">context tokens (full prompt per request)</text>')
    # The note wraps to two lines: it carries the protocol and the medians.
    words, line, lines = footnote.split(" "), [], []
    for word in words:
        trial = " ".join(line + [word])
        if len(trial) > 165:
            lines.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    lines.append(" ".join(line))
    for index, text in enumerate(lines[:2]):
        parts.append(f'<text class="note" x="{width / 2:.0f}" y="{height - 24 + index * 14}" '
                     f'text-anchor="middle">{html.escape(text)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="append", default=[])
    ap.add_argument("--new", action="append", default=[])
    ap.add_argument("--base-label", default="published record")
    ap.add_argument("--new-label", default="this build")
    ap.add_argument("--title", default="Gemma-4 26B A4B hVQ on one RTX 4070 SUPER "
                                       "— E4M3 2K-128K lane, MTP draft 2")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    if not args.base and not args.new:
        raise SystemExit("give --base, --new, or both")

    base = load(args.base) if args.base else None
    new = load(args.new) if args.new else None
    reference = base or new

    series = []
    if base:
        series.append((args.base_label, BASE_COLOR, "7 5", "s", base))
    if new:
        series.append((args.new_label, "#111827", "", "o", new))

    delta, summary = [], ""
    if base and new:
        common = [c for c in base[0] if c in new[0]]
        for ctx in common:
            bp, bd = base[1][base[0].index(ctx)], base[2][base[0].index(ctx)]
            np_, nd = new[1][new[0].index(ctx)], new[2][new[0].index(ctx)]
            delta.append(((np_ / bp - 1) * 100, (nd / bd - 1) * 100))
        dp = statistics.median(d[0] for d in delta)
        dd = statistics.median(d[1] for d in delta)
        summary = (f"  Median change: prefill {dp:+.1f}%, decode {dd:+.1f}%. "
                   f"Blue bars are prefill, red decode.")

    footnote = ("Full prompt per request, zero reused tokens, 128 greedy tokens, "
                "MTP draft 2 from device. Points are medians across passes; the "
                "record's own machine, clocks unpinned. Decode dips are draft "
                "acceptance, not kernel changes." + summary)

    frontiers = reference[0]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(frontiers, series, delta, frontiers, footnote)
                    if False else
                    render(None, frontiers, series, delta, args.title, footnote),
                    encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
