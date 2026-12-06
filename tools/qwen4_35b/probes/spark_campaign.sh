#!/usr/bin/env bash
# Qwen4-35B Spark campaign: per-PLE-variant frontier sweeps, MTP-off probes,
# 8K probes and the 256K window, all against one served lane.
#
# One GPU job at a time: every phase starts and stops its own lane on PORT.
# Evidence lands in OUT:
#   sweep-{bf16,fp8}-run{1,2,3}.csv  2K-64K frontiers, 3 runs each
#   probes.csv                       MTP-off, 8K and 256K rows
#   meta.log                         per-phase start rc, bank line, free RAM
#   campaign.log                     phase timeline, ends CAMPAIGN DONE
#
# usage:
#   ART=$HOME/qwen4-art/MQ-Q4K-SSD-PLE-BF16 \
#   PLE_FP8=$HOME/qwen4-art/PLE-FP8 \
#   OUT=$HOME/qwen4-measure/$(date +%F) ./spark_campaign.sh
#
# References: the frontier sweep is tools/qwen4_35b/probes/sweep_frontiers.py;
# each start uses the lane launcher, so the shape is the published one.
set -uo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SELF/../../.." && pwd)}"
LANE="${LANE:-$HOME/qwen4-art/deploy-linux-aarch64-sm121}"
ART="${ART:-$HOME/qwen4-art/MQ-Q4K-SSD-PLE-BF16}"
PLE_FP8="${PLE_FP8:-$HOME/qwen4-art/PLE-FP8}"
OUT="${OUT:-$HOME/qwen4-measure/$(date +%F)}"
PORT="${PORT:-8121}"
mkdir -p "$OUT"

say() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$OUT/campaign.log"; }

stop_lane() { ( cd "$LANE" && ./start.sh stop ) >/dev/null 2>&1 || true; }

start_lane() {
    local tag="$1"; shift
    stop_lane
    local out rc
    out=$( ( cd "$LANE" && env "$@" ./start.sh start ) 2>&1 )
    rc=$?
    printf '%s start rc=%s\n%s\n' "$tag" "$rc" "$out" >>"$OUT/meta.log"
    if [ "$rc" -ne 0 ]; then
        say "PHASE $tag START FAILED"
        return 1
    fi
    for _ in $(seq 1 240); do
        curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    if ! curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
        say "PHASE $tag NOT READY"
        return 1
    fi
    grep -m1 "expert cache:" "$LANE/run/server.log" | sed 's/^ds4: //' >>"$OUT/meta.log"
    free -g | sed -n '2p' >>"$OUT/meta.log"
    return 0
}

# One greedy request; the first probe after a start warms the PLE cache and is
# reported as-is (it is the cold-start row, not a steady rate).
probe() {
    local tag="$1" body="$2"
    python3 - "$OUT" "$tag" "$body" "$PORT" <<'PY'
import json, sys, time, urllib.request
out, tag, body, port = sys.argv[1:5]
data = open(body, "rb").read()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=data, headers={"Content-Type": "application/json"})
started = time.perf_counter()
try:
    with urllib.request.urlopen(req, timeout=1800) as r:
        reply = json.load(r)
except Exception as exc:
    print(f"{tag},error,{exc}".replace(",", ";"))
    raise SystemExit(0)
wall = time.perf_counter() - started
t = reply.get("timings") or {}
u = reply.get("usage") or {}
row = (f"{tag},{u.get('prompt_tokens')},{u.get('completion_tokens')},"
       f"{wall:.2f},{t.get('ttft_ms', 0):.0f},{t.get('prefill_tok_s', 0):.1f},"
       f"{t.get('decode_tok_s', 0):.2f}")
print(row)
with open(out + "/probes.csv", "a") as f:
    f.write(row + "\n")
PY
}

sweep() {
    local tag="$1" run="$2"
    python3 "$REPO/tools/qwen4_35b/probes/sweep_frontiers.py" \
        --port "$PORT" --from 2048 --to 65536 --step 2048 --tokens 128 \
        --out "$OUT/sweep-$tag-run$run.csv" >>"$OUT/sweep-$tag-run$run.log" 2>&1
    local rc=$?
    say "PHASE sweep $tag run $run rc=$rc rows=$(($(wc -l <"$OUT/sweep-$tag-run$run.csv" 2>/dev/null || echo 0) - 1))"
}

variant_phase() {
    local tag="$1" ple="$2"
    local common=(ART="$ART" PLE_DIR="$ple" PLE_CACHE_MIB=2048 THREADS=20)

    for run in 1 2 3; do
        if start_lane "$tag-fr$run" "${common[@]}" MTP=on CTX=131072 PREFILL=2048; then
            sweep "$tag" "$run"
        fi
        stop_lane
    done

    if start_lane "$tag-mtpoff" "${common[@]}" MTP=off CTX=131072 PREFILL=2048; then
        probe "$tag-mtp-off-1" "$OUT/body-3533.json"
        probe "$tag-mtp-off-2" "$OUT/body-3533.json"
    fi
    stop_lane

    if start_lane "$tag-8k" "${common[@]}" MTP=on CTX=8192 PREFILL=4096; then
        probe "$tag-8k-1" "$OUT/body-8k.json"
        probe "$tag-8k-2" "$OUT/body-8k.json"
    fi
    stop_lane
}

say "CAMPAIGN START $(git -C "$REPO" rev-parse --short HEAD)"
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
def body(words, mt):
    p = "The ocean is deep and wide. " * words
    return {"model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": p +
                          "\n\nSummarize the paragraph above in one sentence."}],
            "max_tokens": mt, "temperature": 0}
json.dump(body(500, 64), open(out + "/body-3533.json", "w"))
json.dump(body(1140, 64), open(out + "/body-8k.json", "w"))
json.dump(body(36250, 32), open(out + "/body-256k.json", "w"))
PY

# BF16 sidecar
variant_phase bf16 "$ART/ple"

# FP8 sidecar
variant_phase fp8 "$PLE_FP8"

# 256K window, one variant each, last so a refusal does not disturb the rest.
for spec in "bf16:$ART/ple" "fp8:$PLE_FP8"; do
    tag="${spec%%:*}"; ple="${spec#*:}"
    if start_lane "$tag-256k" ART="$ART" PLE_DIR="$ple" PLE_CACHE_MIB=2048 \
        THREADS=20 MTP=on CTX=262144 PREFILL=2048; then
        probe "$tag-ctx256k-3533" "$OUT/body-3533.json"
        probe "$tag-ctx256k-256k" "$OUT/body-256k.json"
    fi
    stop_lane
done

say "CAMPAIGN DONE"
