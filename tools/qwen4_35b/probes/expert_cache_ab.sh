#!/usr/bin/env bash
# Qwen4-35B expert-cache baseline: does a prefill width touch the slot pool?
#
# Starts the served lane once per pool size at CTX (default 8192), sends the
# same greedy prompt twice, stops the lane, and keeps the shutdown line
#   Qwen4 expert cache: ... hits H misses M evictions E
# in meta.log. Decode-only routing makes H+M equal to
#   rows * layers * top-k
# for the decoded rows; a prefill that routed through the pool would add
# CHUNKS * CTX * top-k lookups. The second probe in the 8,013-token case
# reports 24,960 = 78 x 40 x 8, so the prefill never calls the pool.
#
# A pool of 0 is refused by the admission quote (the cache is what makes the
# routed experts streamable), and a smaller pool cannot beat it because the
# prefill path is pool-independent while it bypasses the slots.
#
# usage:
#   ./expert_cache_ab.sh                 # 8K ctx, pools 0 512 4608
#   CTX=131072 POOLS="4608" ./expert_cache_ab.sh
set -uo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SELF/../../.." && pwd)}"
LANE="${LANE:-$REPO/release/qwen4-35b/deploy-linux-x86_64-sm89}"
ART="${ART:-/app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16}"
OUT="${OUT:-/tmp/qwen4-expert-cache-ab}"
PORT="${PORT:-8120}"
CTX="${CTX:-8192}"
POOLS="${POOLS:-0 512 4608}"
RESTORE_CTX="${RESTORE_CTX:-131072}"
RESTORE_POOL="${RESTORE_POOL:-4608}"
mkdir -p "$OUT"

say() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$OUT/ab.log"; }
stop_lane() { ( cd "$LANE" && ./start.sh stop ) >/dev/null 2>&1 || true; }

start_lane() {
    local tag="$1" pool="$2" ctx="$3"
    stop_lane
    local out rc
    out=$( ( cd "$LANE" && env ART="$ART" CTX="$ctx" PREFILL=auto \
        MOE_CACHE_MIB="$pool" PREFIX_REUSE=off MTP=on PORT="$PORT" \
        THREADS=10 ./start.sh start ) 2>&1 )
    rc=$?
    printf '%s start rc=%s pool=%s\n%s\n' "$tag" "$rc" "$pool" "$out" >>"$OUT/meta.log"
    [ "$rc" -eq 0 ] || { say "START FAILED $tag"; return 1; }
    for _ in $(seq 1 240); do
        curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 || {
        say "NOT READY $tag"; return 1; }
    grep -E "expert cache|bank runtime" "$LANE/run/server.log" | sed 's/^ds4: //' >>"$OUT/meta.log"
}

probe() {
    local tag="$1"
    python3 - "$OUT" "$tag" "$PORT" <<'PY'
import json, sys, time, urllib.request
out, tag, port = sys.argv[1:4]
data = open(out + "/body-8k.json", "rb").read()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=data, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=1800) as r:
    reply = json.load(r)
wall = time.perf_counter() - t0
t = reply.get("timings") or {}
u = reply.get("usage") or {}
row = (f"{tag},{u.get('prompt_tokens')},{u.get('completion_tokens')},"
       f"{wall:.2f},{t.get('ttft_ms', 0):.0f},{t.get('prefill_tok_s', 0):.1f},"
       f"{t.get('decode_tok_s', 0):.2f}")
print(row)
open(out + "/results.csv", "a").write(row + "\n")
PY
}

: > "$OUT/results.csv"
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
p = "The ocean is deep and wide. " * 1140
json.dump({"model": "qwen4-35b-a3b",
           "messages": [{"role": "user", "content": p +
                         "\n\nSummarize the paragraph above in one sentence."}],
           "max_tokens": 64, "temperature": 0},
          open(out + "/body-8k.json", "w"))
PY

for pool in $POOLS; do
    if start_lane "ctx$CTX-pool$pool" "$pool" "$CTX"; then
        probe "ctx$CTX-pool$pool-a"
        probe "ctx$CTX-pool$pool-b"
    fi
    stop_lane
    cp "$LANE/run/server.log" "$OUT/pool$pool-server.log" 2>/dev/null
    grep -E "Qwen4 expert cache" "$OUT/pool$pool-server.log" >>"$OUT/meta.log"
done

# Restore the documented lane shape.
start_lane restore "$RESTORE_POOL" "$RESTORE_CTX"
grep -E "Qwen bank runtime" "$LANE/run/server.log" >>"$OUT/meta.log"
say "AB DONE"
