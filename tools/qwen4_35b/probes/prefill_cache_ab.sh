#!/usr/bin/env bash
# Qwen4-35B prefill-slot A/B: the same prompt with the routed prefill on the
# resident map and through the expert slot pool.
#
# Arms: DS4_QWEN4_PREFILL_CACHE unset (resident map) and =1 (slot lane).
# Each arm starts a fresh lane at CTX, sends one warmup and one measured
# greedy request, and keeps the answer plus the shutdown cache counters.
# Gate: the measured answer must stay the same at this temperature, and the
# prefill rate and TTFT decide adoption; a pool smaller than one chunk's
# working set is expected to lose (bench/qwen4-2026-12-06).
#
# usage:
#   ./prefill_cache_ab.sh                  # 8K ctx, pool 4608
#   CTX=131072 POOL=4608 ./prefill_cache_ab.sh
set -uo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SELF/../../.." && pwd)}"
LANE="${LANE:-$REPO/release/qwen4-35b/deploy-linux-x86_64-sm89}"
ART="${ART:-/app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16}"
OUT="${OUT:-/tmp/qwen4-prefill-cache-ab}"
PORT="${PORT:-8120}"
CTX="${CTX:-8192}"
POOL="${POOL:-4608}"
RESTORE_CTX="${RESTORE_CTX:-131072}"
mkdir -p "$OUT"

say() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$OUT/ab.log"; }
stop_lane() { ( cd "$LANE" && ./start.sh stop ) >/dev/null 2>&1 || true; }

start_lane() {
    local tag="$1" prefill="$2"
    stop_lane
    local out rc
    out=$( ( cd "$LANE" && env ART="$ART" CTX="$CTX" PREFILL=auto \
        MOE_CACHE_MIB="$POOL" PREFIX_REUSE=off MTP=on PORT="$PORT" \
        THREADS=10 DS4_QWEN4_PREFILL_CACHE="$prefill" \
        ./start.sh start ) 2>&1 )
    rc=$?
    printf '%s start rc=%s prefill_cache=%s\n%s\n' "$tag" "$rc" "$prefill" "$out" \
        >>"$OUT/meta.log"
    [ "$rc" -eq 0 ] || { say "START FAILED $tag"; return 1; }
    for _ in $(seq 1 240); do
        curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 || {
        say "NOT READY $tag"; return 1; }
    grep -E "expert cache|bank runtime" "$LANE/run/server.log" | sed 's/^ds4: //' \
        >>"$OUT/meta.log"
}

probe() {
    local tag="$1"
    python3 - "$OUT" "$tag" "$PORT" <<'PY'
import hashlib, json, sys, time, urllib.request
out, tag, port = sys.argv[1:4]
p = "The ocean is deep and wide. " * 1140
body = {"model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": p +
                      "\n\nSummarize the paragraph above in one sentence."}],
        "max_tokens": 128, "temperature": 0}
data = json.dumps(body).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=data, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=1800) as r:
    reply = json.load(r)
wall = time.perf_counter() - t0
choice = (reply.get("choices") or [{}])[0]
msg = choice.get("message") or {}
text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
digest = hashlib.sha256(text.encode()).hexdigest()[:16]
t = reply.get("timings") or {}
u = reply.get("usage") or {}
row = (f"{tag},{u.get('prompt_tokens')},{u.get('completion_tokens')},"
       f"{wall:.2f},{t.get('ttft_ms', 0):.0f},{t.get('prefill_tok_s', 0):.1f},"
       f"{t.get('decode_tok_s', 0):.2f},{digest}")
print(row)
open(out + "/results.csv", "a").write(row + "\n")
json.dump(reply, open(f"{out}/answer-{tag}.json", "w"), indent=1)
open(f"{out}/answer-{tag}.txt", "w").write(text)
PY
}

: > "$OUT/results.csv"
for arm in off on; do
    if start_lane "prefill-$arm" "$([ "$arm" = on ] && echo 1 || echo 0)"; then
        probe "prefill-$arm-warmup"
        probe "prefill-$arm-measured"
    fi
    stop_lane
    cp "$LANE/run/server.log" "$OUT/prefill-$arm-server.log" 2>/dev/null
    grep -E "Qwen4 expert cache" "$OUT/prefill-$arm-server.log" >>"$OUT/meta.log"
done

start_lane restore 0
grep -E "Qwen bank runtime" "$LANE/run/server.log" >>"$OUT/meta.log"
say "AB DONE"
