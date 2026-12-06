#!/usr/bin/env bash
# Qwen4-35B prefill chunk ladder on one served lane: same context, same
# prompts, one chunk size per start. The 4K rung is expected to be refused on
# a 12 GiB card (the bank runtime allocation fails); the script records the
# refusal instead of retrying.
#
# usage:
#   ./chunk_ab.sh                       # 8K ctx, chunks 1024 2048 4096
#   CTX=131072 CHUNKS="1024" ./chunk_ab.sh
set -uo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SELF/../../.." && pwd)}"
LANE="${LANE:-$REPO/release/qwen4-35b/deploy-linux-x86_64-sm89}"
ART="${ART:-/app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16}"
OUT="${OUT:-/tmp/qwen4-chunk-ab}"
PORT="${PORT:-8120}"
CTX="${CTX:-8192}"
CHUNKS="${CHUNKS:-1024 2048 4096}"
POOL="${POOL:-4608}"
RESTORE_CTX="${RESTORE_CTX:-131072}"
mkdir -p "$OUT"

say() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$OUT/run.log"; }
stop_lane() { ( cd "$LANE" && ./start.sh stop ) >/dev/null 2>&1 || true; }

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
PY

: >"$OUT/results.csv"
echo "chunk,body,prompt,gen,ttft_ms,prefill,decode,vram_mib" >>"$OUT/results.csv"

for chunk in $CHUNKS; do
    stop_lane
    out=$( ( cd "$LANE" && ART="$ART" CTX="$CTX" PREFILL="$chunk" \
             PREFIX_REUSE=off MOE_CACHE_MIB="$POOL" MTP=on PORT="$PORT" \
             ./start.sh start ) 2>&1 )
    rc=$?
    printf '%s\n' "$out" >>"$OUT/start-$chunk.log"
    if [ "$rc" -ne 0 ]; then
        say "chunk $chunk START FAILED"
        continue
    fi
    for _ in $(seq 1 180); do
        curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    say "chunk $chunk up, vram $vram MiB"
    for body in "$OUT/body-3533.json" "$OUT/body-8k.json"; do
        for _ in 1 2; do
            python3 - "$chunk" "$body" "$vram" "$OUT/results.csv" "$PORT" <<'PY'
import json, sys, time, urllib.request
chunk, body, vram, out, port = sys.argv[1:6]
data = open(body, "rb").read()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=data, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=900) as r:
    reply = json.load(r)
wall = time.perf_counter() - t0
t = reply.get("timings") or {}
u = reply.get("usage") or {}
row = (f"{chunk},{body.split('/')[-1]},{u.get('prompt_tokens')},"
       f"{u.get('completion_tokens')},{t.get('ttft_ms', 0):.0f},"
       f"{t.get('prefill_tok_s', 0):.1f},{t.get('decode_tok_s', 0):.2f},{vram}")
print(row)
open(out, "a").write(row + "\n")
PY
        done
    done
done

stop_lane
( cd "$LANE" && ART="$ART" CTX="$RESTORE_CTX" PREFIX_REUSE=off \
    MOE_CACHE_MIB="$POOL" MTP=on ./start.sh start ) >/dev/null 2>&1
say "restored the documented shape"
say "DONE"
