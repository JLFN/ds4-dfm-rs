#!/usr/bin/env bash
# Qwen4-35B prefill-width probe: one fresh server per chunk width at a fixed
# context and pool, three greedy requests each. Reports TTFT, prefill and
# decode tok/s, the answer hash, and the cache counters.
#
#   bench_prefill_width.sh 256 512 1024 2048 4096
#   CTX=131072 POOL=3584 bench_prefill_width.sh 256 512
set -uo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
ART="${ART:-/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF/MQ-Q4K-SSD-PLE-BF16}"
MODEL="${MODEL:-$ART/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf}"
PORT="${PORT:-8097}"
CTX="${CTX:-8192}"
POOL="${POOL:-4096}"
OUT="${OUT:-/tmp/bench-prefill-width-results.txt}"
: >"$OUT"

export DS4_MEM_FLOOR_GB="${DS4_MEM_FLOOR_GB:-1}"
export DS4_SESSION_GRAPH_HEADROOM_MB="${DS4_SESSION_GRAPH_HEADROOM_MB:-256}"
export DS4_QWEN4_KV="${DS4_QWEN4_KV:-q8_0}"
export DS4_QWEN_PLE_CACHE_MB="${DS4_QWEN_PLE_CACHE_MB:-512}"
export DS4_QWEN4_MOE_CACHE_MIB="$POOL"

PROMPT=$(python3 -c 'print("The ocean is deep and wide. " * 420)')
BODY=$(python3 - "$PROMPT" <<'PY'
import json, sys
print(json.dumps({"model": "qwen4", "messages": [{"role": "user",
    "content": sys.argv[1] + "\n\nSummarize the paragraph above in one sentence."}],
    "max_tokens": 64, "temperature": 0}))
PY
)

say() { echo "$@" | tee -a "$OUT"; }

for CH in "$@"; do
  LOG="/tmp/bench-prefill-$CH.log"
  if ! DS4_QWEN_PREFILL_CHUNK="$CH" "$ROOT/ds4-server" -m "$MODEL" --cuda \
      -c "$CTX" --max-seqs 1 -t "${THREADS:-10}" --host 127.0.0.1 \
      --port "$PORT" --model-id qwen4 --check-config >"/tmp/bench-prefill-check-$CH.log" 2>&1; then
    say "chunk=$CH refused"
    continue
  fi
  DS4_QWEN_PREFILL_CHUNK="$CH" "$ROOT/ds4-server" -m "$MODEL" --cuda \
    -c "$CTX" --max-seqs 1 -t "${THREADS:-10}" --host 127.0.0.1 \
    --port "$PORT" --model-id qwen4 >"$LOG" 2>&1 &
  PID=$!
  up=0
  for _ in $(seq 1 240); do
    if curl -sf -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      up=1; break
    fi
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
  done
  if [ "$up" != 1 ]; then
    say "chunk=$CH did not come up: $(tail -2 "$LOG" | tr '\n' ' ')"
    kill -INT "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
    continue
  fi
  say "chunk=$CH ctx=$CTX pool=$POOL | $(grep -m1 'expert cache:' "$LOG" | sed 's/^ds4: //')"
  for run in 1 2 3; do
    resp=$(curl -s -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' -d "$BODY")
    say "  run=$run $(python3 - "$resp" <<'PY'
import hashlib, json, sys
try:
    r = json.loads(sys.argv[1])
    t = r.get("timings", {})
    text = r["choices"][0]["message"].get("content") or ""
except Exception as exc:
    print("parse-fail", exc, sys.argv[1][:160])
    raise SystemExit
keys = ("ttft_ms", "prefill_tok_s", "decode_tok_s")
print(" ".join(f"{k}={t.get(k)}" for k in keys),
      "sha=" + hashlib.sha256(text.encode()).hexdigest()[:12])
PY
)"
  done
  kill -INT "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  say "  $(grep 'expert cache:' "$LOG" | tail -1 | sed 's/^ds4: //')"
done
say ALL DONE
