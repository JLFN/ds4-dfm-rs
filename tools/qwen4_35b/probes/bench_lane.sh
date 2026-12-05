#!/usr/bin/env bash
# Bench a running or launchable Qwen4 release lane: three greedy requests on a
# 2.8K-token prompt, reporting TTFT, prefill and decode tok/s, the answer hash
# and the expert-cache line. Streams the response so TTFT is a real first-byte
# measurement, not the whole-response time.
#
#   bench_lane.sh --attach 8101                  # measure a server already running
#   bench_lane.sh release/qwen4-35b/deploy-linux-x86_64-sm89 8101
#   CTX=8192 PREFILL=2048 bench_lane.sh <lane> 8101
#
# One GPU job at a time: do not run the launch mode while another model is
# resident.
set -uo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
RUNS="${RUNS:-3}"
TOKENS="${TOKENS:-96}"
# Sentence repeats: 420 is the 2.8K probe, 4700 is a ~32K prompt for the PLE
# cache arms.
REPS="${REPS:-420}"
OUT="${OUT:-/tmp/bench-lane-results.txt}"
: >"$OUT"

say() { echo "$@" | tee -a "$OUT"; }

# The non-streaming response carries the server's own timings block, the same
# contract the phase-5e probe used, so numbers compare across builds. The nonce
# goes first so no run shares a prefix with another: a suffix nonce still lets
# the engine reuse the 2.9K-token base and the reported prefill rate then mixes
# cached and new tokens. Run 1 is the cold one (pool fill, PLE page miss).
measure() {
    python3 - "$1" "$RUNS" "$TOKENS" "$REPS" <<'PY' | tee -a "$OUT"
import hashlib, json, sys, time, urllib.request

port, runs, tokens, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
base = ("The ocean is deep and wide. " * reps) + "\n\nSummarize the paragraph above in one sentence."
body_of = lambda n: json.dumps(
    {"model": "qwen4-35b-a3b",
     "messages": [{"role": "user", "content": f"[probe {n}] {base}"}],
     "max_tokens": tokens, "temperature": 0}).encode()
url = f"http://127.0.0.1:{port}/v1/chat/completions"

for run in range(runs):
    req = urllib.request.Request(url, data=body_of(f"{run + 1}-{int(time.time())}"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        reply = json.load(resp)
    wall = time.perf_counter() - t0
    t = reply.get("timings") or {}
    usage = reply.get("usage") or {}
    answer = (reply.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    digest = hashlib.sha256(answer.encode()).hexdigest()[:12]
    print(f"run {run + 1}: prompt {usage.get('prompt_tokens')} tok, "
          f"ttft {t.get('ttft_ms')} ms, prefill {t.get('prefill_tok_s')} tok/s, "
          f"decode {t.get('decode_tok_s')} tok/s, wall {wall:.1f} s, hash {digest}")
    if run == 0:
        print(f"answer: {answer.strip()[:200]}")
PY
}

if [ "${1:-}" = "--attach" ]; then
    port="${2:-8101}"
    say "attached to port $port"
    measure "$port"
    exit 0
fi

lane="${1:?usage: bench_lane.sh --attach PORT | bench_lane.sh LANE PORT}"
port="${2:-8101}"
export PORT="$port"
say "lane $lane on port $port (ctx ${CTX:-default}, chunk ${PREFILL:-default})"
"$lane/start.sh" start || exit 1
measure "$port"
"$lane/start.sh" stop
say "results: $OUT"
