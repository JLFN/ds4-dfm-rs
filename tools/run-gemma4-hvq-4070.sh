#!/usr/bin/env bash
# Run the Gemma-4 26B A4B hVQ bench on a 12 GiB card (RTX 4070 SUPER) with the
# dense-down Q8_0 twin (cuda/gemma4_q8_down.cuh) and the 4.3 GB expert pool.
#
# usage:
#   MODEL=/path/to/hvq-release tools/run-gemma4-hvq-4070.sh
#   MODEL=... CTX=8192 CHUNK=2048 TOK=8 tools/run-gemma4-hvq-4070.sh
#
#   TOK=4 keeps the production fp32 sum and is bit-identical to the shared
#   kernel; TOK=8, 16 and 32 reassociate by ~1e-7 relative and need the
#   family's token and NLL gate before they become a default. TOK=0 restores
#   the shared dense-down kernel.
#   MTP=1 adds --mtp on --mtp-draft ${DRAFT:-2}; the current tree rejects
#   DS4_GEMMA4_FULL_KV=fp8 with MTP, so leave full KV at BF16.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/ds4-bench}
MODEL=${MODEL:?set MODEL to the hVQ release directory (the one holding release.json)}
CTX=${CTX:-8192}
CHUNK=${CHUNK:-2048}
TOK=${TOK:-8}
GEN=${GEN:-8}
POOL=${POOL:-4.3GB}
OUT=${OUT:-/tmp/gemma4-hvq-4070.csv}

[ -x "$BIN" ] || { echo "missing binary: $BIN (build ds4-bench first)" >&2; exit 1; }
[ -f "$MODEL/release.json" ] || { echo "missing release: $MODEL" >&2; exit 1; }
[ -f "$ROOT/speed-bench/promessi_sposi.txt" ] || { echo "missing corpus in $ROOT/speed-bench" >&2; exit 1; }

if [ "$(strings "$BIN" | grep -c DS4_GEMMA4_Q8_DOWN_TOK)" = 0 ]; then
    echo "warning: $BIN has no Q8_0 dense-down twin; TOK is ignored" >&2
fi

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU ${used} MiB in use; model $MODEL; ctx $CTX; chunk $CHUNK; tok $TOK; gen $GEN"

env_args=(DS4_GEMMA4_PREFILL_CHUNK="$CHUNK")
if [ "$TOK" = 0 ]; then
    env_args+=(DS4_GEMMA4_Q8_DOWN=0)
else
    env_args+=(DS4_GEMMA4_Q8_DOWN_TOK="$TOK")
fi

mtp_args=()
if [ "${MTP:-0}" = 1 ]; then
    mtp_args=(--mtp on --mtp-draft "${DRAFT:-2}")
fi

env "${env_args[@]}" "$BIN" --cuda -m "$MODEL" \
    --prompt-file "$ROOT/speed-bench/promessi_sposi.txt" \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens "$GEN" \
    --ssd-streaming --ssd-streaming-cache-experts "$POOL" \
    "${mtp_args[@]}" --csv "$OUT" "$@"

tail -1 "$OUT"
