#!/usr/bin/env bash
# Serve Qwen4-35B-A3B from the /app package (fast disk) with the SSD PLE.
#
# The expert pool is the largest one the server's own admission quote takes;
# MOE_CACHE_MIB forces a value and the script refuses a shape that does not
# fit. The PLE cache is DS4_QWEN_PLE_CACHE_MB (512/1024/2048, default 512).
# Every knob can be overridden through the environment.
set -euo pipefail

ROOT="${ROOT:-/data/ds4-dfm-rs-qwen4}"
SERVER="${DS4_SERVER:-${ROOT}/ds4-server}"
ART="${ART:-/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF/MQ-Q4K-SSD-PLE-BF16}"
MODEL="${MODEL:-${ART}/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf}"

PORT="${PORT:-8096}"
HOST="${HOST:-127.0.0.1}"
MODEL_ID="${MODEL_ID:-qwen4-35b-a3b}"
# The artifact's contract is 1,048,576 tokens; this 12 GiB card runs 131072.
# 1024 rows is the widest chunk the 128K bank admits beside the 3584 MiB
# pool: 2048 needs 4.37 GB of bank against 3.95 available (the allocator
# refuses it even with a 3072 MiB pool). Measured 128K prefill: 548.3 at
# 256, 771.6 at 512, 957.4 at 1024. DS4_QWEN_PREFILL_CHUNK overrides.
CTX="${CTX:-131072}"
PREFILL_CHUNK="${DS4_QWEN_PREFILL_CHUNK:-1024}"
THREADS="${THREADS:-10}"
PARALLEL="${PARALLEL:-1}"
PLE_CACHE_MIB="${DS4_QWEN_PLE_CACHE_MB:-512}"
KVD="${DS4_QWEN4_KV:-q8_0}"
INDEX_KVD="${DS4_QWEN4_INDEX_KV:-q8_0}"

# The floor is a host-RAM reserve. On a discrete card it must not be charged
# to the device budget: 1 GiB here held the 128K chunk at 256 rows. The
# native host check still keeps DS4_SESSION_GRAPH_HEADROOM_MB (256 MiB).
export DS4_MEM_FLOOR_GB="${DS4_MEM_FLOOR_GB:-0}"
export DS4_SESSION_GRAPH_HEADROOM_MB="${DS4_SESSION_GRAPH_HEADROOM_MB:-256}"
export DS4_QWEN4_KV="$KVD"
export DS4_QWEN4_INDEX_KV="$INDEX_KVD"
export DS4_QWEN_PLE_CACHE_MB="$PLE_CACHE_MIB"
export DS4_QWEN_PREFILL_CHUNK="$PREFILL_CHUNK"

for f in "$SERVER" "$MODEL" "$ART/ple/ple-manifest.json"; do
    if [ ! -e "$f" ]; then
        echo "error: missing $f" >&2
        exit 1
    fi
done

check() {
    DS4_QWEN4_MOE_CACHE_MIB="$1" "$SERVER" -m "$MODEL" --cuda -c "$CTX" \
        --max-seqs "$PARALLEL" --check-config >/dev/null 2>&1
}

if [ -n "${MOE_CACHE_MIB:-}" ]; then
    POOL="$MOE_CACHE_MIB"
    if ! check "$POOL"; then
        echo "error: ctx=$CTX pool=${POOL}MiB ple=${PLE_CACHE_MIB}MiB does not fit" >&2
        exit 1
    fi
else
    POOL=""
    cap="${QWEN4_POOL_CAP:-0}"
    if [ "$cap" = 0 ] && [ "$CTX" -ge 131072 ]; then
        # q8_0 index caches free 646 MiB of the 128K graph. This lane runs no
        # partial reuse, so the 2 GiB checkpoint pool is absent: 5120 MiB
        # leaves the same ~345 MB margin the MTP lane keeps at 3072. f32
        # keeps the old 3584 ceiling. QWEN4_POOL_CAP overrides.
        if [ "$INDEX_KVD" = "q8_0" ] || [ "$INDEX_KVD" = "q8" ]; then
            cap=5120
        else
            cap=3584
        fi
    fi
    for p in 6144 5632 5120 4608 4096 3584 3072 2560 2048 1536 1024; do
        if [ "$cap" -gt 0 ] && [ "$p" -gt "$cap" ]; then
            continue
        fi
        if check "$p"; then
            POOL="$p"
            break
        fi
    done
    if [ -z "$POOL" ]; then
        echo "error: no pool admits ctx=$CTX ple=${PLE_CACHE_MIB}MiB" >&2
        exit 1
    fi
fi

if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[.:]${PORT}\$"; then
    echo "error: port $PORT is already in use; stop that server or set PORT" >&2
    exit 1
fi

if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "qwen4-35b-a3b: ctx=$CTX pool=${POOL}MiB ple=${PLE_CACHE_MIB}MiB kv=$KVD chunk=$PREFILL_CHUNK (dry run)"
    exit 0
fi

echo "qwen4-35b-a3b: ctx=$CTX pool=${POOL}MiB ple=${PLE_CACHE_MIB}MiB kv=$KVD chunk=$PREFILL_CHUNK"
export DS4_QWEN4_MOE_CACHE_MIB="$POOL"
exec "$SERVER" -m "$MODEL" --cuda -c "$CTX" --max-seqs "$PARALLEL" \
    -t "$THREADS" --host "$HOST" --port "$PORT" --model-id "$MODEL_ID"
