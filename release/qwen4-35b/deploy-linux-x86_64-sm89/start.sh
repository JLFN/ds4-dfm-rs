#!/usr/bin/env bash
# Qwen4-35B-A3B Mixed-Quant SSD-PLE on one 12 GiB GeForce card, Linux x86-64
# and sm_89 only (RTX 4070/4080/4090 and their SUPER and laptop variants).
#
#   artifact   MQ-Q4K-SSD-PLE-BF16/ in the model repository root, holding the
#              backbone GGUF and the ple/ sidecar. -m and PLE_DIR point at
#              whichever directory holds them.
#   engine     ./bin/ds4-server, Linux x86-64, built for sm_89 against CUDA 13.x.
#   shape      128K, q8_0 K/V, SSD-backed BF16 PLE, 1024-row prefill chunks,
#              the expert pool the card admits beside the 128K session graph.
#
# usage:
#   ./start.sh start|stop|restart|status|logs [n]|chat [text]|plan|check
#
# Defaults are the qualified 128K shape; every knob can be overridden from the
# environment: CTX, PREFILL, MOE_CACHE_MIB, PLE_CACHE_MIB, KV, INDEX_KV, TOK, THREADS,
# PORT, HOST, BIN, ART, MODEL.
#
#   ./start.sh start                      # 128K, q8_0 K/V, 1024-row chunks
#   CTX=65536 ./start.sh start            # smaller window for a busy card
#   PREFILL=512 MOE_CACHE_MIB=2048 ...    # narrow chunk, smaller pool
#   PLE=FP8 ./start.sh start              # the 20.48 GB E4M3FN sidecar
#
# The predictive latent embedding is the reason this artifact is split: the
# 40.96 GB table stays on the SSD and only the rows a token routes to are
# paged in, so the card's 12 GiB hold the 20.52 GiB backbone's resident part
# plus a bounded expert pool. Keep the variant directory on an NVMe disk; the
# PLE read rate sets prefill and decode.

set -u

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The lane sits beside the variant directory at the repository root. A folder
# that holds the variant itself is also accepted, so a flat download works.
# The variant directory sits at the repository root; the lane may be nested
# (release/... in the engine tree, deploy/... in the model repository), so walk
# up to the directory that holds MQ-Q4K-SSD-PLE-BF16/ instead of assuming a
# depth.
VARIANT="MQ-Q4K-SSD-PLE-BF16"
find_root() {
    local d="$SELF"
    while [ "$d" != "/" ]; do
        [ -d "$d/$VARIANT" ] && { printf '%s\n' "$d"; return; }
        d="$(dirname "$d")"
    done
    printf '%s\n' "$SELF/.."
}
ROOT="${ROOT:-$(find_root)}"
ART="${ART:-$ROOT/$VARIANT}"
# ART may name the variant itself or the repository root that holds it; the
# backbone, the PLE sidecar and the vision projector all hang off the variant,
# so a root handed in by mistake would otherwise be read as a missing model.
if [ -d "$ART/$VARIANT" ]; then
    ART="$ART/$VARIANT"
fi
BIN="${BIN:-$SELF/bin/ds4-server}"
MODEL="${MODEL:-$ART/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf}"
MODEL_ID="${MODEL_ID:-qwen4-35b-a3b}"
# PLE=FP8 serves the 20.48 GB E4M3FN twin instead of the 40.96 GB BF16 rows.
# Same rows and the same token meaning, half the SSD traffic per gathered
# row; the store reads format_version 2 and its scale sidecar on its own
# (ds4_ple.c parse_fp8_quant). PLE_DIR still wins when set.
PLE="${PLE:-BF16}"
if [ "$PLE" = "FP8" ] && [ -z "${PLE_DIR:-}" ]; then
    for d in "$ART/../PLE-FP8" "$ART/PLE-FP8" "$ART/ple-fp8"; do
        [ -f "$d/ple-manifest.json" ] && { PLE_DIR="$d"; break; }
    done
fi
PLE_DIR="${PLE_DIR:-$ART/ple}"
# Vision is opt-in: the 0.84 GiB tower and the 2 GiB partial-reuse
# checkpoint pool do not fit the 128K one-bank quote together. Vision keeps
# the 2560 MiB pool and drops partial reuse; measured decode is unchanged
# from the pre-vision lane (51-54 short, 58-60 long).
VISION="${VISION:-0}"
VISION_FILE="${VISION_FILE:-$ROOT/mmproj-BF16.gguf}"
VFLAG=()
if [ "$VISION" = "1" ]; then
    if [ ! -f "$VISION_FILE" ]; then
        echo "qwen4-35b: vision requested but $VISION_FILE is missing" >&2
        exit 1
    fi
    VFLAG=(--qwen-vision "$VISION_FILE")
fi
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8120}"
CTX="${CTX:-131072}"
PREFILL="${PREFILL:-auto}"
PLE_CACHE_MIB="${PLE_CACHE_MIB:-512}"
KV="${KV:-q8_0}"
# Index-cache storage: q8_0 saves 646 MiB of 128K graph at chunk 1024 with
# MTP on, which moves the 128K ladder from a 2,560 to a 3,072 MiB pool.
# Measured gate: top-1 identical at 2.7K/9K tokens, a correct 32K needle
# (7,412) on both lanes, KL 1.6e-4 at 9K. f32 is the rollback.
INDEX_KV="${INDEX_KV:-q8_0}"
# q8_0 also sets the pool ceiling: it frees 646 MiB of the 128K graph, which
# is 512 MiB more expert pool than f32 admits beside the session graph.
index_q8() { [ "$INDEX_KV" = "q8_0" ] || [ "$INDEX_KV" = "q8" ]; }
# MTP is the embedded nextn drafter: the bank lane drafts one token and the
# two-row verify now routes both rows through the expert pool. MTP costs a
# larger admission quote, so the pool ceiling drops when it is on.
MTP="${MTP:-on}"
MTP_DRAFT="${MTP_DRAFT:-2}"
# The model thinks before it answers; a small budget lands inside the
# reasoning block and returns empty content.
TOK="${TOK:-256}"
THREADS="${THREADS:-10}"
RUN_DIR="${RUN_DIR:-$SELF/run}"
PIDFILE="$RUN_DIR/server.pid"
LOG="$RUN_DIR/server.log"
LOCK="${LOCK:-/tmp/ds4-qwen4-35b.lock}"

# The floor is a host-RAM reserve; on a discrete card it must not be charged
# to the device budget. The session graph still keeps its 256 MiB headroom.
KNOBS=(
    DS4_LOCK_FILE="$LOCK"
    DS4_MEM_FLOOR_GB=0
    DS4_SESSION_GRAPH_HEADROOM_MB=256
    DS4_QWEN4_KV="$KV"
    DS4_QWEN4_INDEX_KV="$INDEX_KV"
    DS4_QWEN_PLE_CACHE_MB="$PLE_CACHE_MIB"
    DS4_QWEN_PREFILL_CHUNK="$PREFILL"
)

# Partial reuse is bank-lane only; the serial path resumes in place.
REUSE=""
if [ -n "${PREFIX_REUSE:-}" ]; then
    # Explicit override, e.g. PREFIX_REUSE=off to fund a larger expert pool.
    REUSE="--prefix-reuse $PREFIX_REUSE"
elif [ "$MTP" = "on" ] && [ "$VISION" != "1" ]; then
    REUSE="--prefix-reuse partial"
fi

# The default sidecar sits at <artifact>/ple and the format-1 manifest
# publishes paths relative to <artifact>; the engine probes that itself.
# A sibling FP8 directory is self-contained, so point the engine at it.
if [ "$PLE_DIR" != "$ART/ple" ]; then
    KNOBS+=(DS4_QWEN_PLE_DIR="$PLE_DIR")
fi
if [ "$MTP" = "on" ]; then
    KNOBS+=(DS4_QWEN_BATCH=1)
fi

# The pool ceiling is the session graph's, not the quote's: at 128K a 4096 MiB
# pool passes --check-config and then the first request needs 3.11 GiB plus
# 256 MiB headroom against the 3.15 GiB left. Measured on the reference card
# (RTX 4070 SUPER, 12,282 MiB): 3072 MiB admits the 128K graph with q8_0
# index caches, 2560 MiB with f32; 3328 MiB leaves less than the 256 MiB
# session headroom.
pool_cap() {
    if [ "$CTX" -ge 131072 ]; then
        if [ "$MTP" = "on" ]; then
            if index_q8; then echo 3072; else echo 2560; fi
        else
            echo 3584
        fi
    else
        if [ "$MTP" = "on" ]; then echo 5632; else echo 6144; fi
    fi
}

die() { echo "qwen4-35b: $*" >&2; exit 1; }
say() { echo "qwen4-35b: $*"; }

port_pid() {
    ss -tlnp 2>/dev/null | awk -v port=":$PORT" '
        $4 ~ port"$" { if (match($0, /pid=[0-9]+/)) {
            print substr($0, RSTART + 4, RLENGTH - 4); exit } }'
}

running_pid() {
    if [ -f "$PIDFILE" ]; then
        local pid; pid="$(cat "$PIDFILE" 2>/dev/null)"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "$pid"; return; fi
    fi
    port_pid
}

# The smallest admission check: the server quotes this shape without serving.
admits() {
    env "${KNOBS[@]}" DS4_QWEN4_MOE_CACHE_MIB="$1" \
        "$BIN" -m "$MODEL" --cuda -c "$CTX" --max-seqs 1 \
        --mtp-mode "$MTP" --mtp-draft "$MTP_DRAFT" $REUSE \
        ${VFLAG[@]+"${VFLAG[@]}"} \
        --check-config >/dev/null 2>&1
}

pool() {
    # Vision drops partial reuse, so the 2 GiB checkpoint pool is absent and
    # the 0.84 GiB tower is the extra cost. q8_0 index caches pay for the
    # tower and still leave the 128K graph; f32 keeps the old 2560 MiB pin.
    if [ "$VISION" = "1" ]; then
        if index_q8; then echo 3072; else echo 2560; fi
        return
    fi
    if [ -n "${MOE_CACHE_MIB:-}" ]; then
        local pinned="$MOE_CACHE_MIB"
        admits "$pinned" || die "ctx=$CTX pool=${pinned}MiB ple=${PLE_CACHE_MIB}MiB does not fit"
        echo "$pinned"
        return
    fi
    local cap; cap="$(pool_cap)"
    local p
    for p in 6144 5632 5120 4608 4096 3584 3072 2560 2048 1536 1024; do
        [ "$p" -le "$cap" ] || continue
        admits "$p" && { echo "$p"; return; }
    done
    die "no pool admits ctx=$CTX ple=${PLE_CACHE_MIB}MiB"
}

# Version checks that do not need the weights.
check() {
    [ -x "$BIN" ] || die "server binary missing: $BIN"
    local driver; driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    [ -n "$driver" ] || die "no NVIDIA driver visible (nvidia-smi failed)"
    say "gpu:      $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | head -1)"
    say "driver:   $driver (needs >= 580 for CUDA 13.x)"
    say "binary:   $BIN (sm_89 build)"
    # The bundled binary carries sm_89 cubins only; say so when the card is
    # another architecture instead of failing later in a kernel launch.
    local cc; cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
    if [ -n "$cc" ] && [ "$cc" != "8.9" ]; then
        say "warning:  this binary is built for compute 8.9, the card reports $cc; rebuild for that target" >&2
        [ "${1:-}" = "strict" ] && die "refusing to start an sm_89 binary on compute $cc"
    fi
    ldd "$BIN" 2>/dev/null | grep -q "not found" && \
        die "missing shared libraries: $(ldd "$BIN" 2>/dev/null | awk '/not found/ {print $1}' | tr '\n' ' ')"
    say "cuda libs: ok ($(ldd "$BIN" | awk '/libcudart/ {print $1}' | head -1))"
    [ -f "$MODEL" ] || die "missing backbone: $MODEL"
    [ -f "$PLE_DIR/ple-manifest.json" ] || die "missing PLE manifest: $PLE_DIR/ple-manifest.json"
    local n; n="$(find "$PLE_DIR" -maxdepth 1 -name 'ple-*-of-00004.bin' | wc -l)"
    [ "$n" -eq 4 ] || die "expected 4 PLE shards, found $n in $PLE_DIR"
    # The FP8 twin names its shards ple-fp8-*, so size whichever prefix the
    # sidecar carries instead of assuming the BF16 one.
    local shards; shards="$(find "$PLE_DIR" -maxdepth 1 -name 'ple-*-of-00004.bin' \
        ! -name '*-weight-scale.*' | sort | head -4)"
    say "release:  $ART (backbone $(du -h "$MODEL" | cut -f1), PLE $(du -ch $shards | tail -1 | cut -f1) on disk)"
    # The quote reads the card's free memory, so a lane already holding the
    # card makes every arm overflow and the search would report a pool failure
    # that is really a running server.
    local running; running="$(running_pid)"
    if [ -n "$running" ]; then
        say "shape:    ctx $CTX, $KV K/V, chunk $PREFILL, PLE cache ${PLE_CACHE_MIB} MiB"
        say "lane:     already running as pid $running; the pool is not re-quoted while it owns the card"
        return 0
    fi
    say "shape:    ctx $CTX, $KV K/V, chunk $PREFILL, PLE cache ${PLE_CACHE_MIB} MiB, pool $(pool) MiB"
}

server_args() {
    local pool_mib="$1"
    # Auto resolves to exact reuse, which needs the next turn to repeat the
    # sampled reply bytes; a 12K agent turn then re-prefilled in 10.0 s.
    # Partial resumes at the newest native checkpoint under the shared prefix
    # (0.29 s, same answer). It needs the bank lane, so the serial MTP=off
    # path keeps its in-place resume and omits the flag.
    local reuse="$REUSE"
    echo -m "$MODEL" --cuda --host "$HOST" --port "$PORT" --model-id "$MODEL_ID" \
         -c "$CTX" --max-seqs 1 -t "$THREADS" --mem-floor-gb 0 \
         $reuse ${VFLAG[@]+"${VFLAG[@]}"} --mtp-mode "$MTP" --mtp-draft "$MTP_DRAFT"
}

start() {
    check strict
    local busy; busy="$(running_pid)"
    [ -z "$busy" ] || die "already running (pid $busy) on port $PORT; use stop first"
    local pool_mib; pool_mib="$(pool)"
    mkdir -p "$RUN_DIR"
    : > "$LOG"
    say "starting $MODEL_ID on $HOST:$PORT (ctx $CTX, pool ${pool_mib} MiB, chunk $PREFILL)"
    # shellcheck disable=SC2046
    setsid env "${KNOBS[@]}" DS4_QWEN4_MOE_CACHE_MIB="$pool_mib" "$BIN" $(server_args "$pool_mib") \
        > "$LOG" 2>&1 < /dev/null &
    local pid=$!
    echo "$pid" > "$PIDFILE"
    # Poll the endpoint, not the log: a stale log from a previous run can match
    # "listening on" before the new process has written anything.
    local waited=0
    while [ "$waited" -lt 900 ]; do
        if curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$PIDFILE"
            say "server exited before listening; last lines:" >&2
            tail -20 "$LOG" >&2
            return 1
        fi
        sleep 2
        waited=$((waited + 2))
    done
    if ! curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
        say "no listener after ${waited}s; last lines:" >&2
        tail -20 "$LOG" >&2
        return 1
    fi
    say "listening on $HOST:$PORT (pid $pid, boot ${waited}s, log $LOG)"
}

stop() {
    local pid; pid="$(running_pid)"
    [ -n "$pid" ] || { rm -f "$PIDFILE"; say "not running"; return 0; }
    kill -TERM "$pid" 2>/dev/null || die "pid $pid is not ours to stop"
    local waited=0
    while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 30 ]; do
        sleep 1
        waited=$((waited + 1))
    done
    rm -f "$PIDFILE"
    kill -0 "$pid" 2>/dev/null && { say "pid $pid still alive after ${waited}s" >&2; return 1; }
    say "stopped pid $pid after ${waited}s"
}

status() {
    local pid; pid="$(running_pid)"
    [ -n "$pid" ] || { say "not running on port $PORT"; return 1; }
    say "pid $pid on $PORT"
    curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null \
        | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"][0]; print("model %s ctx %s" % (d["id"], d["context_length"]))' 2>/dev/null \
        || say "model endpoint did not answer"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader \
        | awk -F', ' '{ print "vram  used "$1", free "$2 }'
    grep -m1 "expert cache:" "$LOG" 2>/dev/null | sed 's/^ds4: /pool  /'
    grep -m1 "ple" "$LOG" 2>/dev/null | sed 's/^ds4: /ple   /' | head -1
}

logs() { tail -n "${1:-30}" "$LOG"; }

chat() {
    local text="${1:-Reply with the single word: ready}"
    curl -s -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":int(sys.argv[3])}))' "$MODEL_ID" "$text" "$TOK")" \
        | python3 -c 'import json,sys
d=json.load(sys.stdin); m=(d.get("choices") or [{}])[0].get("message") or {}
text=m.get("content") or ""
if not text and m.get("reasoning_content"):
    text="[empty content within TOK; reasoning tail] " + m["reasoning_content"][-400:]
print(text or (d.get("error") or {}).get("message",""))'
}

plan() {
    # shellcheck disable=SC2046
    env "${KNOBS[@]}" "$BIN" $(server_args 0) --check-config 2>/dev/null \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({k:d.get(k) for k in ("family","quote","issues")}, indent=1))'
}

case "${1:-}" in
    start)   start ;;
    stop)    stop ;;
    restart) stop && start ;;
    status)  status ;;
    logs)    shift; logs "${1:-30}" ;;
    chat)    shift; chat "${1:-}" ;;
    plan)    plan ;;
    check)   check ;;
    *)       sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
