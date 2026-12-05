# Qwen4-35B Phase 5: bounded expert cache

Date: 2026-12-05. Branch `Qwen4`, worktree `/data/ds4-dfm-rs-qwen4`.
Artifact: `Qwen4-35B-A3B-MQ-Q4K.gguf`, 22,041,303,840 bytes, sha256
`1de0ab3d51d3929794f39d677f1d5f68d95fb3f2c321beb7e1f0549bd42facc2`.
Hardware: one RTX 4070 SUPER, 12,282 MiB, CUDA 13.3, `sm_89`.

## Result

The 12 GiB lane now serves from a bounded device expert pool plus
device-resident dense weights. The same 255-token decode at 4K runs in
6.94 s instead of 42.87 s (6.2x), byte-identical text, 93.2% cache hit.
A 6,144 MiB pool admits 4K; 32K needs a 4,096 MiB pool; 128K does not
admit because the QSA KV is F32 (see Next).

    DS4_QWEN4_MOE_CACHE_MIB=6144 \
    DS4_MEM_FLOOR_GB=1 \
    DS4_SESSION_GRAPH_HEADROOM_MB=256 \
    ./ds4 -m .../Qwen4-35B-A3B-MQ-Q4K.gguf --cuda -c 4096 ...

## Design

Reference: llama.cpp b12992 `docs/moe-cache.md` and
`src/llama-moe-cache.cpp:960-1080`; the Qwen4 arm of the Gemma-4 lane
(`ds4_gemma4_stream.inc`), without the VQ record header.

- Key `(layer, expert)` over the 40 trunk layers. The embedded nextn
  block stays on the map path.
- One slot is the gate, up and down slice of one expert: three plain
  Q4_K matrices of 589,824 B each (1.6875 MiB per expert, measured from
  `blk.0.ffn_*_exps`, ne [2048,512,256] / [512,2048,256]).
- The pool is partitioned per layer; a slot table is a device buffer in
  the exact expert layout, so the same MMQ kernels read it with a slot
  id where they read an expert id. A hit returns the identical bytes the
  resident path reads, so decode parity is byte-exact by construction.
- Decode only (`n_tokens == 1`). A prefill width keeps the resident
  zero-copy path, the same small-batch rule llama.cpp applies.
- LRU per layer, linear scan over 60-91 slots. Stats at close.

Files: `ds4_qwen4_cache.inc` (new), `ds4.c` (engine field, open/close,
MoE redirect, dense span lane), `ds4_cuda.cu` (slot matmuls and the
explicit discrete device copy), `ds4_gpu.h` (two entries).

## Dense residency

The automatic eager materializer is integrated-GPU only
(`ds4_cuda.cu:7380`): on a discrete card it returns before copying. With
the expert pool alone the run improved only 12.11 s to 10.73 s; the
remaining ~3.2 GiB of non-expert weights still crossed PCIe per token.
`ds4_gpu_cache_model_range_explicit` is the named discrete request for
the same populate path; the lane coalesces the non-expert tensors into
42 spans (64 KiB gap merge, the unit compiler's rule) and publishes them
as device ranges, which win every later range lookup over the mapped
pointer.

## Measurements (all 4K unless stated)

Prompt: `Count from 1 to 120, one number per line.`, `--temp 0`, `-n 256`.
The rate is load-adjusted: `254 / (t(256) - t(1))`.

| Lane | t(-n 1) | t(-n 256) | Decode | Cache hit | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| mapped (off) | 2.23 s | 42.87 s | 6.2 tok/s | n/a | n/a |
| pool 6144 + dense | 5.83 s | 6.94 s | 228.8 tok/s | 93.2% | 11,287 MiB |
| pool 4096, 32K ctx | n/a | 4.25 s | n/a | 87.3% | 9,391 MiB |

The pool-6144 decode count is 255 steps (81,600 lookups = 255 x 40 x 8),
5,528 misses, 1,918 evictions, 9,328 MiB uploaded. The `-n 1` run pays
the one-time 3.2 GiB dense promotion (about 3.6 s); in serving that cost
is at engine open, before the first request.

32K with 4,096 MiB: 60 slots/layer (4,050 MiB), dense 3.22 GiB with zero
refused spans, graph 1.72 GiB, 127 decode steps, wall 4.25 s.

Text identity: cache+dense against the mapped lane, same output for both
`Name ten colors...` (10 lines) and the 255-token count.

## Admission frontier

- 512 MiB: refused. 7 slots/layer is below the top-8 decode minimum
  (540 MiB). A token needs one distinct slot per routed expert.
- 6,144 MiB + 32K: refused. The graph needs 1.72 GiB, free 1.00 GiB.
- 6,144 MiB + 128K: refused. The graph needs 6.08 GiB, free 1.00 GiB.
- 4,096 MiB + 128K: refused. Graph 6.08 GiB, free 2.93 GiB.

The 128K blocker is the QSA KV format, not the pool. `qwen4exp_qsa_state_alloc`
reserves raw index (ctx x 128), pooled index (ctx/4 x 128), K and V
(ctx x 2 x 256), all F32: 592 MiB per QSA layer, 5.78 GiB over the 10
trunk layers at 128K. llama.cpp stores the same cells at the attention
cache type (`qwen4exp.cpp:469-492`). q8_0 KV for k/v and the indexer is
the next unit; it cuts that 6.08 GiB to about 1.7 GiB.

## Defects found and fixed

1. Below-top-k pool. The pair kernel rejects `n_expert_used > n_experts`;
   a 512 MiB knob produced 7 slots and failed on layer 0. `create` now
   refuses a pool below top-k slots per layer with the minimum size.
2. Governor double count. `g_model_range_bytes` already holds the whole
   host-pinned map on a discrete boot; the explicit lane's claim counted
   it and refused 40 of 42 spans at 0.13 GiB. The lane keeps its own
   claim base and no transient term, because its proposed value is
   already cumulative.
3. Dense promotion was unreachable off the integrated path. Added the
   explicit entry; no existing call site changed.

## Tests

- `test-qwen4exp-moe`: fails at base f55d90eb and with this change,
  identically (`split down relative RMS`; `Q5_K narrow tiles gate`
  max 813.3). Pre-existing, not caused by the cache.
- `test-qwen4exp-qsa`: pass (decode split reduce 3.65e-07, split vs
  serial 7.45e-08).
- `test-qwen4exp-moe-forward`: did not compile at base (three calls
  missing `fuse_tail`). Fixed the calls for the new `il` argument; the
  binary now builds and stops on the fixture env
  (`DS4_QWEN4EXP_MODEL`), by design.
- `test-qwen4exp-qsa-forward`: fixture-gated the same way.

## Next

1. q8_0 KV for the QSA k/v caches and the raw/pooled index caches, the
   llama.cpp cell-type contract. Gate on output against the F32 lane
   with the numeric validation playbook, then admit 32K/128K.
2. Re-measure the pool size that admits 128K; 6,144 MiB is likely too
   large once KV is q8_0 and the 3.2 GiB dense lane is resident.
3. Profile the decode step: with 93% hits the remaining cost is dense
   weight bandwidth (~3.2 GiB/token), not expert uploads.
