# Qwen4 engine optimization phases

Read against this worktree at 89c6810c. Only mechanisms that fit our GGUF
Q4_K/Q8_0 artifact, one sm_89 or sm_121 device, and the native ds4 boundary
are listed. Estimates are replaced by a measurement as each phase lands.

Order follows the project phase rule: input paths, then prefill, then TTFT,
then plain decode, then MTP, then media. Each phase lands alone with its gate.

## Phase A: prefill chunk auto (engine)

The engine picks the largest prompt chunk the device admits and halves it when
the graph does not fit. Ours defaulted to 256 and the lanes pinned 1,024/2,048.

Change: unset or "auto" resolves to 2,048 below 32K context and 1,024 above,
then a 2,048/1,024/512/256 fit ladder at the bank allocation; the host quote
resolves the same rule and no longer overwrites auto. Measured on the 4070 at
8K context: chunk 1,024 1,139-1,198 tok/s, 2,048 1,409-1,438 (the fresh A/B
at 8,013 tokens: 1,437.8/1,438.5), 4,096 refused by the fit check. At 128K the
admitted rung is 1,024: 1,151-1,166 tok/s, unchanged. Gate: same prompt
output, prefill/TTFT at 8K and 128K on both hosts. Kill switch: numeric env.

## Phase B: resident experts during prefill

The routed-expert cache can serve a prefill chunk from device slots: a hot
(layer, expert) pair reads from the slot table, a missing one fills from the
mapped slice, and the kernel keeps one uniform weight base either way. Our
cache bypasses prefill whenever n_tokens > 2 (ds4_qwen4_cache.inc:1-22,
ds4.c:27050-27068), so a 2,048-row chunk reads every touched expert per layer
over PCIe even when the pool holds it.

Measured first (bench/qwen4-2026-12-06): two 8,013-token prefills produced
24,960 cache lookups = 78 rows x 40 layers x 8, all decode rows; the routing
dump replays as 4,325-5,932 distinct (layer, expert) pairs per 2,048-row
chunk, with 97, 91 and 80 percent repeated from the previous chunk (repeated
filler; real text will be lower).

Policy replay over that sequence:

- 2,730 slots (4,608 MiB, the 4070 128K shape): cross-chunk LRU 0 percent,
  because a chunk's working set is 1.6-2.2 times the pool. Fill-only, never
  evict, serves 17.6/17.0/23.5 percent.
- 3,370 slots (5,632 MiB, the 4070 8K cap): fill-only 28.7/27.8/33.3 percent;
  LRU still 0.
- 10,240 slots (17,280 MiB, the Spark): 97-100 percent after the first chunk,
  where the pool covers the whole working set.

Change: the slot id buffer is sized for 16,384 rows, the route reads its ids
through one heap pair, and a prefill chunk joins the pool when
DS4_QWEN4_PREFILL_CACHE=1. Misses fill and evict LRU. Fills copy slices byte
for byte; grouping by slot id can reorder accumulation, which the answer gate
covers.

Expected: a real gain on the Spark only (full residency, most of the expert
read traffic moves to the device); on the 4070 LRU thrashes by construction,
so the pinned fill-only policy must land with it before that host can gain.
The earlier 20-30 percent estimate and the "no gain on the Spark" line were
wrong: the Spark pool is exactly the full working set, the 4070 pool is not.

Measured on the 4070 at 8K (bench/qwen4-2026-12-06/prefill-cache-ab): off
1,437.3/1,442.5 tok/s, on 818.3/816.2 tok/s, a 43 percent loss. The arm
uploaded 85,907 MiB (2,730 slots, 50,908 misses) because every 2,048-row
chunk refills about 4,000 pairs. The four answers say the same thing; wording
varies between the two off runs as well, so the near-tie difference is not
caused by the slot path. The arm stays opt-in and loses on this host until a
pinned fill-only set exists; the Spark run decides the feature.

Gate: same answer at greedy temperature, prefill and TTFT on both hosts, and
the shutdown hit/miss/upload counters. Kill switch: DS4_QWEN4_PREFILL_CACHE=0.
The pool-0 arm of the earlier plan is inadmissible: without the cache the
admission quote refuses the MIX (quote_overflow).

## Phase C: Qwen4 fused tensor-core prefill kernels

A prefill expert GEMM that decodes Q4 weights to exact fp16 integers, splits
activations into fp16 hi/lo or int8 terms, and accumulates in fp32 on mma.sync.
Our expert GEMMs use the vendored llama.cpp MMQ tiles, and the Spark reaches
about 10% of BF16 peak.

Change: a Qwen4-shaped (width 512, K 512) 64-row tensor-core expert tile and
a dense prefill tile, first as a model-free GEMM benchmark, then behind a
capability predicate. Gate: KL and top-1 against MMQ on 8K and 32K prompts;
the model-free GEMM against the roofline. Biggest work, biggest Spark upside.

## Phase D: wider MTP verify

Our verify is the two-row pair only and MTP is Present, not Qualified.

Change: three- and four-row verify kernels and their compressed-KV rollback,
gated on token-level losslessness and the committed frontier, not bit identity.
Expected 70 to 85-95 tok/s on the 4070 with one extra draft; the acceptance
rate decides, so it is measured per prompt class first.

## Phase E: QSA P times V on tensor cores

The score tile already runs on MMA; the value reduction stays scalar (about
+10% from the score tile alone at 8K).

Change: a 16-query/2-KV PV tile. Expected 5-10% of prefill at short context,
less at 128K. Gate: KL and needle behavior.

## Phase F: pinned expert upload and overlap

Our fill copies are async on the compute stream but still serialize with the
layer's GEMM. Change: a pinned contiguous slot buffer and copy/compute overlap
for the miss path. Expected 12-18% decode on the 4070, small on the Spark.

## Phase G: PLE and admission

PLE: our table is 41 GB BF16 or 20.5 GB FP8 on SSD. Measure 512 versus 2,048
MiB cache on a cold 8K prompt before choosing a smaller quantized table.

Admission: q8 index cache already moved the 128K pool from 2,560 to 3,072 MiB.
A smaller KV format could buy a larger pool or chunk, gated on KL and a
long-context needle.

## Phase H: prefix reuse qualification

Our long-context lane restores at the 8,192-token stride checkpoint only
(turn probe: 3.3 s, cached 8,192), and a bare growing prompt does not restore
at all on HEAD. Fix the deep restore and qualify partial reuse with an
identical resend and a re-rendered continuation before declaring it.

## Not applicable

The 5,700 tok/s figure that scoped these phases is a 24 GiB 4090-class run
with IQ3_XXS experts resident, not a 12 GiB 4070 result; its 13.5 s implies
about 77K tokens and 15.4 GB is not a VRAM figure. That run's 32,768-token
chunk does not fit the 4070's 128K bank at any pool. Multi-GPU, HIP/SYCL/Metal
and NVFP4 paths do not apply.
