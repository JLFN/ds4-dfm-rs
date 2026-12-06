# Qwen4 engine phases from the Strata study

Source: the Strata repository at commit 209be8e6 (2026-12-05), read against
this worktree at 56b8cd0f. Only mechanisms that fit our GGUF Q4_K/Q8_0
artifact, one sm_89 or sm_121 device, and the native ds4 boundary are listed.
Estimates are the report's; each phase replaces them with a measurement.

Order follows the project phase rule: input paths, then prefill, then TTFT,
then plain decode, then MTP, then media. Each phase lands alone with its gate.

## Phase A: prefill chunk auto (engine)

Strata picks the largest prompt chunk the device admits (q36_engine.cu:5488-5510:
512 3,390, 1,024 4,495, 2,048 5,353, 4,096 5,750 tok/s on an R9700) and
halves when the graph does not fit. Ours defaulted to 256 and the lanes pinned
1,024/2,048.

Change: DS4_QWEN_PREFILL_CHUNK=auto (or unset) starts at 4,096 and halves at
the bank allocation until qwen4exp_graph_alloc succeeds; the host quote prices
the 256 floor because it runs before the pool. Measured on the 4070 at 8K:
1,024 rows 1,139-1,198 tok/s, 2,048 rows 1,409-1,435 (+20%), 4,096 refused by
the fit check. Gate: same prompt output, prefill/TTFT at 8K and 128K on both
hosts. Kill switch: numeric env value.

## Phase B: resident experts during prefill

Strata reads hot (layer, expert) pairs from the VRAM slab and cold ones from
pinned host memory through one pointer table (q4_tier.hpp:1-12,
q4_moe.cu:847-861). Our cache bypasses prefill whenever n_tokens > 2
(ds4_qwen4_cache.inc:1-22, ds4.c:27050-27068), so a 2,048-row chunk reads all
256 experts per layer over PCIe even though the pool holds 2,730 of 10,240
pairs.

Change: a prefill routing map (rows x top-k slot ids) and a slot-path grouped
GEMM that falls back to the resident map on a miss. Expected 20-30% prefill on
the 4070 at the 4,608 MiB pool; no gain on the Spark, where all experts are
resident. Gate: pool 0 versus 4,608 A/B, same output, PCIe bytes.

## Phase C: Qwen4 fused tensor-core prefill kernels

Strata decodes Q4 weights to exact fp16 integers, splits activations into
fp16 hi/lo or int8 terms, and accumulates in fp32 on mma.sync
(q4_prefill.hpp:1-6, q4_moe.cu:492-496, 1187-1199). Our expert GEMMs use the
vendored llama.cpp MMQ tiles, and the Spark reaches about 10% of BF16 peak.

Change: a Qwen4-shaped (width 512, K 512) 64-row tensor-core expert tile and
a dense prefill tile, first as a model-free GEMM benchmark, then behind a
capability predicate. Gate: KL and top-1 against MMQ on 8K and 32K prompts;
the model-free GEMM against the roofline. Biggest work, biggest Spark upside.

## Phase D: wider MTP verify

Strata runs four drafts with 40.3% acceptance on V100 and 72.0% on a 5090,
gaining 15-32% decode (docs/QWEN4_35B.md:169-192). Our verify is the two-row
pair only and MTP is Present, not Qualified.

Change: three- and four-row verify kernels and their compressed-KV rollback,
gated on token-level losslessness and the committed frontier, not bit identity.
Expected 70 to 85-95 tok/s on the 4070 with one extra draft.

## Phase E: QSA P times V on tensor cores

Strata computes both score and PV with m16n8k16 fp16 (qsa_prompt_attn.cu:60-88).
Our MMA covers the score tile; the value reduction stays scalar (about +10%
from the score tile alone at 8K).

Change: a 16-query/2-KV PV tile. Expected 5-10% of prefill at short context,
less at 128K. Gate: KL and needle behavior.

## Phase F: pinned expert upload and overlap

Strata stages uploads and overlaps them with compute. Our decode does blocking
copies and a per-layer synchronize. Change: a pinned contiguous slot buffer and
copy/compute overlap for the miss path. Expected 12-18% decode on the 4070,
small on the Spark.

## Phase G: PLE and admission

PLE: Strata ships the table at 11.5-21.8 GB in host RAM; ours is 41 GB BF16 or
20.5 GB FP8 on SSD. Measure 512 versus 2,048 MiB cache on a cold 8K prompt
before choosing a smaller quantized table.

Admission: q8 index cache already moved the 128K pool from 2,560 to 3,072 MiB.
A smaller KV format could buy a larger pool or chunk, gated on KL and a
long-context needle.

## Phase H: prefix reuse qualification

Our long-context lane restores at the 8,192-token stride checkpoint only
(turn probe: 3.3 s, cached 8,192), and a bare growing prompt does not restore
at all on HEAD. Strata reports 70.7% cache hits across agent turns. Fix the
deep restore and qualify partial reuse with an identical resend and a
re-rendered continuation before declaring it.

## Not applicable

The 5,700 tok/s tuple is a 24 GiB 4090-class run with IQ3_XXS experts resident,
not a 12 GiB 4070 result; the 13.5 s implies about 77K tokens and 15.4 GB is
not a Strata VRAM figure. Strata's native pack, codes and slab kernels do not
drop into our GGUF layout. The q36 32,768-token chunk does not fit the 4070's
128K bank at any pool. Multi-GPU, HIP/SYCL/Metal and NVFP4 paths do not apply.
