# Qwen4-35B Phase 5f: q8_0 QSA index caches

Date: 2026-12-06. Branch `Qwen4`, worktree `/data/ds4-dfm-rs-qwen4`.
Artifact: `Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf`.
Hardware: one RTX 4070 SUPER, 12,282 MiB, CUDA 13.3, `sm_89`, chunk 1024.

## Result

`DS4_QWEN4_INDEX_KV=q8_0` stores the raw and pooled QSA index caches in
GGUF Q8_0 blocks, the cell type `qwen4exp.cpp` keeps its index cells at.
At 128K with the launcher's 128K shape (chunk 1024, MTP on, partial reuse)
the per-bank graph drops from 3,466,806,784 to 2,789,164,544 bytes, 646 MiB,
and the admission ladder moves from a 2,560 MiB pool to 3,072 MiB. F32
remains the engine default; the x86 launcher selects q8_0, the Spark
launcher keeps f32 until its own build runs this gate.

## Format

- One Q8_0 block per 32 values, 34 bytes; a 128-value index row is four
  blocks, 136 B against 512 B of F32. Ten trunk QSA layers plus the MTP
  layer's own state carry the caches.
- The raw cache holds `ctx` rows and the pooled cache `ctx/4` rows.
  `qwen4exp_index_row_bytes` is the single row-size helper for the state
  allocation, the per-forward `ensure` bounds, the graph estimate and the
  prefix/disk copy paths.
- Store: one thread per 32-value block (`qwen4exp_qsa_store_index_k_q8_kernel`).
  The fused qk split keeps the query half in F32 and reuses the same store
  kernel with a source stride.
- Pool: the kernel dequantizes the four raw rows, runs the existing F32
  mean, zero-centred RMSNorm and RoPE, then quantizes the finished 128-value
  row; each warp owns one 32-value block, so the scale is a warp amax.
- Score: the scalar and tiled kernels dequantize the pooled row on read.
  The tiled loader keeps the 132-float tile stride and 16-row reuse.
- The prefix-copy, payload-save and payload-restore paths now price both the
  index rows and the KV rows through their helpers. The q8 KV lane's prefix
  copy had been pricing F32 rows; this change fixes that too.
- The Rust admission quote (`qwen_graph_bytes`, `qwen_qsa_state_bytes`)
  mirrors the row sizing; a unit test pins the 128K per-bank value.

## Numerical gate

Unit parity (`tests/test_qwen4exp_qsa`):

- the q8 raw store is byte-exact against a CPU quantizer that uses the same
  round-to-nearest-even f16 scale and `lrintf` clamp (memcmp of the whole
  cache);
- the pooled q8 row is within one Q8_0 step of the CPU pool
  (max 0.0082, rel RMS 0.00297);
- scalar and tiled block scores match the CPU reference on the dequantized
  pooled rows (max 5.72e-6).

Logits, same prompt, q8 index against F32:

| prompt | top-1 | top-10 | KL | logit cosine |
| --- | --- | --- | --- | --- |
| 2,725 tokens | 760 = 760 | 7 / 10 | 1.17e-3 | 0.98461 |
| 9,045 tokens | 760 = 760 | 8 / 10 | 1.59e-4 | 0.97995 |

Greedy dumps: at 9K tokens both lanes finish the needle sentence with the
answer 7,412; the first divergence is step 2, `states` against `says`, both
high-probability continuations, and the runs differ only in the closing
sentence afterwards. The 31,698-token needle (about 7,900 blocks, top-512
selection) answers 7,412 on both lanes with 26 of 32 greedy ids identical,
diverging in the closing paraphrase after the answer.

## Admission

`--check-config -c 131072 --mtp-mode on --mtp-draft 2 --prefix-reuse partial`
with `DS4_QWEN_PREFILL_CHUNK=1024`, the launcher's 128K shape:

| index | per-bank | pool 3,072 total | pool 3,584 total |
| --- | --- | --- | --- |
| f32 | 3,466,806,784 | 12,573,925,664 (overflow) | overflow |
| q8_0 | 2,789,164,544 | 11,896,283,424 (admits) | 12,433,154,336 (overflow by 192 MiB) |

The pool ladder therefore stops at 2,560 MiB under f32 and reaches its
3,072 MiB cap under q8_0. The 32K CLI log also shows the graph estimate
falling from 1.44 to 1.29 GiB.

## Files

- `ds4.c`: `qwen4exp_index_q8`, `qwen4exp_index_row_bytes`, state allocation,
  graph estimate, copy/save/restore sizing, the four forward call sites.
- `ds4_cuda.cu`: q8 store kernel, q8 pool branch, q8 reads in both score
  kernels, entry validation.
- `ds4_gpu.h`: the `index_q8` parameter on the four index entries.
- `crates/ds4-core/src/serving_host.rs`: env, quote mirror, pinned test.
- `tests/test_qwen4exp_qsa.c`: q8 store/pool/score parity.
- launchers and `start-qwen4-35b-a3b.sh`: the `INDEX_KV` knob.

## Next

- Build `sm_121` and run the same gate on the Spark; the full pool means
  the setting saves unified memory there, not slots.
- Re-measure the 128K frontier with the 3,072 MiB pool (decode hit rate and
  prefill), and the vision lane at its pinned 2,560 MiB.
- V-only `q4_0` remains the next KV option if 128K still needs room; K stays
  q8_0 because the key norms dominate.
