# Qwen4-35B Phase 5b: q8_0 QSA KV

Date: 2026-12-05. Branch `Qwen4`, worktree `/data/ds4-dfm-rs-qwen4`.
Artifact: `Qwen4-35B-A3B-MQ-Q4K.gguf`, sha256 `1de0ab3d...`.
Hardware: one RTX 4070 SUPER, 12,282 MiB, CUDA 13.3, `sm_89`.

## Result

`DS4_QWEN4_KV=q8_0` stores the main QSA K/V rows in GGUF Q8_0 blocks, the
llama.cpp `-ctk q8_0 -ctv q8_0` shape. The 128K graph drops from 6.08 GiB
to 2.41 GiB, so 128K now admits with a 4,608 MiB expert pool at 9,619 MiB
peak. 32K still admits with the full 6,144 MiB pool (0.80 GiB graph,
11,083 MiB peak).

## Format

- One Q8_0 block per 32 values: `uint16_t d` (f16) + 32 int8, 34 bytes.
  The scale is `amax/127`, the GGUF Q8_0 contract already used by
  `cuda_block_q8_0` (ds4_cuda.cu:130-136).
- A K or V row is 512 values = 16 blocks = 544 B, against 2,048 B F32.
  At 128K the pair is 1.39 GiB against 5.24 GiB.
- The index caches (`raw_index`, `pooled_index`) stay F32: they are
  0.78 GiB at 128K and their own gate is a separate unit.
- The row size is one helper (`qwen4exp_kv_row_bytes`), so the state
  allocation, the `ensure` bounds, the graph estimate and the kernel byte
  checks all price the same bytes.
- Qwen3.8 keeps F32: the knob is gated to `ModelFamily::Qwen4`, and its
  24-head fused/gqa12 lane refuses a q8 cache before any launch.

## Numerical gate

Long prompt: 1,720 words (about 2,200 tokens), `--dump-logits`, F32
against q8_0.

| Measure | Value |
| --- | --- |
| top-1 | identical (id 760) |
| top-10 overlap | 9 / 10 |
| KL(q8 || F32), top-100 union | 8.70e-4 |
| mean logit shift | +0.260 |
| centered logit RMS | 0.526 |
| logit cosine | 0.96703 |

Greedy 64-token dump with `--dump-logprobs` on the same prefix:

- token agreement 64 / 64;
- NLL delta (q8 - F32) mean -0.00224 nats, max |delta| 0.0686.

The 255-token `Count from 1 to 120` stream is identical between the two
lanes. The F32 QSA kernel test passes unchanged
(`test-qwen4exp-qsa`: fused vs split 1.27e-07, split vs serial 7.45e-08).

## Admission and timing

| Shape | Graph | Peak | Pool | Hit | Wall (127 tokens) |
| --- | --- | --- | --- | --- | --- |
| 4K, pool 6144 | 0.28 GiB | 11,287 MiB | 91 slots | 93.2% | 3.34 s (62 tokens) |
| 32K, pool 6144 | 0.80 GiB | 11,083 MiB | 91 slots | 89.6% | 4.24 s |
| 128K, pool 4608 | 2.41 GiB | 9,619 MiB | 68 slots | 88.4% | 4.26 s |

Pool frontier at 128K: 4,608 MiB admits; 5,120 MiB is refused (free
2.26 GiB against 2.41 + 0.256 GiB). The 6,144 MiB pool still serves 32K.

## Files

- `ds4.c`: `qwen4exp_kv_q8`, `qwen4exp_kv_row_bytes`, state sizing, graph
  estimate, the two call sites.
- `ds4_cuda.cu`: `qwen4exp_qsa_store_kv_q8_kernel`,
  `qwen4exp_q8_cache_value`, the generic score and reduce branches.
- `ds4_gpu.h`: the `kv_q8` parameter on the store and attention entries.
- `tests/test_qwen4exp_qsa.c`: the F32 calls pass 0.

## Next

- The index caches are the remaining 0.78 GiB at 128K; quantizing them
  follows the same block layout, but llama.cpp keeps them in the same
  cell type, so this is the last KV term.
- Re-test 6,144 MiB at 128K after that: the graph would be about 1.9 GiB,
  which still exceeds the 1.2 GiB free at that pool; 4,608-5,120 MiB is
  the likely 128K range on this card.
- Prefill at 128K is untested; all runs here prefill a short prompt and
  decode. A 2K/8K/32K/128K prefill sweep is the next measurement.
