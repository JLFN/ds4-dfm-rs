# DeepSeek-V4.1-Flash-1214 hVQ Optimization Results on DGX Spark (GB10)

## Environment and Test Setup

- Host: `gx10-e1d2` (NVIDIA DGX Spark GB10, `sm_121a`, 48 SMs, 124,543 MiB unified memory, CUDA 13.0, pinned to perf cores `taskset -c 5-9,15-19`)
- Repo: `/home/leandro/ds4-dfm-rs` (base commit `438401d5`, CUDA-Spark Release build)
- Reference engine compared: `/home/leandro/YoungAi/ds4-server` (unmodified)
- Model: `/mnt/models/ds41-1214-vq/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf` (113.56 GB)
- Engram store: `/home/leandro/models/ds41-1214-vq/deepseek-engram`
- Server launch flags: `--cuda --mem-budget-mb 110000 --no-kv-reuse --host 127.0.0.1 --port 18017 --mem-floor-gb 2 --no-update-check` (YoungAi used `--vision-gguf off`)
- Memory safety wrapper: `tools/host_memory_guard.py --max-gib 128 --high-gib 128 --reserve-gib 2 --trip-gib 2 --psi-full-limit 0`
  - Final Round 2 guard result: exit status `0`, `psi_full_avg10 = 0.0`, `SWAP_DELTA = 0` (`Swap` used `305 MiB -> 303 MiB`)
- Benchmark suite: SSE requests (`temperature=0`) over `speed-bench/promessi_sposi.txt` at `2K` (2,149 tok), `8K` (8,449 tok), `16K` (16,546 tok), `32K` (32,750 tok) + `CODE` (44 -> 256 tok), after a `2,512`-token calibration warmup.

---

## Before vs After: `ds4-dfm-rs` Baseline vs Final Optimized

| Metric | Context | Before (`ds4-dfm-rs` Base) | After (Final Opt R2) | Change |
| :--- | :--- | ---: | ---: | ---: |
| Server Boot Time | - | 190.15 s | 204.11 s | +13.96 s |
| Warmup Prefill (`2,512` tok) | Warmup | 855.4 t/s (2.9s) | 1,391.9 t/s (1.8s) | **+62.7%** |
| **SSE Prefill Speed (TTFT)** | `2K` (2,149 tok) | 1,184.1 t/s (1.815s) | **1,341.3 t/s** (1.602s) | **+13.3%** (-0.213s) |
| **SSE Prefill Speed (TTFT)** | `8K` (8,449 tok) | 1,588.3 t/s (5.319s) | **1,885.4 t/s** (4.481s) | **+18.7%** (-0.838s) |
| **SSE Prefill Speed (TTFT)** | `16K` (16,546 tok) | 1,701.2 t/s (9.726s) | **2,100.2 t/s** (7.878s) | **+23.5%** (-1.848s) |
| **SSE Prefill Speed (TTFT)** | `32K` (32,750 tok) | 1,670.6 t/s (19.604s) | **2,238.1 t/s** (14.633s) | **+34.0%** (-4.971s) |
| **SSE Decode Speed** | `2K` (128 tok) | 30.98 t/s | **31.78 t/s** | **+2.6%** |
| **SSE Decode Speed** | `8K` (128/126 tok) | 30.96 t/s | **32.87 t/s** | **+6.2%** |
| **SSE Decode Speed** | `16K` (128 tok) | 34.58 t/s | 33.89 t/s | -2.0% (MTP 1.02 vs 1.12) |
| **SSE Decode Speed** | `32K` (122/128 tok) | 32.16 t/s | 31.75 t/s | -1.3% (MTP 0.92 vs 1.02) |
| **SSE Decode Speed** | `CODE` (256 tok) | 47.86 t/s | 47.49 t/s | -0.8% (MTP 2.34 vs 2.37) |
| **Verify Latency (Engine Log)** | `2K` / `16K` / `32K` / `CODE` | 49.3 / 52.6 / 53.1 / 62.2 ms | **48.1 / 50.9 / 51.9 / 61.8 ms** | **-1.2 to -1.7 ms/round** |

Internal engine prefill throughput (`[v41] prefill ... token`) Before vs After:
- `2K`: `1,240.4 -> 1,415.5 t/s` (**+14.1%**)
- `8K`: `1,614.2 -> 1,936.9 t/s` (**+20.0%**)
- `16K`: `1,717.5 -> 2,135.3 t/s` (**+24.3%**)
- `32K`: `1,679.8 -> 2,259.7 t/s` (**+34.5%**)

---

## Full 4-Way Progression: `YoungAi` vs `ds4-dfm-rs` (Baseline -> Round 1 -> Round 2 Final)

### Prefill Throughput (SSE `tok/s` and TTFT `s`)

| Context | Prompt Tokens | YoungAi | `ds4-dfm-rs` Base | `ds4-dfm-rs` Round 1 | `ds4-dfm-rs` Round 2 Final | Final vs Base | Final vs YoungAi |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boot Time | - | 535.24 s | 190.15 s | 202.10 s | 204.11 s | +7.3% | **-61.9% (2.62x faster)** |
| `2K` | 2,143 / 2,149 | 889.4 t/s (2.409s) | 1,184.1 t/s (1.815s) | 1,243.1 t/s (1.729s) | **1,341.3 t/s (1.602s)** | **+13.3%** | **+50.8%** |
| `8K` | 8,428 / 8,449 | 1,010.3 t/s (8.342s) | 1,588.3 t/s (5.319s) | 1,714.0 t/s (4.929s) | **1,885.4 t/s (4.481s)** | **+18.7%** | **+86.6%** |
| `16K` | 16,504 / 16,546 | 1,029.5 t/s (16.031s) | 1,701.2 t/s (9.726s) | 1,847.8 t/s (8.954s) | **2,100.2 t/s (7.878s)** | **+23.5%** | **+104.0% (2.04x)** |
| `32K` | 32,669 / 32,750 | 1,041.3 t/s (31.375s) | 1,670.6 t/s (19.604s) | 1,824.4 t/s (17.951s) | **2,238.1 t/s (14.633s)** | **+34.0%** | **+114.9% (2.15x)** |

### Decode Throughput & MTP Round Breakdown

| Context | YoungAi (`dc`) | Base (`dc` / accept / round) | Round 1 (`dc` / accept / round) | Round 2 Final (`dc` / accept / round) |
| :--- | ---: | ---: | ---: | ---: |
| `2K` | 31.99 t/s | 30.98 t/s (0.86/5, 57.2 ms) | 32.91 t/s (1.06/5, 58.4 ms) | 31.78 t/s (0.87/5, 56.0 ms) |
| `8K` | 31.95 t/s | 30.96 t/s (0.83/5, 57.8 ms) | 33.95 t/s (1.05/5, 59.8 ms) | 32.87 t/s (1.00/5, 58.8 ms) |
| `16K` | 32.67 t/s | 34.58 t/s (1.12/5, 60.7 ms) | 31.56 t/s (0.81/5, 56.4 ms) | 33.89 t/s (1.02/5, 58.8 ms) |
| `32K` | 33.60 t/s | 32.16 t/s (1.02/5, 61.2 ms) | 33.96 t/s (1.19/5, 64.0 ms) | 31.75 t/s (0.92/5, 59.9 ms) |
| `CODE` | 46.73 t/s | 47.86 t/s (2.37/5, 70.1 ms) | 48.82 t/s (2.62/5, 73.6 ms) | 47.49 t/s (2.34/5, 69.7 ms) |

Note on runtime configuration selected in Round 2 Final (`ds4rs_opt2`):
- `MemAvailable` after loading 113.56 GB weights (`--mem-budget-mb 110000`) was `10,982 MiB`, so auto chunk sizing selected `prefill chunk cap 3072` (up from `2048`).
- `mla64 prefill(2B) shared 49 KB enabled`, `decode(1p) tensor-core shared 25 KB enabled`, `indexer score on tensor cores`, and `vq-prefill FP8 tensor-core path` all active.
- CED tail split (`v41_chunk_nc`) kept non-final chunks on the 20-layer CED encoder path and isolated only the final `128`-token window (`DS4_N_SWA`) on the 40-layer full path, preventing 2K (`2,149`) and 8K (`8,449`) from running 2,000+ extra tokens through layers 20-39.
- Output hashes matched exactly on `2K` vs Baseline (`sha=e24713229d8792b9`) and `CODE` vs YoungAi (`sha=f51b459074cc338f`); minor 1-ULP BF16 rounding ties shifted long-prompt continuation branching while keeping coherent summaries.

---

## Model-Free Kernel Micro-Benchmarks & Unit Tests on GB10

| Kernel Micro-Benchmark (`test_ds41_opts`) | Baseline (`* =0`) | Optimized | Speedup | Parity Check |
| :--- | ---: | ---: | ---: | :--- |
| `hc_mix(2048)` -> `hc_mix_bf16(2048)` | 1.535 ms | **0.970 ms** | **-36.8%** | `hc_bf16_xn`: `max_abs=0.000e+00` (bit-exact) |
| `hc_fused(2048)` -> `hc_fused_bf16(2048)` | 1.123 ms | **0.724 ms** | **-35.5%** | `hc_bf16_xn`: `max_abs=0.000e+00` (bit-exact) |
| `hc_post(2048)` -> `hc_post_bf16(2048)` | 1.703 ms | **0.930 ms** | **-45.4%** | `hc_bf16_post_pre`: `max_abs=0.000e+00` (bit-exact) |
| `hc_post(1)` decode (`blockDim=64`) | 4.384 us | **3.136 us** | **-28.5%** | F32 exact match |
| `attn+rope+wo(2048)` (`mla64` + fused `wo_a`) | 37.274 ms | **22.823 ms** | **-38.8%** | `rel_rms=8.385e-04`, `max_abs=6.250e-02` (`MLA64=0`: `0.000e+00`) |
| `attn_dec_posd(M=1)` (`1pass` decode) | 0.077 ms | **0.055 ms** | **-28.6%** | `1pass` vs `2pass` online softmax |
| `attn_dec_posd(M=6)` (`1pass` verify) | 0.420 ms | **0.271 ms** | **-35.5%** | `max_abs=6.104e-05`, `rel_rms=1.965e-03` |
| `idx(ng=1024, M=1 / M=6)` (s8 MMA) | 20.7 / 35.0 us | **8.64 / 9.34 us** | **-58.3% / -73.3%** | - |
| `idx(ng=4096, M=1 / M=6)` (s8 MMA) | 28.8 / 120.9 us | **9.63 / 15.49 us** | **-66.6% / -87.2%** | `rel_rms=4.358e-04` PASS |
| `idx(ng=16384, M=1 / M=6)` (s8 MMA) | 81.6 / 441.3 us | **13.66 / 36.80 us** | **-83.2% / -91.7%** | - |
| `q4k_pair_kvqa(M=1 / M=6)` | 26.6 / 76.8 us | **23.52 / 72.00 us** | **-11.7% / -6.3%** | `kv`, `qa` `max_abs=0.000e+00` PASS |
| `q4k_pair_gu(M=1 / M=6)` | 73.0 / 131.2 us | **68.86 / 117.60 us** | **-5.7% / -10.3%** | `gate` `0.000e+00`; `up(M=6)` `rel_rms=2.687e-05` (`ksplit=4` vs `8`) |

Register/spill verification (`nvcc -Xptxas=-v`):
- All new Round 2 kernels (`ds4_sparse_attn_mla64_kernel`, `v41_attn_mma_seg_1pass_kernel`, `v41_hc_post_bf16_vec4_kernel`, `v41_hc_fused_kernel<__nv_bfloat16>`, `v41_hc_pre_kernel<__nv_bfloat16>`, `v41_hc_dots_kernel`, `v41_q4k_gemv1_pair_{pipe,stage}_kernel<1..8>`, `v41_engram_gate_kernel<__nv_bfloat16>`) compiled with `0 bytes` spill stores / loads.
- `v41_vq_gu_persist_kernel` and `v41_vq_dn_persist_kernel` remained untouched at 64 registers, 0 spills, 67% occupancy.

Existing CUDA unit tests (all PASS):
- `make test-ds41-vq`: PASS (all v3/v2 blobs bit-exact)
- `make test-ds41-moe`: PASS (8 cases)
- `make test-ds41-indexer`: PASS (`s8` MMA on and `DS4_DS41_IDX_MMA_DEC=0`)
- `make test-ds41-q4p`: PASS (`q4p` on and `DS4_DS41_Q4P=0`)
- `make test-ds41-fp8`: PASS (9 cases)

---

## Summary of Optimizations Implemented

1. **Prefill Attention `mla64` (`cuda/ds41_attn_mma.cuh`)**:
   - `ds4_sparse_attn_mla64_kernel`: 1 CTA per token handles all 64 MQA heads (`grid(n_tok, 1)`, 256 threads = 4 head groups x 2 dim halves, `KT=32`, 49 KB shmem), cutting KV gathers and FP4 unpacks by 4x and keeping online softmax + `P` fragment packing in registers.
   - Outputs BF16 `o16` directly and fuses inverse-RoPE packing into `glmvq_q4p` `wo_a` (`cuda/ds41_q4k.cuh`, `ds4_ds41_forward.inc`).
2. **BF16 Hyper-Connection State & Skip Unread `st->x` (`cuda/ds41_hc.cuh`, `cuda/ds41_dense.cuh`, `cuda/ds41_engram.cuh`, `cuda/ds41_draft.cuh`, `ds4_ds41_gpu.cuh`, `ds4_ds41_forward.inc`)**:
   - Halved prefill `hc` stream traffic (`__nv_bfloat16` state, bit-identical to `v41_bf16r` F32 values).
   - Passed `x = NULL` in `v41_hc_half` when trace is off, eliminating 3.2 GB of unread writes per 2K chunk.
   - `v41_hc_dots_kernel`, warp-tail `v41_hc_fused_kernel`, and vectorized decode `v41_hc_post_vec4_kernel` / `v41_hc_post_bf16_vec4_kernel`.
3. **1-Pass Decode/Verify Attention + Paired Q4_K GEMV + Tensor-Core Indexer (`cuda/ds41_attn_mma.cuh`, `cuda/ds41_q4k.cuh`, `cuda/ds41_indexer_mma.cuh`, `ds4_ds41_graph.inc`)**:
   - `v41_attn_mma_seg_1pass_kernel` cuts decode/verify KV reads and `QK^T` MMAs in half.
   - `v41_q4k_gemv1_pair_{pipe,stage}_kernel` fuses `(kv, q_a)` and shared `(gate, up)` GEMVs for `n_tok <= 8`, reducing kernel launches and `xn` reads.
   - Enabled `s8` tensor-core indexer scoring inside CUDA decode/verify graphs (`2.35x` to `12.31x` faster than scalar across 2K-32K).
4. **Memory-Aware Chunk Cap & CED Tail Split (`ds4_ds41_forward.inc`)**:
   - `v41_prefill_chunk_cap()` scales chunk cap (`2048 / 3072 / 4096`) from `/proc/meminfo` `MemAvailable` (`DS4_V41_CHUNK` overrides).
   - `v41_chunk_nc()` isolates only the final 128-token SWA window on the 40-layer pass (`rem > 640`), keeping prefix chunks on the 20-layer CED encoder pass.
5. **Dynamic PDL Registration & Vectorized VQ Reduce (`cuda/ds41_dense.cuh`, `cuda/ds41_fp8blk.cuh`, `cuda/ds41_vq_prefill_fp8.cuh`, `ds4_ds41_gpu.cuh`)**:
   - Registered small decode/draft/PDL kernels and added `vqf_reduce_vec4_kernel`.

### Modified Files (`git diff --stat`)
15 source files modified (`1,423 insertions(+), 152 deletions(-)`):
- `cuda/ds41_attn.cuh`, `cuda/ds41_attn_mma.cuh`, `cuda/ds41_dense.cuh`, `cuda/ds41_draft.cuh`, `cuda/ds41_engram.cuh`, `cuda/ds41_fp8blk.cuh`, `cuda/ds41_hc.cuh`, `cuda/ds41_indexer.cuh`, `cuda/ds41_indexer_mma.cuh`, `cuda/ds41_q4k.cuh`, `cuda/ds41_vq_prefill_fp8.cuh`
- `ds4_ds41_forward.inc`, `ds4_ds41_gpu.cuh`, `ds4_ds41_graph.inc`, `ds4_gpu.h`

### Runtime Kill Switches (`=0` disables)
- `DS4_DS41_ATTN_MLA64=0` (revert prefill 64-head attention to 16-head MMA)
- `DS4_DS41_ATTN_FUSE_PREP=0` (revert fused inverse-RoPE + BF16 `wo_a`)
- `DS4_DS41_ATTN_DEC_1PASS=0` (revert 1-pass decode attention to 2-pass)
- `DS4_DS41_HC_BF16=0` (revert prefill BF16 `hc` state to F32)
- `DS4_DS41_HC_DOTS=0`, `DS4_DS41_HC_OPT=0` (revert mHC dot/fused/post kernels)
- `DS4_DS41_IDX_MMA_DEC=0` (revert decode `s8` tensor-core indexer to scalar)
- `DS4_DS41_Q4_PAIR_DEC=0` (revert paired Q4_K decode GEMVs)
- `DS4_DS41_VQ_REDUCE_VEC=0` (revert vec4 VQ reduce)
- `DS4_DS41_CED_TAIL=0` (revert CED final 128-token split)
- `DS4_V41_CHUNK=<256..4096>` (override automatic prefill chunk cap)

### Raw Benchmark Artifacts
- YoungAi JSON: `docs/evidence/deepseek41-1214-hvq-spark-2026-12-16/youngai_bench.json`
- Baseline JSON: `docs/evidence/deepseek41-1214-hvq-spark-2026-12-16/ds4rs_base_bench.json`
- Round 1 JSON: `docs/evidence/deepseek41-1214-hvq-spark-2026-12-16/ds4rs_opt_r1_bench.json`
- Round 2 Final JSON: `docs/evidence/deepseek41-1214-hvq-spark-2026-12-16/ds4rs_opt_r2_bench.json`
