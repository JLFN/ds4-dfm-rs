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

## Before vs After: `ds4-dfm-rs` Baseline vs Round 2 vs Round 3 (Blackwell Decode)

| Metric | Context | Before (`ds4-dfm-rs` Base `438401d5`) | Round 2 (`b4ad5b3f`) | After (Round 3 Decode) | R3 vs Base | R3 vs R2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Server Boot Time | - | 190.15 s | 204.11 s | 206.10 s | +8.4% | +1.0% |
| Warmup Prefill (`2,512` tok) | Warmup | 855.4 t/s (2.9s) | 1,391.9 t/s (1.8s) | **1,327.7 t/s** (1.9s) | **+55.2%** | -4.6% |
| **SSE Prefill Speed (TTFT)** | `2K` (2,149 tok) | 1,184.1 t/s (1.815s) | 1,341.3 t/s (1.602s) | **1,355.6 t/s** (1.585s) | **+14.5%** | +1.1% |
| **SSE Prefill Speed (TTFT)** | `8K` (8,449 tok) | 1,588.3 t/s (5.319s) | 1,885.4 t/s (4.481s) | **1,826.9 t/s** (4.625s) | **+15.0%** | -3.1% |
| **SSE Prefill Speed (TTFT)** | `16K` (16,546 tok) | 1,701.2 t/s (9.726s) | 2,100.2 t/s (7.878s) | **2,110.0 t/s** (7.842s) | **+24.0%** | +0.5% |
| **SSE Prefill Speed (TTFT)** | `32K` (32,750 tok) | 1,670.6 t/s (19.604s) | 2,238.1 t/s (14.633s) | **2,237.2 t/s** (14.639s) | **+33.9%** | -0.0% |
| **SSE Decode Speed** | `2K` (128 tok) | 30.98 t/s | 31.78 t/s | **33.49 t/s** | **+8.1%** | **+5.4%** |
| **SSE Decode Speed** | `8K` (128/126 tok) | 30.96 t/s | 32.87 t/s | **33.17 t/s** | **+7.1%** | **+0.9%** |
| **SSE Decode Speed** | `16K` (128 tok) | 34.58 t/s | 33.89 t/s | **34.35 t/s** | -0.7% | **+1.4%** |
| **SSE Decode Speed** | `32K` (122/128 tok) | 32.16 t/s | 31.75 t/s | **35.24 t/s** | **+9.6%** | **+11.0%** |
| **SSE Decode Speed** | `CODE` (256 tok) | 47.86 t/s | 47.49 t/s | **48.46 t/s** | **+1.3%** | **+2.0%** |
| **Draft Latency (Engine Log)** | `2K` / `8K` / `16K` / `32K` / `CODE` | 7.8 / 7.9 / 8.0 / 8.0 / 7.9 ms | 7.8 / 7.9 / 7.9 / 7.9 / 7.9 ms | **7.1 / 7.0 / 7.1 / 7.2 / 7.0 ms** | **-9.0% to -11.4%** | **-8.9% to -11.4%** |
| **Warmup 6-Row Verify** | 6-row steady | 92.2 ms | 91.9 ms | **89.7 ms** | **-2.5 ms (-2.7%)** | **-2.2 ms (-2.4%)** |
| **Decode ms/token (Engine Log)** | `2K` / `8K` / `16K` / `32K` / `CODE` | 30.7 / 31.6 / 28.6 / 30.3 / 20.8 | 30.0 / 29.4 / 29.2 / 31.1 / 20.9 | **28.7 / 29.2 / 28.8 / 27.5 / 20.4** | **-1.9% to -9.2%** | **-0.7% to -11.6%** |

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
15 files modified (`1,423 insertions(+), 152 deletions(-)`), uncommitted in `/home/leandro/ds4-dfm-rs`:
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
- YoungAi JSON: `/home/leandro/spark_ds41_youngai_bench.json`
- Baseline JSON / log: `/home/leandro/spark_ds41_rs_base_bench.json`, `/home/leandro/spark_ds41_rs_base_server.log`
- Round 1 JSON / log: `/home/leandro/spark_ds41_rs_opt_bench.json`, `/home/leandro/spark_ds41_rs_opt_server.log`
- Round 2 JSON / logs: `/home/leandro/spark_ds41_rs_opt2_bench.json`, `/home/leandro/spark_ds41_rs_opt2_server.log`, `/home/leandro/spark_ds41_rs_opt2_guard.log`
- Round 3 Blackwell Decode JSON / logs: `/home/leandro/spark_ds41_rs_opt3_bench.json`, `/home/leandro/spark_ds41_rs_opt3_server.log`, `/home/leandro/spark_ds41_rs_opt3_guard.log`

---

## Round 3: Blackwell (`sm_121a`) Decode Optimization Details

### Why KV-Cache Porting Was Not the Bottleneck
DeepSeek-V4.1-Flash in `ds4-dfm-rs` already stores compressed MLA KV natively in NVFP4 (`comp_kv`: 256 B FP4 E2M1 + 32 B FP8 E4M3FN scales = 288 B/group in `ds41_kvfmt.h`) and indexer keys in MXFP4 (`72 B/group`), while `st->win[il]` is only 10 MB total across 40 layers. Per-kernel `nsys` profiling (`--cuda-graph-trace=node` on 40 steady `verify nb=6 + draft block=5` rounds) confirmed decode is bound by MoE/dense weight streaming:
- Verify critical path: `v41_vq_gu_persist_n` + `v41_vq_dn_persist_n` (VQ MoE), Q4_K projections (`q_b`, `wo_b`, `wo_a`, `lm_head`, `q_a`), `v41_hc_mix_fused_kernel`, `v41_attn_mma_seg_1pass`, and Engram `wkv`.
- Draft critical path: `v41_fp8blk_gemv_kernel` (`48.1%` of draft), `lm_head` (`24.1%`), Draft VQ MoE (`14.1%`), and `markov_head` BF16 GEMV (`10.1%`).

### Round 3 Optimizations Kept (Zero Spills, Bit-Exact F32 Inputs)
1. **Blackwell PTX FP8BLK GEMV + Fused BF16 Round (`cuda/ds41_fp8blk.cuh`)**:
   - `v41_fp8blk_gemv_ptx_kernel<NT, XB, ROUND_OUT>` uses Blackwell `cvt.rn.f16x2.e4m3x2` PTX, `__ldcs` streaming weight loads, `PF=2` weight/scale preload before `v41_pdl_wait()`, and fused `ROUND_OUT` (eliminating 28 `v41_round_bf16_kernel` nodes from the draft graph: `236 -> 208` nodes).
   - Micro-benchmarked bit-exact (`max_abs=0.000e+00`): `-7.6%` to `-40.3%` across draft projections (`main_proj`, `draft_q_b`, `draft_wo_a`, `draft_wo_b`, `draft_sh_g`, `draft_q_a`).
   - Kill switch: `DS4_DS41_FP8_PTX=0`.
2. **Draft Tower Side-Stream Shared Expert Overlap (`ds4_ds41_forward.inc`)**:
   - Enabled side-stream `fork` for draft tower shared experts inside `v41_moe` (overlaps 3x FP8 shared experts behind 3x draft VQ MoE on disjoint scratch buffers).
   - Combined with FP8BLK PTX, cut draft latency from `7.8-8.0 ms` to `7.0-7.2 ms` (`-9.0%` to `-11.4%`, warmup `9.4 -> 8.4 ms`).
   - Kill switch: `DS4_DS41_DRAFT_FORK=0`.
3. **Single-Pass Multi-Token `hc_mix_fused` (`cuda/ds41_hc.cuh`)**:
   - `v41_hc_mix_fused_nt_kernel<NT>` (`NT=2..8`, PDL-registered) reads the 1.97 MB `W` matrix once per verify batch instead of `NT` times, using `__ldcs` and a single atomic per row (`max_abs=0.000e+00`, `-20.9%` at `NT=6`, `-11.7%` at `NT=5`).
   - Kill switch: `DS4_DS41_HC_MIX_NT=0`.
4. **Q4_K Decode GEMV Tuning (`cuda/ds41_q4k.cuh`)**:
   - Added `ksplit == 1` fast exit in `v41_q4k_finishn` (avoids `__syncthreads()` and shared-memory reduction round-trip on `wo_a`, `q_b`, `lm_head`).
   - `q_a` (`5120 -> 1280`): uses `ksplit = 4` + non-persistent `stage` (faster than `ksplit = 8` across all `NT=2..6`, up to `-10.0 us/layer` at `NT=6`).
   - `q_b` (`1280 -> 32768`): uses non-persistent `stage` for `NT=2..3` (`-7.5 / -4.6 us/layer` vs `pipe`) and direct register-loaded `v41_q4k_gemv1_dir_kernel<NT>` for `NT=4..7` (`-12.6 / -30.8 / -32.4 us/layer` vs `pipe`).
   - Kill switch: `DS4_DS41_Q4K_DEC_OPT=0`.
5. **PDL Registration Table Expansion (`cuda/ds41_primitives.cuh`)**:
   - Raised `V41_PDL_MAX` from `64` to `256` with a one-time overflow warning, ensuring all 1..6-row verify graphs (`1401/1401` and `1399/1399` programmatic edges) and draft graphs (`126/130` programmatic edges) have `0 unsupported kept ordinary` edges.

### Approaches Tested and Rejected on GB10
- **Q4_K BF16 `x` staging (`stage_bf16`/`pipe_bf16` + `x_to_bf16`)**: slower on `wo_b` at `NT=2..4` (`+4.2` to `+18.4 us`) and on `wo_a` across `NT=2..6`, added 129 graph nodes, and introduced 1-ULP BF16 rounding drift; removed.
- **VQ MoE `persist_n` `M=3/4` and prefetch**: `M=3/4` regressed 23-85% due to fewer resident warps; prefetch spilled 8 B on `EXT=1`; left untouched at `(M=2, NW=32)`.
- **BF16 GEMV `__ldcs`** (`markov_head`, `router`) and **FP8BLK `XB=0`**: slower on GB10 (`+0.4%` to `+77%`); rejected.

### Round 3 Verification Summary
- Register spills (`nvcc -Xptxas=-v`): all `28` new Round 3 kernels compiled with `0 bytes` spill stores and `0 bytes` spill loads.
- Guarded full-model benchmark (`spark_ds41_rs_opt3_bench.json`): `host_memory_guard.py` exit `0`, `psi_full_avg10 = 0.0`, `SWAP_DELTA_KB = 0`.
- All 5 DS4.1 CUDA unit tests (`test-ds41-vq`, `test-ds41-moe`, `test-ds41-indexer`, `test-ds41-q4p`, `test-ds41-fp8` with PTX on and `DS4_DS41_FP8_PTX=0`) pass.
- Round 3 modified files (5 files on branch `feat/ds41-hvq-gb10-opt`, uncommitted): `cuda/ds41_fp8blk.cuh`, `cuda/ds41_hc.cuh`, `cuda/ds41_primitives.cuh`, `cuda/ds41_q4k.cuh`, `ds4_ds41_forward.inc`.
