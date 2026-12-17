# DeepSeek V4.1 Flash 1214 post-train serving overlay on DGX Spark (GB10)

Date: 2026-12-17. Host: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs,
124,543 MiB unified memory), CUDA 13.0, driver 580.196.07. Artifact:
`DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf` (113,556,639,424 B)
with the ② restore sidecar and the ③ `posttrain-restore-20261215` pack.

## Scope and source of truth

The ③ serving overlay has three pieces: the low-rank MoE amplifier
`amp_Lnn.bin` (`y += x·(B·A)` f32, then bf16 round at the MoE output), the
residual output head `head_fp4.bin` (`logits += alpha·(x·W_fp4ᵀ)`), and the
Rust mount/validation path that merges ② and ③ by rank and folds the mount
identity into the KV-cache identity. The ④ over-refusal calibration overlay
(`--posttrain-cal DIR|off|none`, `posttrain-cal-20261215`) extends the same
merge path to three directories (②+③+④). The post-train trainer/studio
remains out of scope.

Reference engines:
- ③ serving overlay: `fodelf/YoungAi` restructure commit
  `d38d9650550fed5c4ce093ab78671b64c6151bab` (note: restructure HEAD
  `fbd91fbe` has `ds[2]` only and no ④).
- ④ over-refusal calibration overlay: `fodelf/YoungAi` branch `qianwen`
  commit `ec2a3717c189cef30b1aea581f036021eeef69d4`:
  - `src/core/core_v41_amp.c:238-266` (`v41_gr_load`): 3-dir elementwise gain
    product (`dirs[3] = { amp_dir, pt_dir, cal_dir }`).
  - `src/core/core_v41_amp.c:354-419` (`v41_amp_load`): `base.fnv` gate on
    both ③ (`:360`) and ④ (`:361`) against ②, `rb_Lnn.bin` from ② only
    (`:362`), `head_fp4.bin` from ③ only (`:405`), and ②+③+④ rank
    concatenation (`ds[3]`, `:367-380`, cap `8192`, β on ② `A` only at `:372`).
  - `src/core/core_v41_state.c:78-90` (`v41_state_plugins`): naked-base check
    across all 3 dirs and once-per-process ③/④-without-② warning (`:83-84`).
  - `src/core/core_v41_api.c:107-119` (`ds4_engine_v41_set_posttrain_cal_dir`):
    `--posttrain-cal off` or `none` disables ④ (`NULL`).
  - `src/cli/cli_opts.c:272-273` and `src/server/server_config.c:109,307-308`:
    `--posttrain-cal DIR|off` flag parsing.

Contract points read from the engine source (③):

- `src/core/core_v41_amp.c:453-465` (`v41_amp_apply`): two `cublasSgemm`
  calls, `T = x·Bᵀ` and `y += Aᵀ·Tᵀ`, followed by `bf16` rounding.
- `src/core/core_v41_exit.h:14-30`, `src/core/core_v41_exit.c:57-101`:
  64-byte `head_fp4.bin` header (`'H124'` magic `0x34323148`, version 1,
  rows, cols, alpha, `total_bytes`, fnv) and exact-size validation.
- `src/core/core_v41_exit.c:298-345` (`v41_exit_apply`): adds the fp4x32
  residual to the f32 logits.
- `src/cuda/cuda_v41_1.inc.cu:176-238` and
  `src/cuda/cuda_v41_4.inc.cu:52-334`: the fp4x32 GEMV (`n <= 8`) and
  bf16 tensor-core GEMM arms.

Artifact identity from the `posttrain-restore-20261215` pack (42 files,
456,499,764 B):

| item | measured / pinned value |
| --- | --- |
| directory aggregate sha256 | `8261df06ec69c7c44f6676a3432f0a543bf6cdbcbc6504a254cb76d2e6e70692` |
| `base.fnv` | `68d533677e36ae8a 63` |
| `amp_L00.bin`, `amp_L39.bin` | 2,621,452 B each (header `5120`, `64`, type `1`) |
| `head_fp4.bin` | 351,641,664 B; header magic `34323148`, version `00000001`, rows `0001f900` = 129,280, cols `00001400` = 5,120, alpha `3f800000` = 1.0 |

Artifact identity from the ④ `posttrain-cal-20261215` pack at
`wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF` revision
`9fd94f091546070b958daf6c30ecb75607d62021` (41 files, 52,429,300 B):

| item | measured / pinned value |
| --- | --- |
| directory aggregate sha256 | `f948993c9b11202a5e13ccf9d8fa4c106c6871ae67363f87fc9257fc4b71f250` |
| `base.fnv` | `68d533677e36ae8a 63` (20 B, matches ② restore sidecar) |
| `amp_L00.bin`..`amp_L39.bin` | 40 files × 1,310,732 B each (rank-32 f32, `D=5120`) |

The `base.fnv` value matches the ② restore sidecar fingerprint printed by
the launcher's `verify` record (`.verified` matches the bytes on disk).
`bash start-ds41-1214-1bit-unc.sh verify` passed all artifact digests,
including the posttrain directory aggregate, before the server was started.

## What changed

- `cuda/ds41_posttrain.cuh`: device implementation of the amp store/apply
  (`g_v41_amp`, two `cublasSgemm` calls, bf16 round), `head_fp4` header
  validation and load, `n <= 8` fp4x32 GEMV (one warp per output row,
  engine nibble/E8M0 decode), `n > 8` bf16 weight-staging `cublasGemmEx`,
  and pre-growth of the amp T and head bf16 scratch before graph capture.
- `ds4_ds41_forward.inc`: amp apply at the MoE output for non-draft arrays;
  head residual at both head paths (`head_last_only` n=1 and full n-row);
  host bridge entry points for amp mount and head load/clear.
- `ds4_ds41_graph.inc`: `ds4_gpu_v41_posttrain_scratch_prepare(n,
  DS4_N_EMBD, DS4_N_VOCAB)` before `st->graph = 1` so no captured kernel
  allocates.
- `ds4_ds41_gpu.cuh`, `ds41_forward.h`, `ds4_gpu.h`,
  `native/bridge/ds4_bridge.{c,h}`, `crates/ds4-sys/src/lib.rs`: bridge
  declarations and FFI.
- `crates/ds4-core/src/sidecar.rs`: `HeadFp4::read` validation (magic,
  version, rows/cols, cols % 32, finite alpha, `total_bytes == 64 +
  rows·(cols/32)·17`, exact file size); missing file is a valid no-head.
- `crates/ds4-core/src/v41_run.rs`: validates `head_fp4` before any device
  write; merges ② and ③ amp by rank; mounts amp and head; folds their
  fields into the mount digest and cache identity; head-only posttrain
  directories mount without refusing.
- `tests/test_ds41_posttrain.cu`, Makefile target `test-ds41-posttrain`,
  `.gitignore`; Rust tests in `crates/ds4-core/tests/zchain.rs` and
  `crates/ds4-core/src/v41_run.rs`.
- `docs/models/deepseek41-flash.md`, `docs/architecture/proposals/ds41-posttrain-plan.md`,
  `CHANGELOG.md`, and the Spark launcher's `--posttrain` plumbing.

Named deviations from the engine, recorded in `cuda/ds41_posttrain.cuh`:

1. The fp4x32 GEMV reads the f32 activation for every `n`; the engine
   stages a bf16 copy for `n > 1` (values are on the bf16 grid by engine
   contract).
2. The head residual accumulates directly into the logits with
   `cublas beta=1` instead of a temporary tensor plus axpy; the 1214 alpha
   is 1.0 and the add is one f32 addition per element.
3. The amp `cublasSgemm` re-binds the process 32 MiB cuBLAS workspace
   after `cublasSetStream`; see the PDL section below.

## CUDA and Rust checks on GB10

`make test-ds41-posttrain` (synthetic amp D=64, K=2, N=3 and head R=8,
C=64, alpha=0.5, missing/header-mismatch refusals):

```
amp y += xBA             PASS (max abs 1.526e-05, scale 1.534e+00)
amp bf16 round           PASS (max abs 1.221e-04, scale 1.531e+00)
amp cleared no-op        PASS (max abs 0.000e+00, scale 1.500e+00)
head fp4 n=1             PASS (max abs 0.000e+00, scale 3.069e+00)
head fp4 n=3             PASS (max abs 0.000e+00, scale 6.216e+00)
head fp4 n=8             PASS (max abs 0.000e+00, scale 6.216e+00)
head fp4 n=9             PASS (max abs 0.000e+00, scale 6.216e+00)
DS41 posttrain (amp + head_fp4): PASS (0 failures)
```

Local Rust checks: `cargo test -p ds4-core --test zchain` 9 passed;
`cargo test -p ds4-core --lib posttrain` passed
(`posttrain_head_only_mounts_head`); `cargo fmt --all --check` clean.

## PDL edge rewrite regression after mounting the amp

First live boot with the overlay logged repeated:

```
ds4: [graph] decode step captured: 1708 nodes (0 edges made programmatic, 1441 unsupported kept ordinary)
```

against the pre-overlay baseline `1467 nodes (1401 edges made programmatic,
0 unsupported kept ordinary)`. The 208-node draft graphs still made 130
programmatic edges, so the rewrite itself worked.

Cause: for `n > 1` on GB10 TF32 math, cuBLAS's default-pool workspace path
(selected by `cublasSetStream`) allocates workspace through async memory
nodes that stream capture records as `MemAlloc`/`MemFree` nodes (one pair
per amp layer). CUDA forbids dependency removal on any graph containing
allocation or free nodes: `/usr/local/cuda/include/cuda_runtime_api.h:11516`,
"Dependencies cannot be removed from graphs which contain allocation or
free nodes. Any attempt to do so will return an error." The rewrite loop
therefore received `cudaErrorNotSupported` for every eligible edge and kept
all 1441 edges ordinary.

Fix (`cuda/ds41_posttrain.cuh`, `ds4_gpu_v41_amp_layer_apply`): re-bind
`g_cublas_ws` with `cublasSetWorkspace` after `cublasSetStream` before the
two amp Sgemms. `cublasSetStream` still resets the workspace at every other
ds41 cuBLAS call site; only the amp path uses the bound 32 MiB workspace.

Probe evidence on this GB10 (synthetic K=64, D=5120, n=1..8, one-layer and
40-layer captured graphs):

| config | n | graph nodes | MemAlloc/MemFree | PDL rewrite |
| --- | ---: | --- | --- | --- |
| TF32, workspace bound before `cublasSetStream` (old) | 2..8 | 8 (6 kern + alloc + free) | 1 / 1 per layer | 0 rewritten, 2 kept ordinary |
| TF32, workspace bound after `cublasSetStream` (fix) | 1..8 | 5 (n=1), 6 (n=2..8), 240 for 40 layers at n=6 | 0 / 0 | 119 rewritten, 0 kept ordinary (40-layer n=6) |
| TF32, no workspace, default math | 6 | 200 for 40 layers | 0 / 0 | 119 rewritten, 0 kept ordinary |

Numerical check at `n=2` and `n=6`, `K=64`, `D=5120`: default-pool vs
bound-workspace outputs have 0 bit differences (max abs diff `0.000e+00`);
max error vs f64 reference is `3.700e-07` (n=2) and `5.747e-07` (n=6) for
both. Workspace poison check (0x00 vs 0xFF prefill) is 0 across n=1..8.

Live server log after rebuilding and restarting with the fix:

```
ds4: [pt124] head_fp4 mounted: rows=129280 cols=5120 alpha=1.0000 bytes=351641600
ds4: [v41] zchain mount: gr=38 rb=25 amp=40 head=1 from ... + posttrain
ds4: [v41] zchain mount: cached (identity 1/14530152091307487885)
ds4: [v41] DSpark drafter armed: 3 towers x 128 experts top-3 (VQ blob), block 5, target layers L37 L38 L39
ds4: [graph] decode step captured: 1633 nodes (1441 edges made programmatic, 0 unsupported kept ordinary)
ds4: [graph] decode step captured: 1629 nodes (1441 edges made programmatic, 0 unsupported kept ordinary)
ds4: [graph] decode step captured: 1630 nodes (1441 edges made programmatic, 0 unsupported kept ordinary)
```

The 1441 programmatic edges are 1401 baseline edges plus 40 new
`round_bf16` nodes in the amp path; 0 are kept ordinary.

## Built binary and live serving

| artifact | value |
| --- | --- |
| Spark server binary | `ds4-server`, 57,595,256 B, 2026-12-17 10:19 |
| sha256 | `b64bcc68d95093ac5a82de9066bd842b1e4993d2907258040585e6364381cc16` |
| `ds4_cuda.o` | 46,976,736 B, 2026-12-17 10:19 |
| previous posttrain build kept as | `ds4-server.posttrain-r1`, sha256 `31762b2e5128a5f2d0bdb28644d3caee59df1f884b94db69b84a69b1397e56fc` |
| pre-overlay server kept as | `ds4-server.pre-posttrain`, sha256 `63ec8567b46217a009f795ae65e311536d874120d83857940f4bbbeb13b4ab00` |

The launcher started the rebuilt binary on port 8018 with `--posttrain
<dir>`; the model loaded in about 213 s (launcher still reported loading at
180 s) with 9,966 MB of memory left.
`/v1/models` answered and the launcher smoke request passed:

```
timings: "ttft_ms":524.2,"prefill_tokens":24,"prefill_cached_tokens":0,"prefill_tok_s":45.8,"decode_tok_s":27.9,"tok_per_step":1.82
```

Server log for that request: `[v41] DSpark: 17 rounds (scheduler skipped 3),
average accept 0.88/5; ... one round 62.9 ms = draft 7.8 + snapshot/rollback
0.1 + verify 55.0 + argmax 0.0; yield 1.88 token => 33.4 ms/token`. These
are smoke/acceptance figures on a fresh KV cache, not a steady benchmark.

## Limits and unverified items

- Quality uplift is not independently measured on this Spark build. The
  author-published numbers for the ③ pack (Code Top-1 81.52% -> 84.84%,
  KLD 0.29228 -> 0.20510; WT2 PPL 2.8065 -> 2.4296, Top-1 80.66% -> 82.23%,
  KLD 0.62294 -> 0.43405; head_fp4 restores 98.83% of head residual
  variance) and ④ (`docs/OVER_REFUSAL_CAL.md`) are context only; no paired
  quality gate was run here.
- The post-train trainer/studio remains outside this serving path.

## Follow-up: native FP32 PDL amp kernel and ④ `--posttrain-cal` overlay (2026-12-17)

### Native FP32 PDL small-batch amp (`cuda/ds41_posttrain.cuh`, `cuda/ds41_graph.cuh`)

- Added two native FP32 PDL-ready kernels for `n <= 8` (`d % 4 == 0`; kill
  switch `DS4_DS41_AMP_GEMV=0`): `v41_amp_xb_kernel<NT>` (split-D `ksplit=4`
  `float4` `__ldg`) and `v41_amp_ta_kernel<NT, ROUND_OUT>` (8-warp × 32-lane
  128 B/warp coalesced `A` stream with fused `ksplit` reduction and fused
  `v41_bf16r` epilogue).
- Added a per-capture `MemAlloc`/`MemFree` observability diagnostic in
  `cuda/ds41_graph.cuh` (`ds41_graph_pdl_edges`) when `skipped > 0`.
- `make test-ds41-posttrain`: passed across all 4 modes (`AMP_GEMV=1`,
  `AMP_GEMV=1 DS4_CUDA_WS_MB=0`, `AMP_GEMV=0`, `AMP_GEMV=0 DS4_CUDA_WS_MB=0`);
  40-layer `n=6` graph dropped from `160 nodes (40 programmatic)` to
  `80 nodes (79 programmatic, 0 unsupported)` even with `DS4_CUDA_WS_MB=0`,
  and 40-layer max abs error vs `f64` dropped from `1.526e-05` to `0.000e+00`.
- Paired 3-run fresh-process GB10 A/B over 40 distinct layers (`K=64, D=5120`,
  105 MB cold DRAM, boot `1503ccc7-e877-4f8a-9a3c-a70bc471261b`,
  `nvidia-clocks.service` enabled/active, SM `2171–2177 MHz`, `38–41 °C`,
  `taskset -c 5-9,15-19`): `n=1` `0.601–0.611 -> 0.526–0.527 ms` (`-12.6%`),
  `n=2` `0.702–0.707 -> 0.554–0.562 ms` (`-21.0%`), `n=3` `0.693–0.698 ->
  0.565–0.570 ms` (`-18.8%`), `n=4` `0.702–0.703 -> 0.595–0.601 ms`
  (`-14.7%`), `n=5` `0.705–0.706 -> 0.621–0.634 ms` (`-10.2%`), `n=6`
  `0.709–0.719 -> 0.636–0.651 ms` (`-10.9%`), `n=8` `0.715–0.722 ->
  0.685–0.705 ms` (`-2.8%`).

### ④ `--posttrain-cal` overlay port (`ec2a371` delta)

- `crates/ds4-core/src/sidecar.rs`, `crates/ds4-core/src/zchain.rs`,
  `crates/ds4-core/src/lib.rs`: added `normalize_posttrain_cal` (`off`/`none`
  → `None`), `GrMerge.from4`, `AmpMerge.{k4,typ4}`, `V41Zchain.base_cal`,
  3-dir `base.fnv` gate (`③` and `④` vs `②`), 3-dir `gr` multiply, 3-dir
  `amp` rank concatenation (β on ② `A` only, cap 8192, `RankOver { layer, k2,
  k3, k4 }`), and once-per-process ③/④-alone warning.
- `crates/ds4-core/src/v41_run.rs`, `crates/ds4-core/src/serving_check.rs`,
  `crates/ds4-core/examples/ds41_inspect.rs`: wired `posttrain_cal` through
  `V41RunOptions`, `MountKey`, `v41_mount_zchain`, `zchain_load_for_run`,
  `v41_prewarm`, and `serving_check_v41`; `head_fp4.bin` remains exclusive to ③.
- `crates/ds4-cli/src/lib.rs`, `crates/ds4-server/src/generate.rs`,
  `crates/ds4-server/src/bin/ds4-server-rs.rs`: added `--posttrain-cal DIR|off|none`
  to CLI, server flags, `V41ServeRoute`, `usage()` help, and startup prewarm.
- Spark launcher (`start-ds41-1214-1bit-unc.sh`): added
  `posttrain-cal-20261215` download/verify/pass (`--posttrain-cal-dir`,
  `--no-posttrain-cal`, `plan`, `status`, `selftest`). `selftest` passed.
- Checks: `cargo fmt --all --check` clean; `cargo test -p ds4-core --test
  zchain` 12 passed; `cargo test -p ds4-core --lib v41_run` 16 passed;
  `cargo test -p ds4-cli --lib v41` 4 passed; `cargo check -p ds4-core
  --example ds41_inspect` clean.
- Rebuilt `ds4-server` (`make ds4-server`, live PID `354898` left running):
  `57,670,200` B, sha256
  `2f193ccd8785cfc437d3019212e5d08debbf6e997244b8155bc3ee499cca2265`;
  `./ds4-server --help` advertises `--posttrain-cal DIR|off`.
