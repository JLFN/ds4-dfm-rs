# Qwen4-35B-A3B: Phase 2 PLE row width 128

2026-12-04, branch `Qwen4` at `c507f15a`, worktree `/data/ds4-dfm-rs-qwen4`.
Host: RTX 4070 SUPER 12,282 MiB, CUDA 13.3.73.
Reference: llama.cpp `b12992` (`src/models/qwen4exp.cpp`,
`src/llama-hparams.*`).

The 35B PLE row is 128 BF16 values (256 B) or 128 FP8 codes (128 B). The
3.8 artifact stays at 160/320 and its files and checks are unchanged; the
row width becomes data taken from the manifest or host descriptor.

## Change

| File | Change |
| --- | --- |
| `ds4_qwen4_ple.h` (new) | 128/256/128 constants; `ds4_qwen4_ple_layout_row_dim` derives the width from the layout (BF16 stride/2, FP8 stride); `ds4_qwen4_ple_decode_row` decodes a one- or two-segment row |
| `cuda/qwen4_ple.h`, `cuda/qwen4_ple.cu` (new) | the 3.8 gather driver with the row width carried in the context and passed to both kernels; output stride, FP8 decode loop and `output_bytes` follow it |
| `ds4_ple.c` | the manifest and host store read `embedding_row_dimension` instead of requiring 160; the stride check is `dim` (FP8) or `2 * dim` (BF16); `ds4_ple_store_read_row` sizes its buffer from the layout and decodes `row_dim` codes |
| `ds4.c` | the PLE lookahead page estimate uses `layout->row_stride_bytes` (3.8: 320, unchanged) |
| `Makefile` | rules for the new CPU and CUDA tests |

The 3.8 storage reference is still exact: `manifest_validate_layout` keeps
the 320,001,446 usable rows, 320,001,536 padded rows and the published file
byte counts when the row width is 160. Wider or narrower artifacts get the
structural checks instead (usable nonzero, padded >= usable, padded * stride
= payload, file bytes nonzero); their exact totals belong to the Phase 3
converter. Each logical part must still carry the top-level width, so the
3.8 manifest rejects a part that disagrees, exactly as before.

## 3.8 regression evidence

Untouched: `ds4_ple.h` (160/320 defaults), `cuda/qwen38_ple.cu`,
`cuda/qwen38_ple.h`, `tests/test_qwen4exp_ple.c`,
`tests/test_qwen4exp_ple_cuda.cu`, `tests/test_qwen4exp_ple_forward.c`,
`crates/ds4-core/src/ple.rs` (`git diff --stat` empty).

- `make cuda CUDA_ARCH=sm_89`: exit 0.
- `make test-ple-formats` (synthetic 3.8 FP8 and BF16 manifests, both
  widths through the new parser): 4 tests, OK.
- `tests/test_qwen4exp_ple_compute`: every Qwen3.8 PLE compute check passes
  (BF16 gather promotion 4,097 exact values; signed-sqrt, sigmoid, dilated
  convolution, irregular/chunked/decode parity).
- `cargo test -p ds4-core --lib ple`: 21 pass, including the
  `ple::tests` manifest cases.

The 3.8 artifact tests that need `DS4_QWEN4EXP_ROOT` could not run: no 3.8
SSD-PLE artifact on this host.

## 128-row evidence

- `make test-qwen4-ple-row128`: BF16 contiguous decode, BF16 row split
  across a 4 KiB page boundary (192 B + 64 B), FP8 decode split at 77 codes,
  buffer-size rejection and layout-width derivation; all checks pass.
- `make test-qwen4-ple-cuda`: builds a synthetic 128-row BF16 sidecar (one
  row per logical part, four files), opens it through
  `ds4_ple_store_open_host`, gathers all 128 rows and compares every value
  with the store's CPU `read_row`: bit-identical. Stats: one gather call,
  128 rows, output bytes 128 * 128 * 2.
- The first CUDA attempt ran while another `llama-server` held 10,858 MiB
  of the 12,282 MiB card. `cudaMemGetInfo` and even `cudaFree(0)` returned
  out of memory, and a standalone 4 KiB `cudaHostRegister` probe failed the
  same way; this was device exhaustion, not the test. The server exited and
  both CUDA tests above then passed.

The 128-row widths divide 4 KiB (256 B and 128 B), so store rows do not
straddle pages in practice; the straddle case is exercised on the decode
helper with a synthetic two-segment view.

## Gaps

- `crates/ds4-core/src/ple.rs` still pins the 3.8 sidecar (160, usable and
  padded row counts, file bytes). The 35B manifest parser and its exact
  totals are Phase 3.
- `cuda/qwen4_ple.o` is built by its test target only; `ds4.c` still calls
  the 3.8 gather. Phase 4 adds the variant and the switch registration.
- The PLE native files are inert until Phase 4; no serving path changed.
