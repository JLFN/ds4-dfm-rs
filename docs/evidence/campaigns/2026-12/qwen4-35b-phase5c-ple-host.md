# Qwen4-35B-A3B: PLE in the host path

Date: 2026-12-05. Branch `Qwen4`, worktree `/data/ds4-dfm-rs-qwen4`.
Artifact: `/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF/MQ-Q4K-SSD-PLE-BF16/`,
`Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf`, 22,041,303,840 bytes, sha256
`1de0ab3d51d3929794f39d677f1d5f68d95fb3f2c321beb7e1f0549bd42facc2`,
with the 4 x 10,240,262,144-byte BF16 sidecar beside it.

## Why

The PLE is part of the model, not an optional add-on: native applies it at
`blk.1` and refuses the forward without the sidecar. Three Rust host
places still treated the 35B as PLE-less because they named
`ModelFamily::Qwen4Exp` instead of reading the shape:

| Place | Effect before |
| --- | --- |
| `crates/ds4-core/src/lib.rs` | no host descriptor; only the C env fallback opened the sidecar |
| `crates/ds4-core/src/serving_host.rs` | `ple_bytes` was 0, so the quote hid the 2 GiB cache |
| `crates/ds4-server/src/cache_identity.rs` | the four sidecar files were absent from the cache identity |

The shape already carries `ple_row_dim` (160 for Qwen3.8, 128 for the
35B, 0 otherwise), so the fix is data-driven and adds no family list to
the serving code.

## Change

- All three sites now switch on `shape.ple_row_dim != 0`.
- The quote reads the existing `DS4_QWEN_PLE_CACHE_MB` knob; the default
  and the 512/1024/2048 choices stay where they were, mirroring
  `qwen4exp_ple_cache_mb_valid`.
- `tests::ple_row_width_is_shape_data` pins the three shape values;
  `qwen4_quote_prices_the_pool_and_only_the_dense_weights` asserts
  `ple_bytes` and `quote.ple` and uses a pool that fits with the cache
  charged.

## Runtime evidence

The forward path was already wired; these are the measurements that show
it runs through the host descriptor.

- Short CLI prompt with `DS4_PLE_LATENCY_STATS=1`: 24 gather calls,
  1,088 rows, 936 4 KiB reads, 3,833,856 physical bytes; the answer was
  correct ("The capital of France is Paris.").
- The same run from the /app package: 904 reads at 547 us mean, 1,049 us
  p95, 2,630 us max. From the /data copy the same shape measured 1,679 us
  mean, 8,389 us p95, so the sidecar lives on the fast disk with the GGUF.
- CLI at 128K, pool 4,608, default 2,048 MiB cache: the engine opened,
  gathered 784 rows in 12 calls, and allocated the 2.41 GiB q8 graph.
- `ds4-server` at 128K, `DS4_QWEN4_MOE_CACHE_MIB=3072`,
  `DS4_QWEN_PLE_CACHE_MB=512`: admitted (11.13 GB quote against
  11.56 GB), logged `Qwen SSD-PLE ready: cache=512 MiB`, and answered a
  chat completion with `content` "The capital of France is Paris.",
  `reasoning_content`, `finish_reason=stop`, 43.6 decode tok/s.

## Admission with the cache charged

`ds4-server --check-config`, clean GPU, available 11.56 GB, q8_0 KV.
Cache is `DS4_QWEN_PLE_CACHE_MB`; pool is `DS4_QWEN4_MOE_CACHE_MIB`.

| ctx | PLE 2,048 | PLE 512 |
| --- | --- | --- |
| 4K | 4,096 | 5,632 |
| 32K | 3,584 | 5,120 |
| 128K | 1,536 | 3,072 |

The cache is host-pinned, but the quote is the one device budget, the
same convention the 3.8 sidecar and the SSD staging buffers already use.
The CLI keeps its own allocation check and still loads 128K at a 4,608
pool with the default cache.

## Gaps

- No real-artifact forward test exercises the 35B PLE widths. The 3.8
  test covers the shared kernels and `test_qwen4_ple_cuda` covers the
  128-row gather; a 35B compute gate should be added.
- The converted GGUF omits `qwen4exp.ple.eos_token_id`. The checkpoint's
  text EOS is 248,044, which the host descriptor and the C parser use, so
  the value is right; the key is still required by the reference loader
  and should be written by the converter on the next artifact build.
