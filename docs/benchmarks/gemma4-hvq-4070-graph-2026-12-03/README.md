# Gemma-4 26B A4B hVQ on one RTX 4070 SUPER: captured decode step against direct dispatch

Three fresh `ds4-bench` processes per frontier per arm, one process per
frontier, so every request prefills its whole prompt with zero reused tokens
and generates 128 greedy tokens. Capture is the default decode path since
`23673240`; the control arm sets `DS4_GEMMA4_NO_GRAPH=1` and walks the same
steps by direct dispatch. Both arms ran the same protocol on the same day in
alternating order.

![Gemma-4 26B A4B hVQ captured decode step vs direct dispatch](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_ts.svg)

| Metric | Capture | Direct |
|---|---:|---:|
| Median of three run means, prefill | 2,593.58 tok/s | 2,592.98 tok/s |
| Median of three run means, decode | 84.08 tok/s | 82.45 tok/s |

Decode improves at every frontier, by 1.0 percent at 128K and 2.1 percent at
4K, median **+1.6 percent**. Prefill is flat (median +0.1 percent), as it must
be: the capture covers the one-row decode step and the drafter's verify
round, not the chunked prefill.

| Frontier | Prefill capture | Prefill direct | Change | Decode capture | Decode direct | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,492.23 | 2,475.66 | +0.7% | 102.64 | 101.18 | +1.4% |
| 4K | 2,731.25 | 2,739.79 | -0.3% | 84.10 | 82.40 | +2.1% |
| 8K | 2,839.19 | 2,837.24 | +0.1% | 111.10 | 109.17 | +1.8% |
| 16K | 2,818.54 | 2,817.11 | +0.1% | 93.63 | 92.04 | +1.7% |
| 32K | 2,593.31 | 2,592.62 | +0.0% | 71.62 | 70.47 | +1.6% |
| 64K | 2,219.54 | 2,218.08 | +0.1% | 75.16 | 74.31 | +1.1% |
| 128K | 1,715.51 | 1,715.19 | +0.0% | 62.89 | 62.26 | +1.0% |

The table carries per-frontier medians; the chart draws the same medians with
the observed minimum-maximum of each arm. The [tables](tables.md) retain every
sample.

## Conditions

- One NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB, driver 610.43.03, CUDA
  compiler 13.3.73, `sm_89`. SM clocks were not pinned; samples during the
  sweep read 2,750-2,790 MHz at 52-60 degrees C and 178-186 W.
- Source: `23673240` on `gemma4-hvq-rust`; `ds4-bench` SHA-256
  `e6e33c1d822b6feabfcca7e1f8ea4525c2adb4cd8f04cfd6686699c875a7deff`.
- Release `gemma-4-26b-a4b-hvq-gguf`, 7.29 GiB in three parts, with the
  assistant drafter; hashes are in its `release.json` and the receipt.
- Pinned `speed-bench/promessi_sposi.txt`, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `DS4_GEMMA4_FULL_KV=fp8`, `DS4_GEMMA4_MOE_CACHE_MIB=4700`,
  `DS4_GEMMA4_PREFILL_CHUNK=1024`, `DS4_GEMMA4_Q8_DOWN_TOK=32`,
  `DS4_GEMMA4_DRAFTER_DEVICE=1`. The direct arm adds
  `DS4_GEMMA4_NO_GRAPH=1`.
- MTP draft 2, `--gen-tokens 128`, `--ctx-start` equal to `--ctx-max` at each
  frontier.

## The pool is part of the result

The expert set is 4.35 GiB of slots, so the exact threshold is
`DS4_GEMMA4_MOE_CACHE_MIB=4457`; 4,456 MiB was measured holding 3,839 of
3,840 records and capturing nothing. Below that threshold one layer never
binds its persistent MoE table, the staging lane reads routes on the host,
and `gemma4_capture_ready` refuses every step: decode reads the direct
column. The release script ships 4,096 MiB, which holds 3,529 records and
captures nothing; the open now prints the held count and the MiB that would
admit the whole set. A 4,700 MiB pool admits all 3,840 records at open
("admitted 3840 records up front") and the capture engages. This record
therefore states the pool beside every number. With FP8 full-layer rows a
4,457 MiB pool peaks at 10,973 of 12,282 MiB at 128K, so the placement is
affordable at the longest frontier measured.

## Capture engagement

Each capture-arm log reports its replays at teardown. Per request across the
three passes: 1-2 one-row captures and 48-65 replayed verify steps, 5.8 ms of
host capture time at 8K, so one capture per position bucket at each width
used. Both verify widths (2 and 3 rows) were reached because a draft-2 round
offers 2 or 3 candidates depending on how many say no.

## Validation and limits

Every row reports `prefill_tokens == ctx_tokens`, so no frontier reused a
prefix, and all 42 requests generated 128 tokens. Correctness was established
separately from this sweep: greedy token streams and frontier logits are
byte-identical to `DS4_GEMMA4_NO_GRAPH=1`, compute-sanitizer memcheck of
`ds4 --serving-check` is clean at both verify widths, and the MTP lossless
gate passes identically in both arms. None of those receipts is a byte match on
this sweep's own continuations, which the bench reads only as rates.

This is one serial text workload on a 12 GiB consumer card, one prompt and one
day. It is not GB10 evidence: the reference ARM host has no run of this chain,
and its higher launch cost should make the captured gain larger, which must be
measured rather than extrapolated.

## Reproduce

One process per frontier per arm, three times each:

```sh
env DS4_GEMMA4_FULL_KV=fp8 DS4_GEMMA4_MOE_CACHE_MIB=4700 \
    DS4_GEMMA4_PREFILL_CHUNK=1024 DS4_GEMMA4_Q8_DOWN_TOK=32 \
    DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens 128 \
    --mtp "$MODEL/gemma4-hvq8-mtp.gguf" --mtp-draft 2 --csv "capture-$N.csv"
```

Run the same command with `DS4_GEMMA4_NO_GRAPH=1` for the direct arm.

Published data: capture [run 1](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_1.csv), [run 2](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_2.csv), [run 3](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_3.csv); direct [run 1](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_direct_1.csv), [run 2](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_direct_2.csv), [run 3](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_direct_3.csv), with the receipt in [rtx4070_super_gemma4_hvq_graph_e6e33c1d.meta.txt](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d.meta.txt). The chart is [rtx4070_super_gemma4_hvq_graph_e6e33c1d_ts.svg](../../../speed-bench/rtx4070_super_gemma4_hvq_graph_e6e33c1d_ts.svg). Per-frontier logs and raw clock samples stay outside the tree.
