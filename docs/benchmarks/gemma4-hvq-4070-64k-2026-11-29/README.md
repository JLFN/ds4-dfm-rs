# Gemma-4 26B A4B hVQ on one RTX 4070 SUPER: 2K–64K

Two fresh full-prompt passes of the hVQ release with the dense-down Q8_0 token
tile at 32, the opt-in fast setting. All 64 requests completed 128 generated
tokens with zero reused prompt tokens. These are full-prompt prefill rates:
one fresh `ds4-bench` process per request, so every request prefills its whole
prompt.

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](throughput.png)

| Metric | Median of two run means |
|---|---:|
| Full prompt prefill | 2,635.61 tok/s |
| Decode, greedy without the drafter | 42.61 tok/s |

The [Prefill and Decode tables](tables.md) retain every sample and the actual
input token counts. Curves show the median at each frontier; shading is the
observed minimum–maximum of the two passes, not a confidence interval.

| Frontier | Actual input | Prefill median | Decode median |
|---:|---:|---:|---:|
| 2K | 2,048 | 1,799.8 | 44.3 |
| 8K | 8,192 | 2,676.7 | 45.9 |
| 16K | 16,384 | 2,815.2 | 44.4 |
| 32K | 32,768 | 2,746.5 | 43.0 |
| 48K | 49,152 | 2,621.2 | 41.1 |
| 64K | 65,536 | 2,480.2 | 39.6 |

The 2K point is the first prefill after each process load and is the slowest
point in both passes (1,793.9 and 1,805.6 tok/s), consistent with the family's
documented first-chunk stall; it is not a steady-state rate.

## Conditions

- One NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB, driver 610.43.03, CUDA
  13.3.73, `sm_89`. `gpu_unlock` 2.0.0 is loaded for `0000:01:00.0`, so
  BF16/FP16 tensor cores run at the full rate.
- Clocks are not pinned. A 13-sample 8K run observed SM 2,505–2,790 MHz,
  54 C peak and 211 W peak; the two passes ran back to back.
- Source branch `gemma4-hvq` at `299e53ac`, built in a local worktree with an
  uncommitted `sm_89` HY4 guard that is not part of the branch. Binary
  `/data/ds4-mma-4070/ds4-bench` SHA256
  `72e0a0fcd54baba28196450eabe0b9e9283018f9a1bc922c99ca8efea93c969a`.
- Artifact directory `/app/hvq/work/release-hvq`, recipe
  `gemma-4-26b-a4b-hvq`, format 1: trunk 5,730,270,592 bytes SHA256
  `5249442a70491fab66ae8d092777ccb40916a612c5d99858f44766fc4c2d77ee`,
  embedding 1,476,395,648 bytes SHA256
  `57154d1991fca3d97a04a05bd169bade340387f10d98e6410e87d9e44ef7ada0`,
  drafter 621,995,136 bytes SHA256
  `2a06ea6d9324a0744953f10691c5cfb552a0b7f92890ca436a085b2c8ddd42a6`
  (not loaded).
- Corpus `speed-bench/promessi_sposi.txt` SHA256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- Workload: 2K–64K step 2K, exact prompt lengths (`prefill_tokens` equals
  `ctx_tokens`), 128 greedy tokens, prefill chunk 2,048, 4.3 GB expert pool,
  plain decode without the drafter. Prefix reuse stays enabled; every
  measured cached-token count is zero.
- `collect.py` runs a three-pass, 96-request matrix; this record keeps the two
  passes that completed. The third pass was stopped at the operator's request
  after 27 minutes; the retained passes are complete and the min–max band
  covers them.

## Why tile 32, and what it costs

The branch default is tile 4, which is bit-identical to the shared dense-down
kernel and measured 2,515.6 tok/s at 8K in the same session. Tile 32 measured
2,676.6 tok/s at 8K and 2,480.2 at 64K. It reassociates the fp32 sum: at the
8K frontier it moves the logits by rel-RMS 0.10 and flips that frontier's
argmax, against a 0.044 floor for the family's chunk-size switch. The family's
paired NLL and top-1 gate has not run on tile 32, so it is not a default and
this card is not adoption evidence; it is the fast setting the operator asked
to measure.

Decode is greedy without the drafter. With the promoted drafter at 8K, draft 1
measured 44.94 tok/s and draft 2 measured 30.65 against 45.0 plain, so the card
reports the plain policy.

## Validation and limits

All 64 requests generated 128 tokens with zero cached prompt tokens and finite
positive rates. KV allocation is 798,183,476 bytes at 8K and 1,972,817,972 at
64K. The record is one 12 GiB card with unpinned clocks: no concurrent banks,
partial prefix reuse with the drafter, disk KV, snapshots, vision or
long-context answer-quality assessment; the 64K point is exactly 65,536
tokens. It is not GB10 adoption evidence and does not qualify tile 32.
