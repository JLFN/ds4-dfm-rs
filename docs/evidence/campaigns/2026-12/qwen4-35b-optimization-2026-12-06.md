# Qwen4-35B-A3B serving on 12 GiB and GB10, 2026-12-06

Artifact `Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf`, 22,041,303,840 bytes, 911
tensors, 40 trunk blocks plus the nextn block, 256 experts top-8 at width 512,
16 query heads over 2 KV heads at head dim 256, 30 GDN and 10 QSA blocks,
native context 1,048,576. The routed experts stream from a bounded device
pool; the predictive-latent layer reads a split sidecar.

Hosts: RTX 4070 SUPER (12,282 MiB, sm_89, one card) and DGX Spark (GB10,
121 GiB unified, sm_121a, 300-2,200 MHz clock policy). Both run the same
binary source; the Spark record reads chunk 2,048 and the 4070 chunk 1,024 at
128K, which is what the automatic chunk rule selects on each.

## Predictive-latent sidecar

Two forms of the same rows. BF16 is 40,960,917,504 payload bytes in
40,961,048,576 file bytes; the E4M3FN twin is 20,480,458,752 payload bytes in
20,480,786,432 file bytes. Both carry 160,003,086 usable rows at 128 values,
128 logical parts, and the checkpoint's I64 tensor controls as the hash
reference. The store reads the format version and the scale sidecar, so the
two forms differ only in the gathered bytes per row.

Page cache, one cold 8,013-token request per fresh lane on the 4070 with the
expert pool pinned at 4,608 MiB:

| Cache | TTFT ms | Prefill tok/s | Decode tok/s | Reads | Physical bytes |
|---|---:|---:|---:|---:|---:|
| 512 MiB | 4,845 | 1,658.9 | 50.00 | 9,630 | 39,444,480 |
| 2,048 MiB | 4,709 | 1,705.0 | 50.60 | 9,630 | 39,444,480 |

Same reads, same answer text. The 2.8 percent is lookahead, not residency: one
cold pass touches each page once.

Full residency on the Spark, 8,013 tokens, FP8 sidecar, the whole table held
in host memory (capped to its own 19,532 MiB):

| Arm | Cache | TTFT ms | Prefill tok/s | Decode tok/s | Reads |
|---|---|---:|---:|---:|---:|
| Page cache | 512 MiB | 13,435 | 596.8 | 17.90 | 9,623 |
| Full table | 19,532 MiB | 13,113 | 611.7 | 17.40 | 9,623 |

Byte-identical answers. The table costs about 19 GiB of the unified pool for
2.5 percent on a one-shot prefill; it pays only for a workload that revisits
pages across requests. The default stays 512 MiB.

## Expert pool and chunk

The pool is a global LRU of (layer, expert) slots at 576 KiB per slice. On the
4070 at 128K, q8_0 K/V and the serial MTP lane, the quote admits 3,072 MiB
(1,820 slots); 4,096 and 4,608 overflow it. At 8K the same card admits 6,144.

Decode at 2,133 prompt tokens, 100 generated, three arms: 4,096 MiB with
prefix reuse off 51.5 tok/s, 4,608 with reuse off 53.6, 3,072 with partial
reuse 51.7. The spread is under the run noise, so pool size above one chunk's
working set is not the decode lever.

Chunk: at 8K context the 2,048-row chunk is 1,409-1,435 tok/s against
1,139-1,198 at 1,024; at 128K the 2,048-row graph does not fit beside the pool
and 1,024 keeps 1,151-1,166. The automatic rule therefore selects 2,048 below
32K and 1,024 above, and halves once if the allocation still fails.

## QSA value reduction on tensor cores

A 16-query/2-KV P times V tile replaces the scalar value reduce. The score
tile is already on in both arms, so the pair isolates the value loop. One
fresh process per arm:

| Host | Frontier | Scalar tok/s | Tile tok/s | Gain |
|---|---|---:|---:|---:|
| 4070 | 8,192 | 1,620.0 | 2,055.1 | +26.8% |
| 4070 | 65,536 | 569.5 | 613.0 | +7.6% |
| GB10 | 8,192 | 583.98 | 805.18 | +37.9% |
| GB10 | 65,536 | 1,327.34 | 1,715.22 | +29.2% |

nsys `cuda_gpu_kern_sum` on a cold 8,013-token prefill put the scalar value
reduce at 19.7 percent of GPU kernel time and the score tile at 5.5, which is
why the value loop was the one worth moving.

The tile covers prefill widths only (rows >= 16). A decode step keeps the
scalar reduce: the tile spends a block on a single row, which decoded 48.5-49.3
tok/s against 50.8-54.9 on the scalar reduce at a 15,032-token context.
`DS4_QWEN4_QSA_PV=0` restores the scalar reduce everywhere.

The first two greedy tokens are identical on every frontier. The logits gate
for the score tile on the 4070 measured KL 9.0e-6 at 8K and 3.2e-6 at 65,536,
and on GB10 2.9e-6 and 9.6e-7, with the argmax unchanged in every case; all
four sit two orders below the 1.6e-4 already accepted for the q8 index cache.
The value tile's own parity check covers 16 rows from a full 2,051-slot
selection down to an empty one, F32 and q8_0 V caches, at absolute error
1e-6 to 9e-6.

## Prefix reuse

Partial reuse resumes an extending turn and an identical resend at the common
prefix. On the 4070 at 128K, 10,500-token prompt: a cold turn costs 7,317 ms
TTFT, an identical resend 2,137 ms with 8,192 tokens cached, and a
continuation 186 ms with 10,528 tokens cached and 15 written.

Those figures hid a floor. A cut stopped one token short of the prompt end
(`warm_partial_token_cut` capped at `prompt.len() - 1`), so the frontier the
bank had just recorded was never eligible, and a prompt shorter than one
checkpoint stride fell through to a cold prefill: at 128K the stride is
`ceil(131072/24)` aligned to 4096, i.e. 8,192 tokens, so every session turn
under that size re-prefilled whole. The Qwen4 native lane does not need the
reserve: it captures a checkpoint carrying logits at each request end
(ds4.c:68755), and its exact-frontier arm copies the bank and samples that row
with no suffix (ds4.c:68146, guard ds4.c:68568). The host now asks for the
whole cut for `Variant::Qwen4_35B` alone and keeps the one-token-back cut
every other family needs for a suffix row.

4070 SUPER, ctx 131072, the same 1,418-token prose prompt sent three times:

| Request | cached_tokens | wall |
|---|---:|---:|
| cold | 0 | 1.84 s |
| resend 1 | 1,418 | 0.28 s |
| resend 2 | 1,418 | 0.28 s |

Output is byte-identical across the three (same content hash). A six-turn
growing session is unchanged, 21 to 56 tokens prefilled per turn beyond the
first, so the change adds the identical-resend case and nothing else. Diverging
below the first stride still prefills cold, which is the checkpoint stride
rather than this cut.

## Served speed, draft 2

8,192 prompt tokens, chunk 2,048, pool 3,072 MiB, q8_0 K/V, 128 greedy tokens.

| Path | Prefill tok/s | Decode tok/s | Pool hit |
|---|---:|---:|---:|
| ds4-bench, value tile on | 2,008.8 | 83.3 (85.2 steady) | 96.4% |
| ds4-server over HTTP, value tile on | 1,411.4 | 51.1 | same pool |

Both rows draft from the artifact's own nextn head at `--mtp-draft 2`. Before
the family was named in the two gates that enable an embedded drafter, the
same bench measured 25.4 tok/s: it was plain decode, not the served path.
Those gates are `use_mtp_spec` in crates/ds4-cli/src/bench.rs and
`serial_mtp_ready` in crates/ds4-server/src/generate.rs, and both now take
`ModelFamily::Qwen4` beside `Qwen4Exp`.

The HTTP row is the coarse request shape; the bench row is one uninterrupted
decode, which is why steady-state is higher. Neither is a throughput ceiling:
the expert pool still misses 3.6 percent of the time at 3,072 MiB.

## Expert GEMM operand ceiling

The expert projections are the largest kernel family in a prefilled prompt
(54.7 percent of GPU kernel time in the nsys summary above), so the operand
type's ceiling decides whether an FP8 expert path is worth building.
`tools/qwen4_35b/gemm_ceiling` measures cuBLASLt E4M3 and BF16 at the family's
shapes with F32 accumulate; RTX 4070 SUPER, 100 iterations:

| M | N | K | FP8 | BF16 | FP8 advantage |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 2,048 | 162.7 TF/s | 82.3 TF/s | 1.98x |
| 4,096 | 2,048 | 512 | 152.2 | 97.9 | 1.55x |
| 16,384 | 512 | 2,048 | 187.2 | 107.8 | 1.74x |

Both reach 53-75 percent of their own roofline on the 287.3 FP8 / 143.6 BF16
TFLOP/s figures, so the kernels are healthy and FP8 is the faster operand
type by 1.5-2x. It is not yet the lever here: the pool hits 17.3 percent at
3,072 MiB and one 8K request uploads 893 MiB, so the GEMM is not the bound.
An E4M3 GEMM also needs E4M3 operands, and this artifact stores Q4_K; a
fill-time expansion costs more than the GEMM saves.

## Rejected

- A 64-row tensor-core expert down tile: 30.0-42.7 TFLOP/s model-free at
  relative RMS 4.3e-4, but it never runs while the fused SwiGLU-into-MMQ down
  is enabled, and with that disabled it is 6.7 percent slower (628.2 against
  671.0 tok/s). Rejected.
- Pinned host staging with a copy stream: 32.0-36.6 tok/s against 48.3-55.0
  with the same pool hit rate. The events and the second stream cost more than
  the pinned source saves. Rejected.
- Prefill rows through the expert slot pool on the 4070: 818 tok/s against
  1,441, with 85,907 MiB uploaded. A pool below one chunk's working set cannot
  serve a chunk. Rejected on that host; the Spark's pool is large enough to
  revisit.
- A wider MTP verify (draft 4): 21.2-22.5 tok/s against 50.7-51.3 at draft 2,
  identical answers. The extra verify rows cost more than the drafts return.
  Draft 2 stays the default.
- The 3.8 sidecar's scale contract must keep its reference bits; the 35B row
  width is the only exception. Widening it for all artifacts failed the format
  gate and was corrected.
- Pinned route readback through `ds4_gpu_tensor_read_zerocopy` plus one
  `ds4_gpu_stream_synchronize` per layer, replacing the pageable
  `ds4_gpu_tensor_read` in `qwen4_cache_route` (`ds4_qwen4_cache.inc`): 36.9 to
  37.3 tok/s against 66.4 on the same binary with `DS4_QWEN4_ROUTE_PINNED=0`
  (RTX 4070 SUPER, 128K, q8_0, pool 3072 MiB, draft 2). Rejected and reverted.
  The cache probe's 16-25 ms per token labelled "read" is queue time for work
  already in flight, not host overhead; the pageable copy returns that time to
  the pipeline while a stream wait spends it twice.

  The same n=1 run explains why the copies are not the lever either:
  `DS4_QWEN4_CACHE_PROBE=1` reports fill 0.13-0.56 ms/token against a 15.0 ms
  step. The 265 host-to-device copies of one 576 KiB expert slice per step (88
  fills at a 13.8 percent miss rate) move 156 MB in 6.86 ms, which is 22.8 GB/s
  of a roughly 25 GB/s PCIe lane: the transfer is already at line rate, so
  changing how it is issued cannot pay. `MTP=off` on the same lane drops decode
  to 46.4 from 66.4 tok/s, so the drafter is worth 1.43x and stays on.

## Commands

    ds4-bench -m <artifact>/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf --cuda \
      -t 10 --prompt-file <prompt> --ctx-start <n> --ctx-max <n> \
      --gen-tokens 2 --dump-frontier-logits-dir <dir>

    DS4_QWEN4_MOE_CACHE_MIB=<mib> DS4_QWEN4_KV=q8_0 DS4_QWEN4_INDEX_KV=q8_0 \
      ds4-server -m <artifact>/...gguf --cuda -c 131072 --max-seqs 1 \
      --mtp-mode on --mtp-draft 2 --prefix-reuse partial --check-config
