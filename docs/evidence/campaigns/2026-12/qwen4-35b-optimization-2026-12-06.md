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

A 16-query/2-KV P times V tile replaces the scalar value reduce. Both hosts,
one fresh process per arm, full-vocabulary KL and greedy tokens:

| Host | Frontier | Scalar tok/s | Tile tok/s | KL | Argmax |
|---|---|---:|---:|---:|---:|
| 4070 | 8,192 | 1,209 | 1,418 | 9.0e-6 | same |
| 4070 | 65,536 | 569.5 | 613.0 | 3.2e-6 | same |
| GB10 | 8,192 | 583.98 | 805.18 | 2.9e-6 | same |
| GB10 | 65,536 | 1,327.34 | 1,715.22 | 9.6e-7 | same |

The first two greedy tokens are identical on every frontier, and both KL
values sit two orders below the 1.6e-4 already accepted for the q8 index
cache. Decode is unaffected at prefill widths, and the tile is not used for
decode steps: at a 15,032-token context it decoded 48.5-49.3 tok/s against
50.8-54.9 on the scalar reduce, because it spends a block on a single row.

## Prefix reuse

Partial reuse resumes an extending turn and an identical resend at the common
prefix. On the 4070 at 128K, 10,500-token prompt: a cold turn costs 7,317 ms
TTFT, an identical resend 2,137 ms with 8,192 tokens cached, and a
continuation 186 ms with 10,528 tokens cached and 15 written.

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

## Commands

    ds4-bench -m <artifact>/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf --cuda \
      -t 10 --prompt-file <prompt> --ctx-start <n> --ctx-max <n> \
      --gen-tokens 2 --dump-frontier-logits-dir <dir>

    DS4_QWEN4_MOE_CACHE_MIB=<mib> DS4_QWEN4_KV=q8_0 DS4_QWEN4_INDEX_KV=q8_0 \
      ds4-server -m <artifact>/...gguf --cuda -c 131072 --max-seqs 1 \
      --mtp-mode on --mtp-draft 2 --prefix-reuse partial --check-config
