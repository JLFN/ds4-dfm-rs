# Qwen4-35B Phase 5e: GQA-8 QSA score kernel

Host: RTX 4070 SUPER 12 GiB (sm_89), artifact on /app, q8_0 QSA K/V,
PLE 512 MiB. Probe: one 2.8K-token prompt, greedy, nsys 2026.1.3.

## Profile of the 4096-row prefill (before)

| kernel | time | share |
|---|---:|---:|
| qwen4exp_qsa_attention_scores_kernel | 2.559 s | 40.3% |
| ds4_moe_worklist_mmq_kernel | 2.386 s | 37.6% |
| matmul_q8_0_pair_preq_batch_warp8 | 0.487 s | 7.7% |
| qwen4exp_qsa_attention_reduce_kernel | 0.337 s | 5.3% |

The score kernel launched `selected_cap x 16 x rows` blocks, each using
256 threads for one 256-wide dot product. At 2.8K rows that is about
97 million blocks. Qwen3.8 has a 24-head/two-KV variant (gqa12); Qwen4's
16-head/two-KV (group 8) fell into the generic path.

## Change

`qwen4exp_qsa_attention_scores_gqa8_kernel`: one warp per query head,
eight heads per block, grid `selected_cap x 2 x rows`. Handles both the
q8_0 block cache and F32 rows; scale stays 1/16 (rsqrt 256). Kill switch
`DS4_QWEN4_QSA_GQA8=0` restores the generic kernel. First build crashed
on a bad cache pointer (`k_cache` instead of `k_cache->ptr`), found with
compute-sanitizer and fixed before measuring.

## Measured (three runs per arm)

| arm | prefill tok/s | decode tok/s | TTFT |
|---|---:|---:|---:|
| off, 8K ctx, chunk 4096 | 695.0 / 697.1 / 697.3 | 38.0 / 38.8 / 39.9 | 4.36 / 4.30 / 4.30 s |
| on, same | 1188.0 / 1190.5 / 1189.6 | 40.9 / 39.9 / 40.6 | 2.58 / 2.53 / 2.54 s |

The 128K serving shape (chunk 256, 3584 MiB pool, 53 slots/layer) moved
from 416.5 to 555.6 tok/s cold (TTFT 7.19 -> 5.40 s) and warm decode
from 45.2 to 46.5 tok/s; hash fb8c on all three runs.

## Caveat

Answer hashes are not a stable gate on this 2.8K prompt: the off arm
itself produced fb8c, 11da and fb8c across three runs, and the on arm
fb8c on the settled runs. The text matched; the variance is the same
decode FP edge seen in the MTP A/B. A stable losslessness gate needs a
fixed-seed sampled stream and a longer completion, not a 64-token greedy
hash.

## Next

The MoE worklist is now the largest prefill block (2.39 s, 37.6%):
prefill still reads all 256 experts per pass over the mapped path. The
hybrid read-only slot hits from 5e.2 target it.
