# Gemma-4 26B A4B hVQ: a captured decode step, 2026-12-03

Gemma-4 issued no CUDA graph launches before this chain. Every other family
that measured well does: DeepSeek V4.1 captures a whole decode step with host
orchestration in `ds4_ds41_graph.inc`. This campaign gives Gemma-4 the same
capability in its own files (`ds4_gemma4_capture.inc`,
`cuda/gemma4_graph.cuh`), and `ds4_cuda.cu` is untouched by it. Family guide:
[Gemma-4 26B A4B hVQ](../../../models/gemma4-vq.md).

## What was built, in the order it was measured

Six commits on `52f56298`, each a layer of its own:

| Commit | Change |
|---|---|
| `950ee7b9` | capture primitives in `cuda/gemma4_graph.cuh`: a dedicated blocking stream, begin/end/instantiate/launch/sync, and a node dump |
| `176a3269` | the two split-K decode kernels read `positions[row]` on the device, so a replay can carry a new position without a re-capture |
| `52f56298` | split-K scratch sized to the position bucket's ceiling and pinned for the duration of a capture, with a generation counter |
| `fa65941f` | the one-row decode step: `gemma4_forward` split into a blocking-upload wrapper plus `gemma4_forward_body`, and the capture entering the body after its own zero-copy upload |
| `f48740a3` | the drafter's verify round: body + fused tied head + per-row argmax recorded as one graph over the drafter's device token tensor |
| `23673240` | the sizing fix below |

The shape mirrors ds41 and stops where Gemma-4 differs: ds41 pre-knows its
acceptance and records a fixed width; Gemma-4's verifier forms 2 or 3 rows
depending on how many candidates say no, so the width is the graph's key, one
instance per width, up to `G4_HEAD_ROWS` (8).

## Why a capture was refused at first, and what each refusal cost

Eligibility is `gemma4_capture_ready`. Each condition was added because a
measurement failed without it:

- **The blocking upload in `gemma4_forward`.** Its `ds4_gpu_tensor_write` is a
  synchronous copy, which voids a capture. That is why the body is a separate
  function.
- **The routed MoE lane.** The persistent kernel must run for all 30 layers.
  A layer whose table is not bound uploads it with a blocking H2D copy, and
  both fallbacks (grouped, SSD staging) read the routes on the host. Hence
  `ds4_gpu_g4_moe_persist_bound(g->moe) == G4_LAYERS`, and hence the eager
  admission in `ds4.c:75497`: a pool that covers all 3,840 records fills once
  at open (`gemma4_stream_admit_all`).
- **The warm-step counter.** The capture records only what a direct step has
  already built. An MTP request never calls the one-row path, so a direct
  verify round counts as the warm step too (`gemma4_capture_note_direct`).

The pool is the decisive one. Measured on this card:

| `DS4_GEMMA4_MOE_CACHE_MIB` | slots | admission | capture | 2K prefill / decode tok/s |
|---|---|---|---|---|
| unset (no pool at all) | none | none | engaged | 130.34 / 8.95 |
| 4,096 (the release script's default) | 3,529/3,840 | none | none | 2,452.57 / 100.84 |
| 4,456 | 3,839/3,840 | none | none | not measured |
| 4,457 | 3,840/3,840 | 3,840 records | replays | not measured |
| 4,700 | 3,840/3,840 | 3,840 records | 31 verify replays | 2,492.23 / 102.64 |

With capture off at both large placements: 4,096 reads 78.73, 4,700 reads
84.60. So the pool change alone is +7.5 percent and the capture adds +1.3
percent on top of it at 2K. The set is 4.35 GiB of slots, so the threshold is
a fraction, not a range: the allocator floors bytes per record, and 4,456 MiB
admits 3,839. The unset default is not a pool size but another lane: it reads
the base map host-pinned, 130.34 prefill against 2,452.57 at 4,096 MiB, and it
does capture (1 decode capture, 19 verify replays), so on this card the pool
is what makes the family fast and the capture is independent of it. The open
now prints the held count, that steps walk direct, and the MiB that admits the
whole set (`ds4.c`, commit `9575ebb4`).

Affordability at long context was measured after this record: 4,457 MiB with
FP8 full-layer rows at 128K peaks at 10,973 of 12,282 MiB, and 4,096 MiB at the
same frontier peaks at 10,611. The pool the capture needs therefore fits the
longest frontier measured on this card, and the 4,096 default is conservative
rather than forced.

## The serving-check failure was a sizing bug, not a stale pointer

`ds4 --serving-check --mtp-draft 1` died with "CUDA gemma4 graph sync failed:
an illegal memory access". compute-sanitizer first named
`quantize_q8_0_f32_kernel` writing 2,113 bytes past a 1 MiB allocation, which
looked like the shared sticky scratch being freed under a recorded graph. A
ds41-style private capture slot with a generation stamp was implemented and
measured; it changed nothing, so it was dropped.

A later sanitizer run named the real fault: `g4_attn_split_mma_kernel` writing
63,233 bytes past a 1,052,672-byte allocation. `g4_split_bucket_splits`
reserved `(bucket_hi + rows) / span` splits while the captured launch asks for
the last row, `(bucket_hi + rows - 1)`. At span 32 that reserves 32 splits
where 33 launch, for every width above one. The 2-row verify width is the one
`--serving-check` reaches, and the 3-row width's overrun landed inside the next
allocation, which is why an earlier width-3 parity run was correct in output but
not memory-clean. The fix is the last-row formula in `23673240`; the gate now
covers rows 1, 2 and 8 on the scalar split kernel and rows 2 and 8 on the
tensor-core one at the bucket ceiling.

## Result

2K-128K, three passes per arm, alternating, fresh processes, one prompt, MTP
draft 2, at 4,700 MiB. Full record:
[benchmark report](../../../benchmarks/gemma4-hvq-4070-graph-2026-12-03/README.md).

| Frontier | Prefill capture/direct | Decode capture/direct |
|---|---|---|
| 2K | 2,492.2 / 2,475.7 (+0.7%) | 102.6 / 101.2 (+1.4%) |
| 4K | 2,731.2 / 2,739.8 (−0.3%) | 84.1 / 82.4 (+2.1%) |
| 8K | 2,839.2 / 2,837.2 (+0.1%) | 111.1 / 109.2 (+1.8%) |
| 16K | 2,818.5 / 2,817.1 (+0.1%) | 93.6 / 92.0 (+1.7%) |
| 32K | 2,593.3 / 2,592.6 (+0.0%) | 71.6 / 70.5 (+1.6%) |
| 64K | 2,219.5 / 2,218.1 (+0.1%) | 75.2 / 74.3 (+1.1%) |
| 128K | 1,715.5 / 1,715.2 (+0.0%) | 62.9 / 62.3 (+1.0%) |

Median change: prefill +0.1 percent, decode +1.6 percent. Decode improves at
every frontier; prefill is unchanged, which is the right shape because the
capture covers decode only. One-row decode without MTP, 2K, 64 tokens, read
65.90 against 63.85 tok/s (+3.2 percent) in an earlier pairing.

Timing: 1,023 recorded nodes for the one-row step, 5.8 ms of host capture time
per bucket at 8K. The captured gain is therefore the launch cost of those nodes
minus one graph launch, which is what a capacity-style bottleneck looks like on
this card: the GPU is already busy, so only exposed dispatch time is
recoverable.

## Correctness

- Greedy token streams and frontier logits byte-identical to
  `DS4_GEMMA4_NO_GRAPH=1`: one-row decode, 64 tokens (63 replays, one capture);
  1,100 tokens across a bucket boundary (two captures, 1,099 replays); MTP
  draft 2, 128 tokens (53 verify replays, two captures); MTP draft 1, 64
  tokens.
- compute-sanitizer memcheck on `ds4 --serving-check`: 0 errors at both verify
  widths.
- `ds4 --serving-check`: `mtp lossless` matches at draft 1 and draft 2, WRONG 0,
  identical to the capture-disabled arm. The 5 remaining FAILs are the `banks`
  cases, which exceed 12 GiB with or without capture.
- `make gate-gemma4` exit 0, failures 0.

## Decision, risks and rollback

Decision: keep the capture as the default decode path with
`DS4_GEMMA4_NO_GRAPH=1` as the kill switch, and state the pool beside every
number. It touches three family files, the Makefile's include list, and the
family page; no shared file changes.

Risks, each with its evidence:

- External: the artifact's own placement (4,096 MiB) does not reach capture.
  Measured, table above. Not a capture defect, but it bounds where the gain
  exists until the next change.
- Decision: the gain is 1.0-2.1 percent on a 12 GiB consumer card, so it is
  small in absolute terms and could be lost under a different thermal or clock
  regime. Measured twice at 2K and 8K as pairs and now across seven frontiers
  with three passes per arm; the per-frontier change never changes sign, while
  passes within an arm differ by at most 0.5 percent at a frontier.
- Decision: a wider verification width was not memory-clean before `23673240`.
  Measured: sanitizer clean after, both widths. A regression would show as a
  serving-check sync failure, which is now the gate.
- Unverified: no GB10 number. The ARM reference host is unreachable, and its
  larger launch cost should raise the captured share, which must be measured,
  not extrapolated.

Prevention: the kill switch ships with the measured default; a failed capture
latches the request to direct and never runs a partial graph; the split scratch
refuses to grow inside a capture rather than moving a baked pointer.

Rollback: `DS4_GEMMA4_NO_GRAPH=1` at run time, or revert `f48740a3` and
`fa65941f` (the capture is additive; `23673240` stays, since it fixes the
eager split-K sizing too). Trigger: any serving-check sync failure, any token
stream that differs from the direct arm, or a decode regression beyond the
arm-to-arm spread. Recovery: revert whichever commit introduced it; the direct
path needs no other change.

Residual risk: the capture's benefit on GB10 is unknown, and the release's
default pool does not reach it. The signal that reverses this decision is a
GB10 A/B where capture fails to beat direct, or a direct-arm regression at
4,700 MiB that the eager path did not have at 4,096.

## Not adopted

- A private capture scratch slot with a generation stamp (ds41's
  `cuda/ds41_primitives.cuh:25-51`): implemented, measured against the shared
  scratch, no effect; removed. The sizing fix alone resolved the fault.
- Capturing the drafter's own 4-layer loop: not attempted. It would remove
  about 140 launches per draft-2 round, but it shares no state with the trunk
  graph and needs its own instances and keys. Evidence first.
- `DS4_GEMMA4_EXACT_PREFILL=1` as a true cross-width mode: the four dispatch
  sites would gate `rows == 1u`; that is what makes `tests/gemma4_mtp_gate`
  pass. It fails at `ca18420d` unpatched with and without the exact switch, so
  it is a separate defect, not a capture regression.
