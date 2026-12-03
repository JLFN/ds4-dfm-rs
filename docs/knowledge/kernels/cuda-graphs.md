# CUDA graph capture and replay

## Applicability and state

Capture repeated kernel sequences with stable storage and dependencies. By-value kernel arguments retain their capture-time values. Read changing positions, ring offsets, selected row counts and scratch pointers from live device state, or key the graph cache by every regime that changes them.

## Prefill and decode

Variable-width prefill and verify can have different workspaces and launch shapes. Check each supported width and fallback. Plain decode with many short launches is a candidate when the trace shows exposed dispatch gaps. MiMo's FP8 decode attention reads its live position on the device under replay to select key slices.

## Validated and rejected techniques

Step-3.7's captured projection/MoE paths and eager control produced identical frontier logits and 1,024 generated tokens after a 16,384-token prompt. Its attention stayed eager. Decode measured 13.73 vs 13.90 tok/s in one run each. That comparison supports replay correctness at the tested length. Baking a moving position into the graph caused the earlier stale-position regression.

Gemma-4 captures one-row decode and its drafter's 2–8-row verify round, one instance per row width and 1,024-position bucket (`ds4_gemma4_capture.inc`, `cuda/gemma4_graph.cuh`). It measured +1.0 to +2.1 percent decode across 2K–128K (median +1.6) on a 4070 SUPER at a 4,700 MiB expert pool, with prefill unchanged and byte-identical tokens and logits against `DS4_GEMMA4_NO_GRAPH=1`. Applicability predicate: every routed-MoE layer must have bound its persistent table, which for this family means the whole expert set resident (3,840 records; 4,096 MiB reaches 3,529 and captures nothing), and no in-forward readback probe may be active. A varying verify width is a key, not a refusal: the graph is captured per width. Rejected on the way: a private capture scratch slot with a generation stamp (ds41's shape) had no measurable effect here once the split-K reservation was fixed to the launch's last row, `bucket_hi + rows - 1`.

## Numerical constraints and performance bound

Compare captured and eager continuations into regimes where rings wrap or compressed rows appear. Include state used by subsequent tokens. Capture alone can recover only the exposed scheduling time. Measure it at matched widths, separately from kernel work and graph instantiation.

Gemma-4's 1,023-node one-row graph costs 5.8 ms to capture per bucket and step; the recovered time is the launch cost of those nodes minus one launch, which on the 4070 SUPER is 1–2 percent of decode because the GPU is already busy. A host whose launch cost is higher should show a larger share; that is measured on GB10, not extrapolated.

## Implementation and evidence

[Native backend](../../../ds4_cuda.cu) · [Graph parameter probe](../../../tests/cuda_graph_layer_array_probe.cu) · [Long parity harness](../../../tests/ds4_proof.py) · [Step eager/captured control](../../evidence/campaigns/2026-09/step37-optimization-2026-09-13.md) · [MiMo live slices](../../evidence/campaigns/2026-10/mimo2-vq-optimization-2026-10-30.md) · [Gemma-4 capture, measured](../../evidence/campaigns/2026-12/gemma4-capture-2026-12-03.md) · [Stale-position fix 8fb3c54](https://github.com/Baekpica/ds4-dfm-rs/commit/8fb3c54)
