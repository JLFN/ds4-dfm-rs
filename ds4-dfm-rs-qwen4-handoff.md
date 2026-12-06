# Qwen4-35B handoff — compact

Branch Qwen4, origin/JLFN/ds4-dfm-rs. HEAD 7af6c324. All work below is
pushed and reproduced on the RTX 4070 and the GB10 Spark.

## Landed

- 0ebd6bc3 Qwen4-35B vision tower sidecar. Native binder
  (`ds4_qwen4_vision.inc`), F32 position kernel (`cuda/qwen4_vision.cuh`),
  engine `--qwen-vision`, auxiliary-map registration, variant-29 host
  routing and tokenizer markers, continuous-lane images.
- ae93fd14 4070 vision lane keeps the 2560 MiB pool and drops partial reuse.
- 7af6c324 Frontier sweep measures incremental prefill and adds the plot.

## Working shapes

- 4070, text: ctx 131072, chunk 1024, q8_0 KV, pool 2560, PLE cache 512,
  MTP on, partial reuse. Decode 51-54 short, 58-60 long; prefill ~1100 tok/s
  on 3.4K tokens.
- 4070, vision: same but reuse off. Image (256-patch, 95 prompt tokens):
  471 ms TTFT, 212 tok/s prefill, 47 tok/s decode. The tower and the 2 GiB
  checkpoint pool do not fit the 128K quote together.
- Spark: ctx 131072, chunk 2048, pool 17280, PLE cache 2048, partial reuse.
  Text 1,736-1,787 prefill, 44-46 decode. Image 245 ms TTFT, 423 tok/s
  prefill.
- Launchers: `VISION=1` opt-in; x86 pins 2560 and drops partial reuse,
  aarch64 keeps its shape.

## Artifacts

- `mmproj-BF16.gguf` 899,282,976 B, sha256
  `078cabaca8d2bb4574f70c9f5f167714bad0d9c22d9d5c5d07d212aba76e4f35`.
  334 tensors, 27 blocks, BF16 matrices, F32 norms/biases/position.
  Extracted from `/data/qwen4-35B-src/checkpoint` (Qwen/Qwen4-35B-A3B at
  849378c8) by `tools/qwen4-vision/extract_vision_sidecar.py`; F32 tensors
  byte-identical to the Unsloth F16 export, worst matrix diff 2.98e-05.
- HF `Jlfn/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF`: sidecar 160c9db9,
  frontier plot and vision card 5a60f92e/671c9ca6/20dd8504, final card
  f47f3930, x86 lane d4c756d5, checksums 3e89ea11.
- Uncommitted by design: async expert fill in `ds4_qwen4_cache.inc` and
  `ds4_metal.m`, `release/qwen4-35b/build_metadata.py`, the handoff and the
  planning docs.

## Queued

- 2K-64K frontier campaign, three fresh runs per PLE variant on both hosts
  (`sweep_frontiers.py`, `plot_ple_frontiers.py`); campaigns were stopped
  when vision took priority.
- 8K max-pool A/B per PLE variant on both hosts.
- Partial-reuse requalification (40K gate, chunk-2048 gate) if the family is
  to declare reuse Qualified.

## TurboQuant research (llama.cpp #20977)

Issue: feature request for TurboQuant KV-cache compression, closed as not
planned after going stale. Sources read this session: the Google Research
post (2026-03-24), the paper arXiv 2504.19874 (ICLR 2026), the independent
PyTorch implementation `tonbistudio/turboquant-pytorch`, and the issue's
comment trail.

What the paper does: randomly rotate each K/V vector so coordinates become
Gaussian, scalar-quantize each coordinate with a Lloyd-Max codebook
(PolarQuant), then add a 1-bit QJL sign stage to unbias inner products.
Claimed: 3-bit KV with no accuracy loss, at least 6x smaller, up to 8x
faster attention logits at 4-bit.

What independent work found:

- QJL hurts attention. Softmax amplifies the variance QJL injects; MSE-only
  beats MSE+QJL in six independent implementations. QJL remains valid for
  vector search, which has no softmax.
- High attention-score cosine (0.9996) does not imply working generation.
  The corrected PyTorch results: K6/V4 with a 128-token FP16 residual window
  is exact at 2K and 4K for about 2x; K4/V2 at 5x fails; 3-bit without a
  residual window produces garbage.
- Q4_0 beats TurboQuant at similar ratios; its advantage is only at 3-bit
  and below. An independent NIAH comparison measured TurboQuant at 2.125 bpe
  scoring 0/30 against an E8 lattice method at 2.0 bpe scoring 30/30.
- Qwen models have key norms of 172-778 against value norms of 2-4, so
  asymmetric K/V bit allocation is mandatory, not an optimization.

Assessment for ds4: the engine already runs q8_0 KV and a packed FP8
compressed-KV path, both around 8 bits. TurboQuant's case starts at 3-4 bits,
exactly where the independent generation tests fail without a residual
window. A 4-bit K6/V4-class path with a FP16 window is the only configuration
with evidence behind it, and at 4-6 bits the memory win over FP8 is small.

Recommendation (2026-12-05): do not add it now. Qwen4 has 10 full-attention
layers (40 layers, interval 4) x 2 KV heads x head_dim 256 = 10,240 K/V
values per token: 10.6 KiB at q8_0, so 0.66 GiB at 64K and 1.33 GiB at 128K;
the F32 indexer caches add 0.39 and 0.80 GiB. Both launchers already run
q8_0 (`KV` default). The Spark serves the full 17,280 MiB expert pool, so a
KV saving there is noise. On the 4070 the vision lane pins the pool at
2560 MiB (start.sh), and the non-vision 128K lane would gain about 0.66 GiB,
roughly 400 of 1,820 resident experts, only at 128K. The evidence-backed
K6/V4 windowed config saves about 0.55 GiB at 128K.

Update (2026-12-06): the cheaper first move landed as an option.
`DS4_QWEN4_INDEX_KV=q8_0` stores the raw and pooled index caches in Q8_0
blocks (136 B per 128-value row against 512 B F32). At 128K with chunk 1024
and MTP on it saves 646 MiB of graph: per-bank 3,466,806,784 ->
2,789,164,544, and the admission ladder moves from a 2,560 to a 3,072 MiB
pool. Gate: top-1 identical at 2.7K and 9K tokens, KL 1.17e-3 and 1.59e-4,
logit cosine 0.985 and 0.980; a 31,698-token needle answers 7,412 on both
lanes with 26 of 32 greedy ids identical. Greedy text can diverge at a
near-tie after the answer (`states`/`says`), so the launcher keeps f32 as
the documented rollback; the x86 launcher now defaults to q8_0, the Spark
stays f32 until its sm_121 build runs the same gate. The x86 lane spends
the 646 MiB on the pool: 2,560 -> 3,072 MiB (1,820 slots), the vision lane
moves off its old 2,560 pin to 3,072 (live image: 505 ms TTFT, 213 tok/s
prefill), and the `/app` script's no-MTP ceiling goes 3,584 -> 5,120 MiB
(3,034 slots, served). A 2K-64K frontier measured decode 54.46 against
50.49 tok/s (paired +3.97, 26 of 32 points, wider at 18K-64K) with prefill
unchanged. Evidence:
docs/evidence/campaigns/2026-12/qwen4-35b-phase5f-index-q8.md.

If we proceed with TurboQuant, the order should be: (1) offline fidelity
harness on the Qwen4-35B KV rows, rotation + Lloyd-Max in Python/C with K/V
asymmetric bits and a residual window; measure attention top-k and NIAH
against q8_0 and FP8 before touching the engine; (2) only if a config
passes, add a new KV format behind an explicit predicate; (3) engine work
then spans layout, quantize and dequantize kernels on CUDA, attention
integration, prefix-reuse and disk-KV compatibility, MTP verify widths, and
the serving quote. V-only q4_0 (K at q8_0) is the cheaper follow-up if 128K
still needs room.

Risks to state before any engine work: softmax variance (drop QJL), Qwen
key-norm asymmetry, capture/restore and disk-KV byte contracts, MTP verify
row widths, and the fact that the upstream issue was closed for maintenance
cost, not because the math was disproven.
