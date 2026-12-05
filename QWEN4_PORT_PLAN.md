# Qwen4-35B-A3B port to ds4-dfm-rs

Status: Phases 1-4 complete; Phase 5 complete for text (bounded device
expert pool, device-resident dense weights, and a q8_0 QSA KV). Phase 5c
puts the SSD PLE on the Rust host path: the sidecar is resolved from the
shape, installed for native, priced in the quote and served from the
/app package. 4K serves 6.2x faster and byte-identical to the mapped
lane; 32K keeps the 6,144 MiB pool. The context contract is the native
1,048,576; the 12 GiB card admits 128K because the q8_0 QSA K/V costs
about 10.6 KiB per token (11.4 GB at 1M), which is a card limit and not a
serving cap. Phase 5e is the active series: speed parity with
llama.cpp, one measured change per step. Landed and measured: 5e.0
(quote from Shape data), 5e.1 (2048-row prefill default), 5e.3a (PLE
priced as host memory, so 128K admits 3584 MiB), 5e.4a (GQA-8 QSA
scores: 2.8K prefill 695 -> 1,189 tok/s, the 128K shape 416.5 -> 555.6),
5e.2a (one expert pool shared by every layer, 78.2% hit at the same
bytes) and 5e.4b (an opt-in m16n8k16 QSA score tile: 1,183 -> 1,302
tok/s at chunk 4096, score delta 3.4e-3). The 128K shape now runs chunk
1024 with the host floor off the device budget (launcher policy): prefill
548.3 -> 950.7 tok/s, decode 47.0. Chunk 2048 needs 0.42 GB more session
bank than the card has and is the 5e.2 tiling target. 5e.6's first run
executes MTP on the Qwen4 bank lane with draft 2 but is slower than off
and not yet token-lossless. Measurement corrected the priority: decode is
11 ms of host wait plus 5-6 ms of fills per token, and the fills already
run at the pinned 18.7 GB/s link rate, so the next decode lever is fewer
kernels per layer, not a faster copy. The Gemma-4 decode-graph lane of
PR #171 does not apply while experts are host-cold (its capture requires
the whole expert table resident; Gemma-4's trunk is 5.73 GB against
Qwen4's 17.30 GiB cold). Next: 5e.2 tiling (chunk 2048), 5e.5 (upload and
argmax), 5e.6b (multi-row cache verify), then the API gates. Phase 5d
(embedded MTP draft) is folded into 5e.6. The multimodal phases below
are open, deferred by operator instruction.
Branch Qwen4, worktree /data/ds4-dfm-rs-qwen4
Base: origin/main 8ae78ebc (Merge PR #163, Gemma4-Hvq)
Owner: the open-grok session receiving this file

## Mission

Serve Qwen4-35B-A3B (Unsloth/official checkpoint, architecture `qwen4exp`)
with ds4 at the artifact's native context of 1,048,576 tokens, with
text/tools/reasoning effort, and image input. Two deployment targets share
one port:

1. Large-memory target: the main weights are resident. This is the first
   bring-up and the correctness target.
2. RTX 4070 SUPER 12 GiB target: GPU attention plus a bounded routed-expert
   cache with host/CPU expert compute, the shape Gemma-4 HVQ already uses on
   this card.

Non-goals for this branch: changing the Gemma4 branch, changing the llama.cpp
installation under /app/qwen4-35B, or publishing artifacts.

## Isolation rules

- Do all work in /data/ds4-dfm-rs-qwen4 on branch Qwen4.
- Never edit /data/ds4-dfm-rs. It is the Gemma4-Hvq-Improvement checkout.
- Keep family-specific code in dedicated files:
  - Rust family code: crates/ds4-core/src/qwen4_35b.rs (new) where possible,
    with the shared Shape/Variant/Serving tables touched only at their
    registration points.
  - CUDA family code: cuda/qwen4_35b_*.cu(h) (new) if a kernel is
    family-specific; otherwise parameterize the existing qwen38_ple.cu.
  - C host glue: ds4_qwen4_*.inc/h (new) if the Gemma pattern of .inc files
    is the better fit; do not fork ds4.c.
- One logical change per commit. Add the measured evidence to the commit or
  to docs/evidence/ with each adoption.

## Verified facts this plan starts from

- Shape is runtime data, not a rebuild: ds4.c:1483-1498 defines DS4_N_LAYER,
  DS4_N_EMBD, DS4_N_VOCAB, DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_EXPERT,
  DS4_N_EXPERT_USED, DS4_N_EXPERT_SHARED and DS4_N_FF_EXP from g_ds4_shape.
- A routed CPU MoE for this family exists: layer_routed_moe_one_prealloc at
  ds4.c:14443, called from layer_ffn_one_decode_scratch (ds4.c:14785), the
  batched worker (ds4.c:14915) and the shared-batch path (ds4.c:15007).
- PLE row width is partly runtime: row_stride_bytes and
  embedding_row_dimension live in the store (ds4_ple.c:1017-1037, 1499).
  The 160 constant is still hardcoded in ds4_ple.h:17, ds4_ple.c:496, 859,
  860, 1755, 2119, cuda/qwen38_ple.cu:89, 97, 115, 120, 485, 491, and
  tests/test_qwen4exp_ple_forward.c:192.
- Qwen4Exp SSD expert streaming is rejected: crates/ds4-core/src/ssd.rs:66-73
  admits only Glm53 and Gemma4Vq, and ssd.rs:413-418 asserts Qwen4Exp errors.
  PLE paging is a separate path and is already supported.
- The Gemma 12 GiB template: cuda/gemma4_cpu_moe.cuh, ds4_gemma4.h and
  run-gemma4.sh use host-cold expert records plus a bounded device slot pool
  (DS4_GEMMA4_MOE_CACHE_MIB=4096). docs/models/gemma4-vq.md records a
  10,916 MiB peak on a 12,282 MiB card and 2,635 tok/s prefill, 42.6 tok/s
  decode on the 4070.
- The SSD-PLE recipe is published in
  Baekpica/Qwen3.8-Flash-Next-Mixed-Quant-SSD-PLE-GGUF:
  reproduction/converter/convert_qwen4exp_gguf.py,
  reproduction/fp8-ple/extract_fp8_ple.py, reproduction/scripts,
  reproduction/manifests, and per-variant quant-recipe.yaml.
- Geometry to add, from Qwen/Qwen4-35B-A3B config.json:
  hidden 2048, 40 layers, 256 experts top-8, shared expert 512, 16 attention
  heads, 2 KV heads, head_dim 256, 32 linear value heads, 16 linear key heads,
  hc_lowrank 256, ngram_vocab_size_base 10,000,000, split_ngram_parts 128,
  ple_embed_dim 2048, PLE row width 128, ple_layer_ids [2], context 1,048,576.
  The existing 3.8 shape is 48 layers, 2560 hidden, 512 experts top-10, 48
  linear value heads, lowrank 320, 20M ngram vocab, PLE row 160, context
  262,144.

## Phase 0: baseline and fixtures (half a day)

1. Build the worktree: `make cuda` (sm_89 is already configured).
2. Run the existing Qwen4Exp tests on the 3.8 fixtures:
   `make test-qwen4exp-loader test-qwen4exp-tokenizer test-qwen4exp-ple
   test-qwen4exp-ple-cuda test-qwen4exp-primitives test-qwen4exp-moe
   test-qwen4exp-gdn test-qwen4exp-qsa`.
3. Record the baseline shape dump and the help output.
4. Put the 35B fixture metadata under tests/fixtures/qwen4-35b/
   (config.json and the GGUF metadata dump; no full weights).
5. Acceptance: baseline is green, and the failures against the 35B GGUF are
   recorded as a list, not a guess.

## Phase 1: 35B shape variant (1-2 days)

Files: crates/ds4-core/src/shape.rs, validate.rs, serving.rs,
serving_host.rs, ds4-cli/src/session_exec.rs, plus a new
crates/ds4-core/src/qwen4_35b.rs if the family helpers grow.

1. Add Variant::Qwen4_35B and SHAPE_QWEN4_35B with the geometry above,
   n_full_attn_count 10, n_indexer_head 4, n_indexer_head_dim 128,
   n_indexer_top_k 2048, n_hc 4, n_nextn_predict 1, n_ssm_conv 4,
   use_qk_norm true, rms_eps 1e-6, hc_eps 1e-6, rope_freq_base 1e7,
   rope_orig_ctx 1048576.
2. Add the family fields the validator currently hardcodes:
   linear_key_head_count, linear_value_head_count, hc_lowrank,
   ngram_vocab_size_base, ple_row_dim. Give each a value in both the 3.8 and
   35B shapes.
3. Replace ArchRoute::Fixed(Variant::Qwen38FlashNext) with a selector that
   reads block_count/expert_count (or a new explicit metadata key) and picks
   Qwen38FlashNext or Qwen4_35B. Unit-test both selections.
4. Replace the literals in validate_qwen4exp (48 value heads, 320 lowrank,
   20M vocab, 160 row width) with the shape fields.
5. Add the new Variant to every exhaustive match the compiler reports.
   Do not guess the list; let the build enumerate it.
6. Acceptance: the validator accepts the 35B GGUF metadata and still accepts
   the 3.8 fixtures; all Phase 0 tests remain green.

## Phase 2: PLE row width 128 (1-2 days)

Files: ds4_ple.h, ds4_ple.c, cuda/qwen38_ple.cu,
tests/test_qwen4exp_ple_forward.c, plus a new 128-row test.

1. Make the expected row dimension come from the manifest/GGUF and compare
   it to the shape's ple_row_dim. Keep 160 as the 3.8 default.
2. Pass row_dim (or the byte stride) into qwen38_ple.cu gather/decode
   kernels instead of the macro. Keep the fast path for 160 and add a 128
   path or a runtime parameter with the same numerical result.
3. Derive BF16/FP8 row bytes from the row dimension; keep the alignment and
   page-size checks.
4. Add CPU and CUDA tests for 128 rows: gather, FP8 decode, partial-row
   straddle across a page boundary.
5. Acceptance: 3.8 PLE tests unchanged, new 128-row tests green, and the
   loader reads a 128-row manifest.

## Phase 3: 35B artifact from the published recipe (2-3 days)

Files: tools/qwen4_35b/ (new): source_map.py, extract_ple.py, verify.py,
README.md; docs/models/qwen4-35b.md.

1. Vendor or reference the Baekpica converter and extractor. Do not modify
   the upstream copies; add a 35B parameterization layer.
2. Source map: generate from model.safetensors.index.json plus config.json,
   using the 3.8 source map as the schema. Every tensor row needs source
   name, shape, target quant type and shard. Start with Q4_K routed experts
   and Q5_0/Q8_0 tails as the 3.8 recipe does.
3. PLE: the 35B table is 128 parts x 1,250,028 rows x 128 BF16 values
   (20,480,458,752 values, 40,960,917,504 bytes BF16). Build the manifest
   with row stride 256 bytes, 4 physical files, 32 parts each, 4096-byte
   alignment. FP8 is 20,480,458,752 bytes plus one BF16 scale.
4. Input is the official BF16 checkpoint (113.7 GB), not the Unsloth IQ4_NL
   table, so the sidecar is lossless. Download only with explicit approval
   and space check.
5. Run the converter, then verify with verify_gguf_structure.py and the
   published hash scripts. Verify the PLE parts against the official
   safetensors PLE tensor.
6. Acceptance: the 35B artifact passes validate_qwen4exp, the loader reads
   every tensor, and the PLE parts hash-match the source.

## Phase 4: resident bring-up (2-3 days)

1. Load the converted artifact on the large-memory target. Start at 8K,
   then 32K, then 131072.
2. Tokenizer: the converter writes `tokenizer.ggml.pre=qwen4` with no
   normalizer, matching `tokenizer-compat/tokenizer.json` (its normalizer is
   null). It must merge `tokenizer.json` `added_tokens` into the token table;
   the first artifact wrote all 33 as `[UNUSED_*]` and could not start chat.
   Verify Chinese, English, code, emoji and every special id.
3. Template: port the Qwen4-35B-A3B jinja. Reasoning effort off/low/high/
   xhigh must map to enable_thinking=false, low, high, xhigh.
4. Text gates: chat completions, tools, streaming, reasoning efforts and
   long-context decode through ds4-server.
5. Vision: the checkpoint carries 333 `model.visual.*` tensors (832 MiB
   BF16) in the same shards; the Hub repository has no separate mmproj.
   Convert them to a sidecar GGUF under the ds4 Qwen vision contract
   (`vision.patch_embed.*`, `vblk.0..26.*`, `vision.merger.*`, exactly 333
   names): patch BF16, position/attention/FFN-up Q8_0, FFN-down BF16,
   norms and biases F32. Wire the `--vision` sidecar bind for Qwen (the
   current list rejects it), then gate on
   tests/fixtures/qwen-images/screen.png and a generated 768x768 image.
6. Video: a clip is N frames through the same vision tower, with the video
   preprocessor's temporal patch (2 frames), frame position ids and the
   `<|video_pad|>` span expansion. Gate on a short synthetic clip; no
   separate weights are needed beyond the vision sidecar.
7. Audio: this checkpoint has none. The pinned 1,466-tensor inventory holds
   1,101 language, 333 vision and 24+8 top-level tensors, and zero
   `audio`/`tts`/`talker`/`speech` tensors; `config.json` has only
   `vision_config`. The seven audio/TTS strings are shared tokenizer
   vocabulary, not a tower. Add a negative gate: the loader must report no
   audio tower, and a request carrying audio parts must fail cleanly. A
   future audio checkpoint is a new phase, not a flag.
8. Acceptance: text, image, video and the audio-absent check pass; the
   reasoning efforts and 128K pass; throughput is recorded.

## Phase 5: 12 GiB hybrid expert path (3-6 days)

1. Reuse the Gemma design: host-cold expert records in the mmap, a bounded
   device slot pool, a staging ring, and CPU compute for cache misses.
2. Reuse layer_routed_moe_one_prealloc for the CPU side; add the GPU/CPU
   dispatch in the Qwen4 MoE step. Keep it opt-in:
   DS4_QWEN4_CPU_MOE=1 and DS4_QWEN4_MOE_CACHE_MIB=N, mirroring the Gemma
   knobs. Default stays all-resident.
3. Add the memory quote/admission term for the Qwen4 expert cache in
   serving_host.rs, modeled on the Gemma expert_cache term.
4. Start at 32K with a 4 GiB cache, then 128K. Record peak VRAM, prefill and
   decode at 2K/8K/32K/128K.
5. Acceptance: 128K admits on the 12 GiB card; text and image parity against
   the resident run; no OOM; measured numbers in docs/evidence/.

Status: landed. Decode is 6.2x faster at 4K with a 6,144 MiB pool (93.2%
hit, byte-identical text); 32K keeps 6,144 MiB (11,083 MiB peak); 128K
admits with a 4,608 MiB pool and `DS4_QWEN4_KV=q8_0` at 9,619 MiB peak.
The main K/V pair is q8_0; the index caches stay F32 (0.78 GiB at 128K)
and are the next term. Evidence:
docs/evidence/campaigns/2026-12/qwen4-35b-phase5-expert-cache.md and
qwen4-35b-phase5b-q8-kv.md.

## Phase 5d: embedded MTP draft (speed, 2-4 days)

The artifact already carries the predictor: `blk.40.nextn.*` with
eh_proj, enorm, hnorm, the head mixer and a full routed MoE
(`crates/ds4-core/src/qwen4_35b/{bind,layout}.rs`). Native binds and
validates it (`ds4.c` weights_bind_qwen4_35b_mtp) and the serial decode
path has the draft and verify code (`qwen_mtp_pick`,
`qwen4exp_graph_mtp_disable`). Serving declares `mtp=Embedded`,
`spec_lane=Serial`, `spec_draft_min=2`, support `Present`, so `auto`
still leaves drafting off until this phase qualifies it. The quote
already prices the draft state (`qwen_mtp_enable_bytes`: one extra QSA
state, capacity hidden rows and the pending HC row per graph).

1. Run the server with `--mtp-mode on` and an explicit `--mtp-draft 2`
   (then 3) at 4K and 32K; the serial lane is the only lane the 12 GiB
   shape uses.
2. Correctness gate, per docs/serving/speculative-sampling.md: the off
   and on runs must produce the same greedy token stream, and a sampled
   run (fixed seed) must draw through the request sampler. A trial draws
   its verify rows with `spec_sample_rows`; a rejected draft must leave
   the committed rows and the GDN state at the accepted prefix. At N=1
   the committed QSA K/V must be bit-identical to the width-1 decode
   with varying rejected-draft values; at N>1 gate the committed-row
   frontier and the token stream, not cache values (rule in AGENTS.md).
3. Measure decode against the non-speculative baseline at draft 2 and 3:
   accepted drafts per step, tok/s, TTFT, peak VRAM. Report the draft
   forward cost separately from the verify width.
4. On the operator's llama.cpp comparison the same artifact drafts at
   this shape, so a gain here is expected rather than speculative. A
   speed claim needs fresh processes and repeated runs; keep `off` as
   the fallback.
5. On pass, raise `mtp_support` to `Qualified` so `auto` drafts, and add
   `--mtp-mode on`/`--mtp-draft` to `start-qwen4-35b-a3b.sh`.
6. Acceptance: token-level lossless against off at greedy and sampled;
   measured decode gain; no admission regression from the draft state.
   Evidence in `docs/evidence/campaigns/2026-12/qwen4-35b-phase6-mtp.md`.

## Phase 5e: speed parity with llama.cpp (measured, one change per step)

Baseline measured 2026-12-05 on the RTX 4070 SUPER, same 2.8K prompt,
greedy, one fresh process per arm, `/app` artifact:

| arm | context / pool | prefill | decode cold | decode warm | peak VRAM |
|---|---|---:|---:|---:|---:|
| llama.cpp b12992, UD-IQ4_XS + IQ4_NL engram | 128K / 6144 | 678.5 | 46.6 | 96.8 | 11,713 MiB |
| ds4, Q4_K + BF16 PLE | 128K / 3072 | 416.6 | 40.7 | 41.9 | 8,123 MiB |
| ds4, Q4_K + BF16 PLE | 32K / 5120 | 414.0 | 47.7 | 53.7 | 9,655 MiB |

Short prompt (`Write a short paragraph...`, 128 greedy tokens): llama.cpp
70.1 cold / 87.7-89.0 warm; ds4 128K 51.0 / 52.8; ds4 32K 55.8 / 60.8.
Pool sweep at 8K: 2560 MiB 39.6, 3072 41.8, 4096 47.5, 4608 50.4, 5632
53.0. Fit over the sweep: `t_ms = 15.9 + 0.090 * misses_per_token`, so the
fixed decode cost is 15.9 ms (62.8 tok/s at a perfect cache) and each
expert miss costs about 90 us. Prefill is flat at 410-416 tok/s across
every pool, which proves prefill bypasses the expert cache.

Target: prefill above llama.cpp's 678.5 and decode at 128K above its
96.8 warm, with token-level lossless greedy output against the current
config. Each step lands alone, is measured, and is kept or reverted on
its own numbers. An expected gain below is a projection until its row is
filled; only measured rows are evidence.

Execution order by measured gain per unit of risk: 5e.0 (done),
5e.1 (done), 5e.3a (done), 5e.4a (done), 5e.2 (next, the MoE worklist is
now the top prefill block), 5e.3b/c, 5e.5, 5e.4b, 5e.6b. Every step uses
the same protocol: fresh process, the 2.8K prompt and a 128-token short
prompt, greedy, three runs per arm, 128K context for decode rows and 8K
for the prefill sweep, q8_0 KV, PLE 512 MiB; report prefill tok/s,
decode cold and warm, peak VRAM, and the expert-cache hit/upload
counters. A step is kept only when the greedy text matches the previous
step's run; on this prompt the answer hash alone is not stable enough
(the baseline itself produced three hashes across three runs).

### 5e.0 Quote from Shape data, one knob per engine (prerequisite)

The quote read Qwen3.8 literals (`QWEN_GDN_VALUE_HEADS = 48`,
`QWEN_GRAPH_LOWRANK = 320`) and published a duplicate
`DS4_QWEN4_PREFILL_CHUNK` that no engine reads (native reads
`DS4_QWEN_PREFILL_CHUNK`, ds4.c:76890). Both over-priced the 35B bank and
made the env knob inert. The trunk terms now come from Shape
(`linear_value_head_count`, `linear_key_head_count`, `hc_lowrank`,
`n_kda_head_dim`, `n_swa_period`), and Qwen4 shares the upstream env.
No speed claim; the gate is that `--check-config` prices the 35B bank at
the same figure the native estimate prints and that a 1024-row chunk
reaches the engine.

### 5e.1 Prefill chunk width 256 -> 2048 (measured, default landed)

Every 256-row chunk touches all 256 experts and re-reads the full routed
set, about 18.1 GB, so the chunk pays that read once for only 256 tokens.
Wider chunks pay it once for more tokens. `DS4_QWEN_PREFILL_CHUNK` now
reaches the native open (5e.0), so the sweep ran on the env knob before
the default moved. Measured on the 4070 SUPER, 2.8K prompt, 8K context,
pool 4096 (4096-row arm at pool 2560, the only admission):

| chunk | first TTFT | prefill tok/s | resend TTFT | resend cached / re-prefilled |
|---:|---:|---:|---:|---|
| 256 | 7.15 s | 419 | 0.56 s | 2,816 / 157 |
| 512 | 5.65 s | 531 | 0.98 s | 2,560 / 437 |
| 1024 | 4.96 s | 608 | 1.82 s | 2,048 / 925 |
| 2048 | 4.66 s | 648 | 1.83 s | 2,048 / 925 |
| 4096 | 4.33-4.54 s | 666-693 | 4.3-4.5 s | 0 / 2,973 |

The 2.8K prompt needs one 4096-row pass and two 2048-row passes, so the
cold-expert model predicts about 2x from 2048 to 4096; measured is 7%.
Chunk width is therefore nearly exhausted: the single-pass arm lands at
llama.cpp's 678 tok/s, and the remaining prefill gap is the read path
(below), not more rows per chunk. Answer hash: 256, 1024, 2048 and 4096
agree; 512 differs, so 512 is not a default until the chunk-frontier
noise gate passes. The reuse boundary is the chunk (resend caches
`floor(prompt/chunk) * chunk`), so a wide chunk trades first-turn TTFT
for multi-turn reuse; the launcher keeps 256 for its 128K shape.
Default is now `QWEN4_NATIVE_DEFAULT = 2048`; the 128K graph cost is
0.55 GiB more bank than 256, which is why the launcher pins 256 there.
Gate (met): the 2048 arm matches the 256 arm's answer hash on the 2.8K
prompt; admission at 8K with pool 4096.

### 5e.2 Tiled sub-layers + hybrid cached/warmed MoE prefill

Blueprint step 1 (QWEN4_GEMMA4_BLUEPRINT.md): run HC/PLE/GDN/QSA in
256-row causal sub-tiles so their scratch stays at the 256-row footprint,
then run one grouped MoE pass over the full chunk (2048 rows), reading
resident experts from VRAM and streaming only the misses through an
open-warmed pinned double buffer. The measured 5e.1 result changes the
priority inside this step: with 2048/4096 rows every expert is touched,
so the hit path can save at most the resident fraction (35-40% at a
6 GiB pool), while the 4.3 s single-pass TTFT says the miss read runs at
about 3.5 GB/s effective, far under PCIe's 25 GB/s. Warm the mmap at
open (`gemma4_stream_warm`, ds4_gemma4_stream.inc:501-531), stage misses
in a pinned ring via `ds4_gpu_upload`, and read slot-resident experts
directly. Tiling is what makes a 2048-row MoE pass coexist with a 6 GiB
pool at 128K; it is not by itself a bandwidth win.
Gain: target 1.5-2.5x over the 648 tok/s row (projection; the 2,700
tok/s figure in the blueprint assumes a 27.5 GB/s cold read and is
unverified). Gate: greedy hash against the 2048-row run; zero evictions
and zero uploads on resident hits; TTFT at 2.8K, 8K, 32K; 128K admits
2048 rows with a 6 GiB pool; nsys shows one H2D per miss. Rollback: env
kill switch per sub-step (warm off, hybrid off, tiling off).

First GX10 contact (evidence: qwen4-35b-phase5e-gb10.md) found a
blocking default-path defect before any speed work: the unified eager
skip left the map unpinned and unflagged, so the routed-expert range copy
failed with EINVAL and the fallback returned NULL; every prefill 500'd.
Recording the coherent direct map in that branch makes the failure
degrade to mapped-serve. With all 256 experts resident on the GB10 the
lane measured 552 tok/s prefill and 29 tok/s decode at 8K, below the
4070's 690/53, so the GB10 must be profiled before it is used as a speed
reference.

### 5e.3 128K quote reclaim: admit a 6 GiB pool

At 128K the quote leaves 3.05 GB for the pool after 5e.0
(shared 3.47 GB + bank 2.79 GB + PLE 0.54 GB + floor 1.07 GB). Four
charges are wrong on a discrete card: PLE is 0.54 GB of host pinned
memory (`ds4_ple.c:1759` `posix_memalign`, `cuda/qwen4_ple.cu:303`
`cudaHostRegister`), the 1.07 GB floor is a unified-memory reserve,
`qwen4_cache_promote_dense` pulls `token_embd` (0.54 GB) into VRAM
although a token reads about 2 KiB of it, and the QSA
`raw_index`/`pooled_index` caches stay F32 (about 0.84 GB at 128K; Q8_0
is about 0.22 GB). Split the discrete headroom (320 MiB) from the
unified floor, keep `token_embd` host-registered, and quantize the
index caches to Q8_0. The reclaim lands in stages; the arithmetic at
128K, 256-row chunk, q8_0 K/V is: 3584 MiB now (PLE charge moved to the
host budget, 5e.3a), about 4600 MiB with `token_embd` host-mapped, and
about 5632 MiB with the Q8_0 index caches.
6144 MiB does not fit with the current bank (3.47 GB shared + 2.79 GB
graph) and a 320 MiB reserve; it needs the tiled sub-layer scratch of
5e.2. Measured at 3584: warm decode 45.2 (from 41.9) and cold unchanged.
Gate: `--check-config -c 131072` admits the pool each stage claims;
peak device under 11.9 GiB; index-cache KL/top-1 against F32 within the
Phase 5b noise floor; 128K needle. Rollback: `DS4_QWEN4_KV=f32` and the
old floor.

### 5e.4 BF16 / FP8 E4M3 context and tensor-core GQA-8 QSA

Blueprint step 3: the 35B QSA is 16 query heads over 2 KV heads (group
8, the Gemma-4 full-attention geometry) at head_dim 256 with top-2048
selection, so it misses the 24-head `gqa12` fast path
(ds4_cuda.cu:28994-29003) and runs scalar kernels with F32-only indexer
caches. Port the Gemma-4 row formats and `m16n8k16` kernels: BF16 K/V and
indexer at 32K (0.80 GB), FP8 E4M3 at 128K (1.63 GB total across the ten
QSA layers including a quantized indexer), reusing
cuda/gemma4_attn_mma.cuh:134-152 and cuda/gemma4_attn_split_mma.cuh:63.
Keep `DS4_QWEN4_KV=f32|q8_0|bf16|fp8` explicit and fall back on refusal.
Gain: 128K QSA+indexer state 6.61 -> 1.63 GB (F32 -> FP8), which is the
room for both the 6 GiB pool and a 2048-row prefill graph; attention
throughput gain is unmeasured. Gate: top-1/KL against F32 on 8K and 128K
within the noise floor; needle at 128K; admission table per format.
Rollback: `DS4_QWEN4_KV=q8_0` or `f32`.

5e.4a (landed): the first profile of the 4096-row prefill put the
generic QSA score kernel at 40.3% (2.56 s), the MoE worklist at 37.6%
(2.39 s) and the pair matmul at 7.7%. The generic kernel spent one
256-thread block per score, about 97M blocks on a 2.8K prompt; the 24-head
gqa12 fast path never applied to Qwen4's 16-head/2-KV shape. A gqa8
kernel (one warp per query head, eight scores per block, q8_0 and F32)
lifted 2.8K prefill from 695 to 1,189 tok/s and the 128K serving shape
from 416.5 to 555.6 tok/s, decode unchanged. Evidence:
qwen4-35b-phase5e-qsa-gqa8.md. The MoE worklist is now the top block, so
5e.2's slot-hit reads are the next prefill lever; true tensor-core
m16n8k16 QSA remains open for the score-and-reduce pair.

### 5e.5 Pinned/queued upload, overlap and fast greedy readback

Blueprint step 4 (upload half): the decode makes 40 blocking 32-byte D2H
routing reads and, per miss, three blocking pageable 576 KiB copies
(`ds4_gpu_tensor_write`, ds4_cuda.cu:5405), plus a 993 KiB logits
readback per token. Pack a slot as one contiguous `[gate,up,down]`
1.69 MiB record, stage through a pinned ring and `ds4_gpu_upload` events,
launch the independent shared-expert projections before the routing
readback, and use the GPU argmax when the request is greedy without
logprobs. These are the mechanisms that make 5e.2's prefill streaming
usable; land them before the tiling if the warm/hybrid path needs them.
Gain: fixed 15.9 -> about 12.5 ms, +12-18% at equal cache. Gate:
bit-identical greedy tokens with the queued path, a kill switch for the
blocking path, nsys shows one H2D per miss and no host-func in decode.

### 5e.6 Cached MTP verify width 2, blk.40 and pin-first slots

Blueprint step 4 (draft half): native has one draft (2-row verify);
`--mtp-draft 3` runs the same code. Relax the cache guard from
`n_tokens == 1` to `n_tokens <= 2` with pin-first multi-row eviction,
include `blk.40` (`n_layer = 41`), loop the pair kernel over the two
rows, add the device-side draft argmax, then qualify and promote
`mtp_support`. Gain: expected 85-100 tok/s at draft 2 (projection;
acceptance decides). Gate: the Phase 5d correctness contract
(token-level lossless against off at greedy and seeded sampled, N=1
cache invariance, N>1 frontier), zero quench events, spec_hits/drafts
logged, no admission regression. Rollback: `--mtp-mode off`.

First measured run (4070, 8K, pool 4096, chunk 2048). Two findings
before any tuning. The caps declared `spec_lane = Serial`, but the
verify pair runs in `qwen_batch_runtime_decode` (ds4.c:48233), so
`--mtp-mode on` was rejected as "runs only on the serial lane"; Qwen4
now declares `SpecLane::Bank`, matching the code. The bank lane itself
is the existing opt-in `DS4_QWEN_BATCH=1` and is unchanged for every
other family. With it:

| arm | decode tok/s | tok/step | greedy hash |
|---|---:|---:|---|
| off | 39.4 / 47.7 / 45.9 | 1.03 | fb8c (all three) |
| on, draft 2 | 24.7 / 27.9 / 33.6 | 1.88 / 1.48 / 1.32 | 11da / fb8c / c21f |

MTP executes and drafts are accepted, but it is 30-45% slower because
the 2-row verify bypasses the expert cache (`n_tokens == 1` gate) and
the stream is not yet token-lossless: three greedy runs produced three
hashes. The off arm in the bank lane also lost the identical-resend
reuse (TTFT 4.57 s versus 1.82 s on the serial lane). So the next step
is the cache guard plus pin-first eviction, then the losslessness
bisect; the serial lane stays the default serving shape until the bank
lane's reuse and MTP gates pass.

### 5e.7 Remaining, only if the previous rows fall short

True multi-token draft (needs a trained multi-step head; not recommended
for this single nextn block), PLE per-token host-function removal beyond
5e.5, and index cache density past the 5e.4 format. Each needs its own
measurement.

## Phase 6: open-grok integration

- Start script under /data/ds4-dfm-rs-qwen4 (or ~/models) with env
  overrides matching run-gemma4.sh.
- A local model entry on a free port (8095 is free; 8096-8099 are taken).
- supports_images true, supports_reasoning_effort true, efforts
  none/low/high/xhigh, context 131072.
- Optional auto-start hook only after the server is stable; do not copy the
  Gemma hook until the model itself passes.

## Gates and evidence

Numerical:
- CPU reference vs CUDA per layer for 35B tensors (max_abs, rms).
- PLE 128-row parity with the official dequantized rows.
- Greedy token agreement against llama.cpp on a fixed prompt; record top-1
  agreement and KL over the first 128 tokens.

Functional:
- Text, tools, streaming, reasoning off/low/high/xhigh.
- Image input through the vision sidecar.
- Video input through the same tower with temporal patch and frame positions.
- Audio-absent: the loader reports no audio tower and audio parts fail
  cleanly (this checkpoint has none).
- 128K prefill and decode.

Performance:
- Prefill and decode at 2K/8K/32K/128K with peak VRAM and host RSS.
- Resident target and 12 GiB target reported separately.

Regression:
- The existing qwen4exp 3.8 tests and the Gemma4 gates stay green.
- No changes to /data/ds4-dfm-rs.

## Risks and fallbacks

- Source-map generation is the largest unknown. Fallback: transform the 3.8
  map by filtering layers and rewriting shapes, then verify tensor by tensor.
- PLE row-width changes touch CUDA. Fallback: compile two gather variants
  (160 and 128) behind a switch to keep the 3.8 path untouched.
- Hybrid CPU MoE may be slow at 128K. Fallback: 32K first, per-layer CPU
  selection, smaller cache; report the admitted shape honestly.
- Vision conversion may lag text. Fallback: land text first, then vision,
  with supports_images=false until the image gate passes.
- 12 GiB may need Q4_K experts. If Q5 does not admit, produce a Q4_K variant
  rather than lowering context silently.

## Start here

Do Phase 0 and Phase 1 first. Use the Unsloth GGUF already on disk at
/app/qwen4-35B/models/UD-IQ4_XS/ for metadata and validator checks only; do
not start the 113.7 GB checkpoint download without approval. Report the
exact validator diff and the list of match arms the compiler demands, with
file:line evidence.
