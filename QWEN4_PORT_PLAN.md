# Qwen4-35B-A3B port to ds4-dfm-rs

Status: Phases 1-4 complete; Phase 5 complete for text (bounded device
expert pool, device-resident dense weights, and a q8_0 QSA KV). 4K
serves 6.2x faster and byte-identical to the mapped lane; 32K keeps the
6,144 MiB pool; 128K admits with a 4,608 MiB pool and q8_0 KV at 9,619
MiB peak. The index caches and long-prompt prefill are the remaining
Phase 5 measurements. The multimodal phases below are open, deferred by
operator instruction.
Branch Qwen4, worktree /data/ds4-dfm-rs-qwen4
Base: origin/main 8ae78ebc (Merge PR #163, Gemma4-Hvq)
Owner: the open-grok session receiving this file

## Mission

Serve Qwen4-35B-A3B (Unsloth/official checkpoint, architecture `qwen4exp`)
with ds4, with a 128K working context, text/tools/reasoning effort, and image
input. Two deployment targets share one port:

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
