# Qwen4-35B-A3B Phase 4: text bring-up

Date: 2026-12-05. Branch `Qwen4`, worktree `/data/ds4-dfm-rs-qwen4`.
Artifact: `Qwen4-35B-A3B-MQ-Q4K.gguf`, 22,041,303,840 bytes, sha256
`1de0ab3d51d3929794f39d677f1d5f68d95fb3f2c321beb7e1f0549bd42facc2`
(`/data/qwen4-35B-art/main-v2/`). Source: official
`Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0,
113,664,855,284 bytes in 33 shards. Reference: llama.cpp b12992
`src/models/qwen4exp.cpp:258-334`.

## Result

The text model loads and generates on one 12 GiB RTX 4070 SUPER. It is a
functional bring-up, not a performance record.

    ./ds4 -m .../Qwen4-35B-A3B-MQ-Q4K.gguf --cuda -c 4096 \
      -p "Explain in one sentence why the sky is blue." -n 16 --temp 0

    CUDA registered 20.53 GiB model mapping for device access
    Qwen SSD-PLE ready: cache=2048 MiB workers=32 direct=4/4 dtype=BF16
    model units base: 84 units, covered 20.52 GiB, promote 3.22 GiB,
      cold 17.30 GiB
    model source base: map 20.53 GiB, device 0.00 GiB, host-pinned 20.53 GiB
    Qwen graph allocated: ctx=4096 prefill=256; measured 279.0 MiB
    The user wants a one-sentence explanation of why the sky is blue.

Wall 4.59 s for the prompt and the requested tokens (it stopped early),
host maxrss 24,634,220 KB, GPU 1.2 GiB used, fan 0 percent. The quiet fan
is expected: the current lane is host-pinned zero-copy, so weights cross
PCIe and the card is not saturated.

## Static gates

- `--identify`: family=25 variant=29, 911 tensors, 79 KV.
- `--validate`: ok.
- Layout audit against `--layout qwen4-35b`: 911 specs, 911 tensors,
  0 ndim/dim mismatches.
- `verify_tokenizer.py`: 33 added tokens at their ids; bos
  `<|endoftext|>`, eos `<|im_end|>`, pad `<|endoftext|>`.
- `verify_gguf_structure.py --license ...`: ok, no errors, 911 tensors.
- Type bytes: Q4_K 18,572,378,112; Q8_0 2,656,600,064;
  F32 89,267,712; BF16 712,048,640.
- CPU engine open passes the tokenizer and the C binder, then stops at
  the CUDA-only guard (expected).

## Defects fixed in this phase

1. Tokenizer. `convert_35b.py` built the reverse vocab from
   `tokenizer.json` `model.vocab` only. All 33 added tokens were written
   as `[UNUSED_<id>]`; no chat path could start. The converter now merges
   `added_tokens`, and `verify_tokenizer.py` asserts them. The source
   tokenizer has no normalizer, so `pre=qwen4` is the correct contract.
2. nextn eh_proj. The two 2048x2048 MTP sources feed one matmul over the
   concatenated input; they must merge on the input axis to [2048, 4096]
   (GGML ne [4096, 2048]). `stage_merges.py` merged every pair on the
   output axis and produced a transposed projection.
3. PLE conv rank. `blk.1.ple_conv1d.weight` is 3-D in the contract
   (ne [4, 1, 8192]); the source map squeezed it to 2-D.
4. QSA prefill scratch. The eight-row score scratch is valid only for
   the fused kernel at 24 query heads, 2 KV heads and 256-wide heads.
   Qwen4-35B has 16 query heads, so `qsa_fused_applies` is false and the
   generic score path needs `capacity` rows. Decode worked; prefill failed
   at layer 3 until `qwen4exp_qsa_score_rows` used the same predicate as
   `qsa_fused_applies` (ds4_cuda.cu:28893-28902).

The layout audit was run before the GPU attempt and caught 2 and 3;
the QSA failure was found by stage-tagging the first prefill.

## Code

- 0a9a2dda: C family 25, variant 29, shape, derived hc_lowrank and
  linear heads.
- e92513d8: 35B binder (merged HC/qkv/beta views, separate index q/k,
  no-tail routed down, output HC head, nextn), graph branches, PLE
  dispatch, tokenizer fix, verify_tokenizer.py.
- 2ec05a4e: QSA scratch predicate, stage-tagged forward failures.
- 1977608b: source-map merge axis and conv rank.

## Package

The HF package at
`/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF` was
replaced with the v2 file and its metadata, README and tooling were
refreshed. `reproduction/scripts/verify_artifact.py .` re-hashed the GGUF
and all four PLE bins and printed `artifact verified`. Nothing was
uploaded.

## Next

Phase 5, the bounded expert cache on the Gemma-4 pattern: expert records
host-cold, a MiB-sized slot pool filled on routed misses, a CPU lane for
x86-64, and an admission quote that charges the pool. The handoff §5
distills the Gemma files, knobs, quote and measured numbers, and maps
them to the Qwen4 Q4_K expert slices. Vision, video and audio remain
deferred by operator instruction (plan Phase 4 items 5-7).
