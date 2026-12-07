---
project: ds4-dfm-rs-qwen4
plan_start_commit: 7545373bbd7dd6fc828e34054df62da819dec939
last_updated_commit: f2a7af1a
branch: qwen4-pr
remote: https://github.com/JLFN/ds4-dfm-rs.git
handoff_written_at_context_usage: 62%
handoff_written_at: 2026-12-07T06:45:00Z
session_id: 01a24f26-263e-7e10-a1c1-ec51bd8e1208
---

# HANDOFF ds4-dfm-rs-qwen4

Audience: the next agent. This file is executed, not read as prose.

## 1. READ ORDER

1. Run the staleness and progress commands in section 6.
2. Confirm that branch and remote in the frontmatter match the repository.
3. Read OPEN (section 5), then PLAN (section 3).
4. Continue at the first PLAN step whose work is not in the diff.

## 2. STATE

- unit: Qwen4-35B image admission on the batch lane
- outcome: images are admitted and served; the tower's reads are wrong and are the open gate
- verified: `git log --oneline -1` -> `f2a7af1a Run Qwen4-35B images on the Qwen4Exp lane`; the commit before it is `26eebfb3` (rustfmt only)
- verified: 4070 lane with `VISION=1` (mmproj-BF16.gguf) -> POST /v1/chat/completions with a PNG answers 200, log line `ds4: Qwen vision ready: images=1 patches=256 features=64`, `usage.prompt_tokens=104`
- verified: same lane, 500x500 JPEG -> 200, `images=1 patches=1024 features=256`, prompt 285, `ttft_ms=800`, `prefill_tok_s=436.5`, `decode_tok_s=47.2`
- verified: `cargo test -p ds4-server` -> 430 passed, 1 failed (`cache_identity::tests::bounded_sidecar_and_ple`, pre-existing at `8ae78ebc`); `cargo test -p ds4-server --test parse` -> 31 passed
- verified: `cargo test -p ds4-core --lib vit_image -- --ignored` (needs `make tests/vit_image_ref`) -> Rust `Tower::Qwen` pack is bit-identical to the C reference on every PNG fixture (0 floats differ)
- verified: reference llama.cpp b12992 (`/app/qwen4-35B/start-qwen4-35b-a3b.sh`, UD-IQ4_XS + official mmproj-F16) on this host reads the test images correctly: 320x320 stripes `red, green, blue`; red circle on green -> red on green; Earth photo -> Africa and the Atlantic; 160x160 halves -> `red blue`
- verified: the ds4 lane at the same 320x320 geometry (137 prompt tokens on both) reads `gray, red, black` for the stripes and gray on maroon for the circle; the Earth photo reads as an oval patch
- verified: serving the official `mmproj-F16.gguf` on the ds4 lane gives the same wrong reads, so the extracted sidecar is not the cause
- verified: reference min image budget is 8 tokens (`tools/mtmd/mtmd-model.cpp:672`), ds4 min is 65536 pixels = 64 tokens (`ds4.c:124`); this changes small-image token counts (66 vs 104) but not the matched-geometry misreads
- accepted risk: single-sample answers; the reference and ds4 ran sequentially on one card, clocks unpinned

## 3. PLAN

STEP 1
  action: Reproduce the fidelity mismatch from the serving path before touching kernels.
  files: none
  command: `VISION=1 ./start.sh start` in the 4070 lane, then POST /tmp/q4img/stripes320.png and circle320.png (scripts in `/tmp/q4img/ask.py`); expect `gray, red, black` and gray/maroon
  acceptance: both misread exactly as section 2 records; a different read means the state moved and the rest of the plan must be re-derived
  on_fail: record the new answers and stop

STEP 2
  action: Isolate the stage: compare the engine's projected image features against llama.cpp for one 320x320 image at matched geometry (100 tokens both).
  files: tests/test_qwen_vision_model.c (read), ds4.c:28120 (host prepare), ds4.c:28474 (graph prepare)
  command: run the reference `llama-mtmd-cli` from `/data/llama.cpp-b12992/llama-b12992` on the same mmproj and image, and dump the engine's `graph->image_features` with a readback as `tests/test_qwen_vision_model.c:39` does
  acceptance: the first diverging stage is named (patch embedding, position indices/mRoPE, merger row order, or pad-row injection) with a numeric delta
  on_fail: if features match, move to the pad-row injection in the prefill graph and compare the model's frontier logits with the reference's

STEP 3
  action: Fix the named stage and prove the reference prompts read correctly.
  files: ds4.c and/or cuda/qwen4_vision* only after STEP 2 names one
  command: rerun the four reference prompts (stripes320, circle320, letters, photo)
  acceptance: stripes read red/green/blue; circle red on green; photo names Earth/Africa; letters read AB
  on_fail: revert; keep the host admission change and report the tower gate as open

STEP 4
  action: Record the measurement and rewrite the model page's open row.
  files: docs/models/qwen4-35b.md, docs/evidence/campaigns/2026-12/
  command: update the status paragraph and open row 2 with the gate and the numbers
  acceptance: the page states admitted-and-qualified or admitted-and-open with the measured reads
  on_fail: none; the page must not claim vision without the reference comparison

STEP 5
  action: Commit and push qwen4-pr.
  files: the STEP 3 files and docs
  command: `git add -A && git commit -F -` then `git push origin qwen4-pr`
  acceptance: `git rev-list --left-right --count HEAD...origin/qwen4-pr` reads `0 0`
  on_fail: do not amend a pushed commit; add a follow-up

The final commit of the unit ends with the trailer:
Unit: 2 complete

## 4. FACTS

- paths: worktree = /data/ds4-dfm-rs-qwen4; 4070 lane = /app/qwen4-35B-art/hf/qwen4-v2/deploy/linux-x86_64-sm89; artifact = /app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16
- paths: extracted tower = /app/qwen4-35B-art/hf/qwen4-v2/mmproj-BF16.gguf; official tower = /app/qwen4-35B/models/mmproj-F16.gguf
- paths: reference deployment = /app/qwen4-35B/start-qwen4-35b-a3b.sh (llama.cpp b12992, UD-IQ4_XS + engram PLE, port 8096); reference sources = /data/llama.cpp-b12992-src; release binaries = /data/llama.cpp-b12992/llama-b12992
- paths: test images and scripts = /tmp/q4img (`stripes320.png`, `circle320.png`, `letters.png`, `photo.jpg`, `ask.py`)
- installed: 4070 lane bin = lane `bin/ds4-server`, currently the `f2a7af1a` build; lane restarted without `VISION` after the session (original shape)
- build: `make ds4-server -j8` (Rust host, reuses the native objects); `make ds4-server-c` builds the C host but it has no way to bind the Qwen tower
- env: lane vision shape = `VISION=1`, pool 3072 at 128K q8_0 index, partial reuse dropped, MTP still on
- constraints: vision and the 2 GiB partial-reuse checkpoint pool do not fit together at 128K; the launcher handles the pool choice
- constraints: never edit /data/ds4-dfm-rs (Gemma4); one GPU job at a time (the reference server needs the whole card)
- constraints: Spark lane `~/qwen4-art/deploy-linux-aarch64-sm121` still carries the old host; rebuild from this branch when the gate lands

## 5. OPEN

- OPEN-1: Qwen4-35B tower fidelity against llama.cpp b12992 | owner: agent | blocked_by: nothing
- OPEN-2: Rebuild and install the Spark (sm_121a) lane from this branch, then repeat the four reference prompts there | owner: agent | blocked_by: OPEN-1
- OPEN-3: Reconcile the min image budget (ds4 65536 px vs reference 8 tokens) once the tower reads correctly; token counts differ on small images | owner: agent | blocked_by: OPEN-1
- OPEN-4: MTP draft chain still proposes one token (accepted-prefix catch-up for k drafts) | owner: agent | blocked_by: nothing
- OPEN-5: Delete remote branch Qwen4 (afed8483) now that qwen4-pr is the reviewable history | owner: operator | blocked_by: operator approval

## 6. STALENESS AND PROGRESS

    git log --oneline 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git diff --stat 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git log --grep "Unit: .* complete" 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
