---
project: ds4-dfm-rs-qwen4
plan_start_commit: 7545373bbd7dd6fc828e34054df62da819dec939
last_updated_commit: 4c1ee985
branch: qwen4-pr
remote: https://github.com/JLFN/ds4-dfm-rs.git
handoff_written_at_context_usage: 66%
handoff_written_at: 2026-12-07T07:12:00Z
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

- unit: Qwen4-35B vision fidelity (the two temporal patch halves)
- outcome: the tower now reads the reference prompts correctly; measured on the 4070 lane with both sidecars
- pushed 2026-12-07: `git push origin qwen4-pr` e7e6efaf..4c1ee985; `git rev-list --left-right --count HEAD...origin/qwen4-pr` -> `0 0` (5 commits at the head)
- rebuilt 2026-12-07 from 4c1ee985: x86 sm_89 `ds4-server` 80,635,432 B sha `ebfa1fca...` installed to the 4070 deploy dir (backup `bin/ds4-server.bak-0725`, `SHA256SUMS` refreshed); aarch64 sm_121a `ds4-server` 56,018,752 B sha `f1fe04a3...` built in `~/ds4-qwen4-vision` on the Spark (CUDA 13.0) and installed to `~/qwen4-art/deploy-linux-aarch64-sm121/bin` (backup `ds4-server.bak-f58bc934`)
- build pitfall (fixed 2026-12-07): `make -B` and `make cuda-spark` re-made the committed fixture binaries through the builtin cc rule (x86 `gen_v2_ref` fails on `__fp16` under gcc 14.2). The Makefile now gives the three fixture harnesses an explicit empty rule. `make -B ds4-server` exits 0 and leaves them untouched. The recorded `-arch` is also a real dependency of every nvcc output, so `cuda-spark` no longer needs `-B` and switching cuda targets recompiles instead of mixing objects.
- cause (verified by reading the artifacts): `v.patch_embd.weight` and `.1` are two separate contiguous 768-input convolutions; llama.cpp runs both over the same still frame and sums them (`tools/mtmd/mtmd-graph.cpp:371-375`). The old binder merged them into one 1536-input GEMM, whose per-output row read across `kernel_0` rows 2o and 2o+1.
- fix: bind both halves; split the packed frame rows and run one GEMM per half, adding the results (`ds4_gpu_qwen4exp_vision_patch_project_tensor`, `cuda/qwen4_vision.cuh`). Embedded towers keep the single 5D convolution. The merger GELU now matches llama.cpp's tanh form.
- verified 2026-12-07, 4070 lane `VISION=1` (128K, q8_0 K/V and index caches, 3072 MiB pool, MTP on), `mmproj-F16.gguf` and `mmproj-BF16.gguf` in turn:
  - stripes320 -> `red, green, blue`; circle320 -> red circle on a green background; letters.png -> `AB`; colors.png -> `red, blue`
  - each POST 200 in 0.6-1.0 s, `Qwen vision ready: images=1 patches=400 features=100` for 320x320
  - text-only request -> `ready`; serve log `continuous rolling path=cont served=1 fallback=0`
- verified: llama.cpp b12992 on this host reads the same prompts correctly (stripes `red, green, blue`, circle red on green, letters `AB`, Earth photo names Africa and the Atlantic)
- verified: `cargo test -p ds4-server` -> 431 passed, 0 failed; `cargo test -p ds4-server --test parse` -> 31 passed
- restored: original 4070 lane back on port 8120 (pid 764132, deployed binary, qwen4-v2 artifact, 131072 ctx, q8_0 K/V, 3072 MiB pool, partial reuse, MTP on); text request answered `ready`
- accepted risk: single-sample answers, clocks unpinned, one card for both engines
- not run: the native vision unit binaries (`make test-qwen-vision-*`) — the end-to-end tower run exercises the changed kernels; run them if a kernel-level gate is requested

## 3. PLAN

STEP 1 (done 2026-12-07)
  action: Push approved and executed; nothing left.
  files: none
  command: `git rev-list --left-right --count HEAD...origin/qwen4-pr` (reads `0 0`)
  acceptance: met

STEP 2
  action: Rebuild the Spark (sm_121a) lane from this branch and repeat the four prompts there.
  files: none
  command: build on the Spark worktree (`~/ds4-improve`), install into `~/qwen4-art/deploy-linux-aarch64-sm121`, `VISION=1 ./start.sh start`, then the four prompts from `/tmp/q4img`
  acceptance: the same four reads as the 4070 record
  on_fail: record the answers and the shape; do not claim Spark vision

STEP 3
  action: Reconcile the minimum image budget (ds4 65536 px = 64 tokens vs reference 8 tokens at `tools/mtmd/mtmd-model.cpp:672`) now that reads are correct.
  files: ds4.c (image probe), crates/ds4-core/src/vit_image.rs
  command: compare token counts and answers on a 128x128 image between ds4 and the reference
  acceptance: small images match the reference token count and read

STEP 4
  action: Record the fix in the evidence campaign if a dated report is wanted.
  files: docs/evidence/campaigns/2026-12/qwen4-35b-optimization-2026-12-06.md
  command: add the patch-half gate with the measured reads and the commit
  acceptance: the report names commit `cc5c2322`, the artifact, the host and the prompts

## 4. FACTS

- paths: worktree = /data/ds4-dfm-rs-qwen4; 4070 lane = /app/qwen4-35B-art/hf/qwen4-v2/deploy/linux-x86_64-sm89; artifact root = /app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF
- paths: towers = official F16 `/app/qwen4-35B/models/mmproj-F16.gguf`; extracted BF16 `<artifact root>/mmproj-BF16.gguf`
- paths: reference = /app/qwen4-35B/start-qwen4-35b-a3b.sh (llama.cpp b12992, port 8096); sources /data/llama.cpp-b12992-src; binaries /data/llama.cpp-b12992/llama-b12992
- paths: test images = /tmp/q4img (`stripes320.png`, `circle320.png`, `letters.png`, `colors.png`); query script `ask2.py` (reasoning off, 60 tokens); launcher shim `ds4-server-shim` maps `--qwen-vision` to the repo host's `--vision`
- build: `make ds4-server -j8` (173 s for the full native rebuild at sm_89)
- env: vision shape = `VISION=1`, pool 3072 at 128K q8_0 index, partial reuse dropped, MTP on draft 2; launcher picks the pool
- constraints: never edit /data/ds4-dfm-rs (Gemma4); one GPU job at a time; restore the lane after testing
- constraints: with `VISION=1` the launcher passes `--qwen-vision`, which the repo host spells `--vision`

## 5. OPEN

- OPEN-1: Spark sm_121a binary rebuilt and installed at 4c1ee985; its four-prompt lane run remains | owner: agent | blocked_by: nothing
- OPEN-2: Minimum image budget (65536 px vs the reference 8 tokens) | owner: agent | blocked_by: nothing
- OPEN-3: MTP draft chain still proposes one token (accepted-prefix catch-up for k drafts) | owner: agent | blocked_by: nothing
- OPEN-4: Delete remote branch Qwen4 (afed8483) now that qwen4-pr is the reviewable history | owner: operator | blocked_by: operator approval
- OPEN-5: closed 2026-12-07 (pushed; origin/qwen4-pr at 4c1ee985)

## 6. STALENESS AND PROGRESS

    git log --oneline 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git diff --stat 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git log --grep "Unit: .* complete" 7545373bbd7dd6fc828e34054df62da819dec939..HEAD

## 7. hVQ RUNTIME UNIT (2026-12-07, in progress)

- unit: Qwen4-35B-A3B hVQ runtime support (engine side; the artifact is produced by the toolkit session in /data/VQ_tools).
- contract: arch `qwen4exp`, `qwen4exp.variant = qwen4-35b-a3b-hvq`, `qwen4exp.format_version = 3`, `qwen4exp.recipe_id = qwen4-35b-a3b-hvq`, `qwen4exp.codebooks` map. No VQ8 base release.
- landed Rust: `Variant::Qwen4_35B_Hvq = 30` and `SHAPE_QWEN4_35B_HVQ` (shape.rs); identify/route (identify.rs); hVQ metadata and book-map validation (qwen4_35b/metadata.rs); 82 books + 31,488 GVQ1 matrices in bind/layout; serving/changelog/model-page text. Gates: `cargo test -p ds4-core --test qwen4_hvq`, `cargo test -p ds4-core --lib qwen4_35b`, `./ds4 --layout qwen4-35b-hvq` (32,358 specs).
- landed native: `DS4_VARIANT_QWEN4_35B_HVQ = 30` and the shape case; `ds4_qwen4_hvq.h` source/plan API; `cuda/qwen4_hvq.cuh` (plan builder, gate/up and down row kernels); binder and validator branches; MoE forward branch in `qwen4exp_moe_prepare`; slot cache disabled on the variant; graph carries the plan. Gate: `make test-qwen4-hvq` (both bit widths vs the container reference). `make ds4-server` and `make ds4` link.
- verified 2026-12-07: plain Qwen4 artifact still `--identify`/`--validate` ok; `cargo check --workspace --all-targets` clean; `cargo test -p ds4-core` 821 passed, 16 ignored, with two unrelated failures on this host: `minimax_h3::render::tests::mux_pipe_lifetimes` (child exit 101) and `ds4-server cache_identity::tests::bounded_sidecar_and_ple` (the /tmp filesystem returns the same mtime/ctime nanoseconds for two back-to-back writes, so its `assert_ne!` cannot pass; probe: two writes to /tmp gave identical `st_mtime_ns`/`st_ctime_ns`). Neither touches the hVQ code.
- decided with the operator 2026-12-07: runtime/engine support is this session's scope and the target artifact is Route A (patch into the published GGUF). The variant word is `qwen4-35b-a3b-hvq`; there is no VQ8 name. The toolkit recipe's `family.variant` was changed from `qwen4-35b-a3b-vq8` to `qwen4-35b-a3b-hvq` and the example output names dropped `hvq8`.
- open: load and serve the first toolkit artifact; identical-resend serving check; build and compare the opt-in tiled prefill GEMM (`DS4_QWEN4_HVQ_MMA=1`; added, not built or measured); slot cache for the 12 GiB lane.
- coordination: the rmux 2:0 toolkit session creates `ds4_qwen4_hvq_stats.cuh` in this worktree and edits `ds4.c` for the hook; do not touch that file or those lines. Artifact assembly route is the user's choice, with Route A (patch into the published GGUF) chosen for the engine target.
