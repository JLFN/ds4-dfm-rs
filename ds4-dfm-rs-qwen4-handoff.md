---
project: ds4-dfm-rs-qwen4
plan_start_commit: 7af6c324702f4952ab728754862cd9dcb35a1867
last_updated_commit: 9907293ba4ec181cc88ac27814551b60f25633ba
branch: Qwen4
remote: origin https://github.com/JLFN/ds4-dfm-rs.git
handoff_written_at_context_usage: 41%
handoff_written_at: 2026-12-06T11:34:43+01:00
session_id: 01a245fa-f3a2-75e0-83e6-3c706e6e5372
---

# HANDOFF ds4-dfm-rs-qwen4

Audience: the next agent. This file is executed, not read as prose.

## 1. READ ORDER

1. Run section 6.
2. Confirm branch Qwen4 and the remote match.
3. Read OPEN (5), then PLAN (3).
4. Continue at the first PLAN step whose work is absent from the diff.

## 2. STATE

- unit: phase 5f, q8 index cache + vision tower + speed shape. Complete.
- outcome: vision serves on both hosts from `mmproj-BF16.gguf`; the 4070 speed shape uses a 4,608 MiB pool with reuse off.
- verified: `git push` -> origin/Qwen4 at 9907293b.
- verified: x86 binary sha256 e0562eb4bd606b63 is byte-identical to the released and running lane; aarch64 rebuilt at 9907293b (56,021,136 B).
- verified: image 200, 95 prompt tokens; Spark 245 ms TTFT / 423 tok/s prefill, 4070 501 ms / 206 tok/s; description matches the noise fixture.
- verified: speed probe at 4,608 MiB: decode 70.6-72.9 (33 tok), 71.5 (3,383), 66.9-67.5 (16.8K); prefill 1,105.6 / 1,163-1,166; 9,696 MiB used.
- verified: HF commits 2d49e96e (binaries, bench, card) and 6d8e5241 (figure).
- unverified: 2K-64K campaign (stopped at vision pivot), 8K pool A/B, partial-reuse qualification.
- accepted risk: at 128K the 4070 cannot hold the tower and the 2 GiB checkpoint pool together; the speed shape re-prefills a repeated long turn (14.5 s at 16.8K).

## 3. PLAN

STEP 1
  action: Finish the 8K max-pool A/B, one arm per PLE variant, on both hosts.
  files: `tools/qwen4_35b/probes/`, `docs/evidence/campaigns/2026-12/`
  command: `./start.sh stop`; for each PLE variant set `MOE_CACHE_MIB` to the largest admitted pool at 8K, start, run the 3,383-token and 16,823-token probes, `./start.sh stop`.
  acceptance: both hosts admit their largest 8K pool; each arm's CSV has prefill, decode, TTFT and peak VRAM; text answer matches the previous shape.
  on_fail: lower `MOE_CACHE_MIB` one step and re-run; record the refused pool.

STEP 2
  action: Run the 2K-64K frontier campaign, three fresh runs per PLE variant on the 4070 and the Spark.
  files: `tools/qwen4_35b/probes/sweep_frontiers.py`, `plot_ple_frontiers.py`, `/tmp/qwen4-bench/`
  command: per run `./start.sh stop && ./start.sh start`; `python3 tools/qwen4_35b/probes/sweep_frontiers.py --port 8120 --from 2048 --to 65536 --step 2048 --tokens 128 --out /tmp/qwen4-bench/<host>-<ple>-run<n>.csv`.
  acceptance: 32 frontiers per run, incremental prefill sums to the prompt, three runs per variant per host, no truncated CSV.
  on_fail: restart the lane before each run; discard any run whose first frontier is not cold.

STEP 3
  action: Render both frontier charts and upload the evidence.
  files: `plot_ple_frontiers.py`, HF `bench/`
  command: `python3 tools/qwen4_35b/probes/plot_ple_frontiers.py <csvs> --out bench-frontier-<host>.png`; `hf upload Jlfn/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF ...`
  acceptance: two-panel figure with BF16/FP8 medians and 3-run min-max bands; CSVs and figure committed and on the hub.
  on_fail: fix the CSV column mapping; never average a missing run.

STEP 4
  action: Qualify partial reuse for the family if the tower is to keep it.
  files: `crates/ds4-core/src/serving.rs` (`reuse_support`), evidence file
  command: fresh process; 40K prompt extension and identical resend; chunk-2048 arm; record cached tokens, TTFT and answer.
  acceptance: 40K and chunk-2048 gates pass with the documented noise floor; only then set `reuse_support: Qualified`.
  on_fail: keep `Present` and the launchers' `PREFIX_REUSE` knob.

STEP 5
  action: Start phase 5e.2 (tiled sub-layers + hybrid cached/warmed MoE prefill).
  files: `QWEN4_PORT_PLAN.md` §5e.2, `QWEN4_GEMMA4_BLUEPRINT.md`
  command: the 5e protocol: fresh process, 2.8K prompt + 128-token short prompt, greedy, three runs per arm, 128K for decode and 8K for the prefill sweep.
  acceptance: greedy text matches the previous step; prefill and decode both measured and reported.
  on_fail: revert the step alone and re-measure the retained baseline.

STEP 6
  action: Continue the phase 5e order after 5e.2: 5e.3b/c, 5e.5, 5e.4b, 5e.6b.
  files: `QWEN4_PORT_PLAN.md` sections 5e.3-5e.6
  command: the same 5e protocol per step.
  acceptance: each step lands alone with its own measured gain; reject on a regression elsewhere.
  on_fail: keep the baseline and record the rejection cost in the evidence file.

## 4. FACTS

- paths: model = `/app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf`
- paths: sidecar = `mmproj-BF16.gguf` (899,282,976 B, sha256 078cabaca8d2bb4574f70c9f5f167714bad0d9c22d9d5c5d07d212aba76e4f35)
- paths: extractor = `reproduction/converter/extract_vision_sidecar.py`; shipped on HF as `tools/qwen4-vision/`
- paths: source checkpoint = `/data/qwen4-35B-src/checkpoint` (Qwen/Qwen4-35B-A3B @ 849378c8)
- installed: deploy lanes = `/data/ds4-dfm-rs-qwen4/release/qwen4-35b/deploy-linux-{x86_64-sm89,aarch64-sm121}`
- env: `DS4_QWEN4_INDEX_KV=q8_0` = launcher default on x86; Spark stays f32
- env: `DS4_QWEN4_MOE_ASYNC=0` = blocking expert fill for an A/B
- env: `PREFIX_REUSE=off|exact|partial|auto` = launcher override; `VISION=1` loads `$ROOT/mmproj-BF16.gguf`
- constraints: 4070 128K one-bank quote admits 4,608 MiB only with reuse off; 4,864 refused; vision pins 1,536 with reuse off
- constraints: Spark lane = ctx 131072, chunk 2048, pool 17280, PLE cache 2048, partial reuse
- addresses: 4070 `http://127.0.0.1:8120/v1`; Spark `http://127.0.0.1:8121/v1` over `gx10-e1d2.local`

## 5. OPEN

- OPEN-1: finish STEP 1-3 | owner: agent | blocked_by: none
- OPEN-2: start STEP 5 (5e.2) | owner: agent | blocked_by: benchmark campaign or an explicit reprioritisation
- OPEN-3: remove the stale HF duplicate lanes `deploy/linux-*` (pre-HEAD binaries) | owner: operator | blocked_by: approval
- OPEN-4: ignore the built test binaries and `gguf-tools/libds4quants.so` | owner: agent | blocked_by: none
- OPEN-5: Q5 GGUF build and FP8 PLE extraction remain parked | owner: operator | blocked_by: request

## 6. STALENESS AND PROGRESS

    git log --oneline 9907293ba4ec181cc88ac27814551b60f25633ba..HEAD
    git log --oneline 7af6c324702f4952ab728754862cd9dcb35a1867..HEAD
    git diff --stat 7af6c324702f4952ab728754862cd9dcb35a1867..HEAD
    git log --grep "Unit: .* complete" 7af6c324702f4952ab728754862cd9dcb35a1867..HEAD

- First command non-empty: read the new commits before trusting STATE or PLAN.
- Trust the diff over the plan; continue at the first step absent from it.
- Branch or remote differs: stop and reconcile.
