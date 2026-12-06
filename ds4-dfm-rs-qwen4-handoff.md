---
project: ds4-dfm-rs-qwen4
plan_start_commit: 7af6c324702f4952ab728754862cd9dcb35a1867
last_updated_commit: a64adeea155ed15e58b10d73ead5a8600ed860b3
branch: Qwen4
remote: origin https://github.com/JLFN/ds4-dfm-rs.git
handoff_written_at_context_usage: 30%
handoff_written_at: 2026-12-06T12:36:58+01:00
session_id: 01a245fa-f3a2-75e0-83e6-3c706e6e5372
---

# HANDOFF ds4-dfm-rs-qwen4

Audience: the next agent. This file is executed, not read as prose.

Session protocol: run section 6 first. A non-empty first command means this
handoff predates newer work; read those commits before trusting STATE or
PLAN, then advance `last_updated_commit`.

## 1. READ ORDER

1. Run section 6.
2. Confirm branch Qwen4 and the remote match.
3. Read OPEN (5), then PLAN (3), then `QWEN4_ENGINE_PHASES.md` for phases C-H.
4. Continue at the first PLAN step whose work is absent from the diff.

## 2. STATE

- unit: engine Phase A, automatic Qwen4 prefill chunk. Complete and pushed.
- outcome: `DS4_QWEN_PREFILL_CHUNK=auto` resolves to 2,048 below 32K context
  and 1,024 above it, with one allocation halving; both launchers default to
  auto; the host quote uses the same rule and stops overwriting auto.
- verified: `git push` -> origin/Qwen4 at a64adeea; commits 330332cb, a64adeea.
- verified: 4070 at 8K auto -> `prefill=2048`, 1,417-1,425 tok/s against
  1,139-1,198 at 1,024; TTFT 2.50 s against 3.03 s at 3.5K.
- verified: 4070 at 128K auto -> `prefill=1024`, 1,151-1,166 tok/s, unchanged
  from the pinned shape; 2,048 needs 3.44 GiB against 3.30 free.
- verified: 12K turn probe on HEAD restores `cached 8,192` in 3.3 s; a bare
  growing sweep prompt gets `cached 0`, so those frontiers are full prefill.
- verified: Strata commit 209be8e6; the 5,700 tok/s tuple is a 24 GiB
  4090-class run with IQ3_XXS experts resident, 13.5 s implies ~77K tokens,
  15.4 GB is not a Strata VRAM figure.
- verified: Spark campaign running at chunk 2048; BF16 sweeps 1-3 complete
  (32 rows each); the MTP-off and 8K phases follow.
- unverified: Spark Phase A build, Spark MTP-off row, Spark 256K window.
- pre-existing: `qwen_invalid_ple_mb_falls_back` fails (code accepts 768 MiB,
  test expects the 2,048 fallback); `cargo fmt --all --check` diffs in
  lib.rs, ple.rs, qwen4_vision.rs and three serving_host.rs spots.
- accepted risk: the 8K greedy answer changes wording at a near-tie under the
  chunk order change; 2,048 is already the Spark lane's default chunk.

## 3. PLAN

STEP 1
  action: Collect the Spark campaign that is running now.
  files: `~/qwen4-measure/2026-12-06/`, `bench/spark-2026-12-06/`
  command: `ssh -i ~/.ssh/id_ed25519_gb10 leandro@gx10-e1d2.local 'tail -3 ~/qwen4-measure/2026-12-06/campaign.log'`; on `CAMPAIGN DONE`, `scp -r` the directory into `bench/spark-2026-12-06/`.
  acceptance: six `sweep-{bf16,fp8}-run{1,2,3}.csv` with 32 rows each; `probes.csv` carries MTP-off for both PLE variants, the 8K pair and the 256K rows; the log ends `CAMPAIGN DONE`.
  on_fail: read `meta.log` for the failing phase's start rc and bank-runtime line; a refused 256K phase is recorded, not retried blindly.

STEP 2
  action: Build Phase A on the Spark and verify its auto rung.
  files: `~/ds4-dfm-rs-qwen4`, `~/qwen4-art/deploy-linux-aarch64-sm121/bin/ds4-server`
  command: `git fetch origin Qwen4 && git merge --ff-only origin/Qwen4`; `PATH="$HOME/.cargo/bin:$PATH" make -j20 cuda-spark`; copy `ds4-server` into the lane bin; `ART=$HOME/qwen4-art/MQ-Q4K-SSD-PLE-BF16 CTX=131072 PREFIX_REUSE=off MOE_CACHE_MIB=17280 MTP=on ./start.sh start`.
  acceptance: `grep 'Qwen bank runtime' run/server.log` shows the widest admitted cap (expect `prefill=2048` at 128K on GB10); a 3.4K prompt answers.
  on_fail: the halving line names the effective cap; pin `PREFILL=2048` and record it.

STEP 3
  action: Publish the Spark row and correct the reuse text on the hub.
  files: `/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF/{README.md,SHA256SUMS}`, `deploy-linux-aarch64-sm121/{README.md,SHA256SUMS,bin/ds4-server}`
  command: update the row and note, rebuild both SHA256SUMS, `hf upload Jlfn/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF ...`, then diff the raw files.
  acceptance: the row cites measured Spark MTP-off/on; the reuse paragraph says 3.3 s and `cached 8,192` (not 0.32 s / 12,029); hub raw equals local.
  on_fail: regenerate the digests and re-upload; never leave a manifest disagreeing with a README.

STEP 4
  action: Verify the 256K window claim on the Spark.
  files: `~/qwen4-measure/2026-12-06/probes.csv`
  command: start `CTX=262144`, post `body-256k.json`, record prompt/ttft/prefill.
  acceptance: `prompt_tokens` near 256K, the prefill row exists, and the answer completes.
  on_fail: record the admitted ctx and pool; do not raise the claim.

STEP 5
  action: Phase B, resident-expert hits during prefill.
  files: `ds4_qwen4_cache.inc`, `ds4.c`, `ds4_cuda.cu`
  command: A/B the same 8K prompt at `MOE_CACHE_MIB=0` and `4608`; then add a prefill routing map (rows x top-k slot ids) and a slot-path grouped GEMM with a resident fallback.
  acceptance: the A/B proves today's bypass (identical rates); after the change, prefill gains 20-30% at the 4,608 pool on the 4070 with the same answer; no gain expected on the Spark.
  on_fail: fall back on the resident map per miss; keep the cache kill switch.

STEP 6
  action: Phases C-H in `QWEN4_ENGINE_PHASES.md`, one unit each, in its order.
  files: the phase doc names each path and gate.
  command: run that phase's measurement first; adopt only with its acceptance check.
  acceptance: the phase's gate in the doc (KL/top-1, token-level losslessness, or the named A/B).
  on_fail: record the rejection and its cost; move to the next phase.

## 4. FACTS

- paths: repo = /data/ds4-dfm-rs-qwen4; artifact = /app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16; HF staging = /app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF.
- paths: Spark = `ssh -i ~/.ssh/id_ed25519_gb10 leandro@gx10-e1d2.local`, worktree `~/ds4-dfm-rs-qwen4`, artifact `~/qwen4-art`, FP8 PLE `~/qwen4-art/PLE-FP8`, results `~/qwen4-measure/2026-12-06`.
- env: `PREFILL` default is `auto` in both launchers; `DS4_QWEN_PREFILL_CHUNK` >32768 -> 1024, else the 2,048 rung.
- env: x86 lane `INDEX_KV=q8_0`; Spark lane `INDEX_KV=f32`; both `KV=q8_0`.
- lanes: 4070 port 8120 at 128K auto, pool 4,608 MiB, reuse off; Spark port 8121, campaign-managed.
- installed: Spark campaign pid 527790, started 2026-12-06T11:59:20+01:00.
- constraints: 4070 128K admits 1,024 rows only; 8K admits 2,048 and refuses 4,096; Spark keeps all 10,240 experts (17,280 MiB pool).
- commits: Phase A 330332cb; phases doc a64adeea.

## 5. OPEN

- OPEN-1: collect the Spark campaign and fold its CSVs into `bench/` | owner: agent | blocked_by: the campaign process.
- OPEN-2: correct the two reuse claims (0.32 s / 12,029) to the measured 8,192 stride | owner: agent | blocked_by: none.
- OPEN-3: verify the Spark 256K row with a real 256K prompt | owner: agent | blocked_by: STEP 4.
- OPEN-4: rebuild and publish both lane binaries with Phase A | owner: agent | blocked_by: Spark build.
- OPEN-5: decide whether to fix the stale PLE test and the fmt diffs | owner: operator | blocked_by: none.
- OPEN-6: delete the stale HF duplicate lanes `deploy/linux-*` if still present | owner: agent | blocked_by: none.
- OPEN-7: start Phase B after the Spark row is published | owner: agent | blocked_by: STEP 3.

## 6. STALENESS AND PROGRESS

Run these first, every session, from the project root:

    git log --oneline a64adeea155ed15e58b10d73ead5a8600ed860b3..HEAD
    git log --oneline 7af6c324702f4952ab728754862cd9dcb35a1867..HEAD
    git diff --stat 7af6c324702f4952ab728754862cd9dcb35a1867..HEAD
    git log --grep "Unit: .* complete" 7af6c324702f4952ab728754862cd9dcb35a1867..HEAD

- First command non-empty: read the new commits and diffs before trusting
  STATE or PLAN, then advance `last_updated_commit`.
- Frontmatter branch or remote differs: stop and reconcile.
- Trust the diff over the plan; continue at the first step absent from it.

## 7. WRITER CONTRACT

- Write only at a committed, verified, pushed boundary; never mid-work.
- Re-verify every STATE line by running its command; mark unrun lines.
- No narrative, no history, no rationale, no restating of guardrails.
- Keep the fixed keys and section order; the file is parsed with grep.
- Caps: STATE 15 lines, OPEN 15 lines. PLAN has no cap.
- When the unit's PR is merged, delete this file and handoff-note.txt.
