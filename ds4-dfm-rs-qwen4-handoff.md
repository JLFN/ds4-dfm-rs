---
project: ds4-dfm-rs-qwen4
plan_start_commit: 7545373bbd7dd6fc828e34054df62da819dec939
last_updated_commit: 7545373bbd7dd6fc828e34054df62da819dec939
branch: qwen4-pr
remote: https://github.com/JLFN/ds4-dfm-rs.git
handoff_written_at_context_usage: 88%
handoff_written_at: 2026-12-06T18:20:00Z
session_id: 01a245fa-f3a2-75e0-83e6-3c706e6e5372
---

# HANDOFF ds4-dfm-rs-qwen4

Audience: the next agent. This file is executed, not read as prose.

## 1. READ ORDER

1. Run the staleness and progress commands in section 6.
2. Confirm that branch and remote in the frontmatter match the repository.
3. Read OPEN (section 5), then PLAN (section 3).
4. Continue at the first PLAN step whose work is not in the diff.

## 2. STATE

- unit: Qwen4 long-context reuse, stride floor
- outcome: no engine change this unit; the diagnosis in PLAN replaces an earlier wrong one (the floor is not the active driver at 128K)
- verified: `grep -n 'stride < 4096u' ds4.c` -> three sites, 48107 qwen, 60063 solar, 61913 motif3
- verified: `ds4-bench ... --ctx-start 8192` at 8,192 prompt -> chunk 2048 gives 2039 tok/s prefill, 1024 gives 1812, 512 gives 1538, 256 gives 1133, decode 69 tok/s in every case
- verified: server at ctx 131072, 8,012-token prompt, three requests -> 1362 tok/s prefill, 50-55 tok/s decode, TTFT 5.9 s steady
- verified: identical 1,587-token resend over HTTP -> `cached_tokens: 0` twice, TTFT 1486 then 1446 ms
- verified: lane log at ctx 8192 -> `partial=32 x 64.03 MiB checkpoints stride=4096`, and at ctx 131072 -> stride=8192
- verified: Spark, serial vs bank lane, three interleaved runs, clock 2177-2190 MHz -> prefill 624.9-939.4, decode 36.9-39.7, lanes indistinguishable
- verified: Spark BF16 (38.15 GiB table) vs FP8 (19.07 GiB), three interleaved runs -> prefill 844.3 vs 857.6 mean, decode 37.8 vs 37.9, no difference
- unverified: whether lowering DS4_PARTIAL_PERIODIC_TARGET improves anything; not built, not run
- accepted risk: run-to-run spread on both hosts is up to 33 percent with the clock recorded at 2177-2190 MHz, so single-sample comparisons are invalid
- accepted risk: the 50-55 tok/s decode figure comes from a repetitive filler prompt; dense prose measured 20.2 tok/s on the same lane

## 3. PLAN

STEP 1
  action: Read the stride driver in all three runtimes before changing anything.
  files: ds4.c (48046 qwen_batch_runtime_create_cap, 60003 solar_batch_runtime_create, 61787 motif3_batch_runtime_create)
  command: `sed -n '48100,48112p;60057,60068p;61907,61918p' ds4.c`
  acceptance: the three blocks are identical in form: `stride = ceil(ctx/DS4_PARTIAL_PERIODIC_TARGET)`, then `max(4096)`, then align 4096
  on_fail: stop and report; do not edit a site whose caller is unknown

STEP 2
  action: Compute the stride the lane actually gets at each context, to confirm the floor is not the driver.
  files: none
  command: for ctx in 8192 65536 131072 262144; do echo $ctx $(( (ctx+23)/24 )); done
  acceptance: 342, 2731, 5462, 10923; after max(4096) and align these give 4096, 4096, 8192, 12288
  on_fail: recheck DS4_PARTIAL_PERIODIC_TARGET at ds4.c:47904

STEP 3
  action: Change DS4_PARTIAL_PERIODIC_TARGET from 24 to 32 in the engine and mirror it in the Rust stride function; the two must stay in lockstep or the server admits a cut with no native checkpoint.
  files: ds4.c:47904, crates/ds4-server/src/serve_cont.rs:744 (SOLAR_PARTIAL_PERIOD)
  command: `sed -n '47900,47910p' ds4.c` and `sed -n '740,752p' crates/ds4-server/src/serve_cont.rs`
  acceptance: both read 32; `make -j20 cuda CUDA_ARCH=sm_89` exits 0; `cargo test -p ds4-server` shows the same pass count as at 7545373b
  on_fail: revert both to 24 together; a mismatch is worse than no change

STEP 4
  action: Prove reuse now restores on a session-sized prompt, over HTTP, with the trace on.
  files: none
  command: start the lane at CTX=131072 PREFILL=1024 with TRACE=/tmp/q4trace.jsonl, send the same 5,920-token prose prompt twice, read `usage.prompt_tokens_details`
  acceptance: the second response reports `cached_tokens` above 0 and a TTFT at least 2x lower than the first; the trace shows `reuse_miss` absent or "none"
  on_fail: capture `reuse_miss` from the trace and report its value rather than guessing

STEP 5
  action: Measure decode at the session's real prompt shape, not filler.
  files: none
  command: two 5,900-token dense-prose requests, record decode_tok_s and tok_per_step from `timings`
  acceptance: decode and tok_per_step reported with the prompt hash, so a filler-vs-prose difference is visible
  on_fail: report the numbers as measured; do not compare across prompt shapes

STEP 6
  action: Commit the stride change with the measured before and after, and push qwen4-pr.
  files: ds4.c, crates/ds4-server/src/serve_cont.rs
  command: `git add -A && git commit -F -` then `git push origin qwen4-pr`
  acceptance: `git log --oneline -1` shows the new commit and `git rev-list --left-right --count HEAD...origin/qwen4-pr` reads 0 0
  on_fail: do not amend a pushed commit; add a follow-up

The final commit of the unit ends with the trailer:
Unit: 1 complete

## 4. FACTS

- paths: worktree = /data/ds4-dfm-rs-qwen4; lane = /app/qwen4-35B-art/hf/qwen4-v2/deploy/linux-x86_64-sm89; artifact = /app/qwen4-35B-art/hf/qwen4-v2/MQ-Q4K-SSD-PLE-BF16
- paths: Spark worktree = ~/ds4-dfm-rs-qwen4 on gx10-e1d2 (192.168.1.91); Spark lane = ~/qwen4-art/deploy-linux-aarch64-sm121
- installed: ds4-server (4070 lane) = lane bin/ds4-server, rebuilt from 7545373b
- installed: ds4-server (Spark lane) = ~/qwen4-art/deploy-linux-aarch64-sm121/bin/ds4-server, same source, sm_121a
- registered: open-grok models = ~/.opengrok/config.toml, entries qwen4-35b-a3b-ds4 (131072, port 8120) and qwen4-35b-a3b-spark (262144, 192.168.1.91:8121)
- env: DS4_QWEN4_KV=q8_0, DS4_QWEN4_INDEX_KV=q8_0 (4070) or f32 (Spark), DS4_QWEN4_MOE_CACHE_MIB=3072 (4070) or 17280 (Spark), DS4_QWEN_PLE_CACHE_MB=512, DS4_QWEN_PREFILL_CHUNK=1024 at 128K
- env: lane overrides = CTX, PREFILL, MOE_CACHE_MIB, PLE, PLE_DIR, PLE_CACHE_MIB, MTP_DRAFT, MAX_SEQS, TRACE, FAST=1
- constraints: prefix-reuse partial is already passed by the launcher; the flag is not the problem
- constraints: checkpoint slab is 32 slots at 64.03 MiB each and is fixed regardless of stride, so stride changes cost no memory
- constraints: DS4_PARTIAL_CHECKPOINT_SLOTS=32 and DS4_PARTIAL_PERIODIC_TARGET=24 at ds4.c:47903-47904
- constraints: never edit /data/ds4-dfm-rs (Gemma4, a different project)
- constraints: Spark clock policy 300-2200 MHz is operator-owned; do not stop or restart nvidia-clocks.service

## 5. OPEN

- OPEN-1: Land the stride change and prove cached_tokens above 0 on a resend | owner: agent | blocked_by: nothing
- OPEN-2: Explain why decode is 50 tok/s on filler prose and 20 tok/s on dense prose at the same context | owner: agent | blocked_by: OPEN-1
- OPEN-3: Explain the 33 percent run-to-run spread at a steady 2177 MHz on the Spark | owner: agent | blocked_by: nothing
- OPEN-4: Decide whether Spark serves BF16 or FP8 PLE; measured equal speed, FP8 saves 19 GiB | owner: operator | blocked_by: OPEN-3
- OPEN-5: Delete remote branch Qwen4 (afed8483) now that qwen4-pr is the reviewable history | owner: operator | blocked_by: operator approval
- OPEN-6: The MTP drafter still proposes one token; the chain needs the accepted-prefix catch-up generalised to k drafts, per the agy consult recorded in this session | owner: agent | blocked_by: nothing
- OPEN-7: tools/qwen4_35b/gemm_ceiling.cu is modified in the worktree and uncommitted (probe shapes widened to the decode regime) | owner: agent | blocked_by: nothing

## 6. STALENESS AND PROGRESS

    git log --oneline 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git log --oneline 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git diff --stat 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
    git log --grep "Unit: .* complete" 7545373bbd7dd6fc828e34054df62da819dec939..HEAD
