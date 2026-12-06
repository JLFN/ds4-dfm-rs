# Qwen4-35B-A3B Mixed-Quant SSD-PLE: a deploy lane for Linux aarch64 and CUDA sm_121

This folder runs the Qwen4-35B-A3B `MQ-Q4K-SSD-PLE-BF16` artifact on an NVIDIA
DGX Spark (GB10) under Linux aarch64: 128K context, q8_0 K/V rows, and every
routed expert resident. The weights stay where the repository already puts
them, in `MQ-Q4K-SSD-PLE-BF16/`; this folder carries only what is needed to
serve them.

This is a platform-specific bundle: Linux aarch64 only (not x86-64), and the
engine inside is not a generic CUDA build. `bin/ds4-server` is compiled for
CUDA compute capability **12.1** with sm_121a cubins. It will not run on a
GeForce Ada card, Ampere, or Hopper. Use the sibling
`deploy-linux-x86_64-sm89/` on a 12 GiB GeForce card, or build the engine for
another target.

    Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF/     the model repository
      MQ-Q4K-SSD-PLE-BF16/
        Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf  20.52 GiB, 911 tensors
        ple/                                    40.96 GB, 4 shards + manifest
        main-artifact-manifest.json
        verify-main-gguf.json
      deploy-linux-aarch64-sm121/
        start.sh                                the launcher
        bin/ds4-server                          the engine binary, sm_121a
        SHA256SUMS, README.md

The launcher resolves the release from `../MQ-Q4K-SSD-PLE-BF16` and accepts
`ART` either for that variant directory or for the repository root holding it.

## Requirements

Verified on the reference host, the DGX Spark this build came from.

| Item | Requirement | Verified here |
|---|---|---|
| Host | NVIDIA DGX Spark (GB10), Linux aarch64; the binary is arm64 only | gx10-e1d2, aarch64 |
| GPU | compute capability **12.1 only** for the bundled binary | GB10, sm_121 |
| Driver | >= 580 for the CUDA 13.x runtime | 580.178.04 |
| CUDA runtime | CUDA 13.x libraries on the loader path | CUDA 13.0.88 |
| Memory | 121 GiB unified; the lane plans 17.3 GiB of resident experts, 2 GiB PLE cache and a 22 GiB 128K bank | 121.6 GiB |
| Disk | 63 GB for the repository, 40.96 GB of it the PLE sidecar; NVMe | NVMe |
| Python | 3.8 or newer for `status`, `chat` and `plan` | 3.12 |

The binary is dynamically linked against the CUDA runtime libraries.
`bin/ds4-server` embeds only sm_121a cubins; `start.sh check` prints the card's
compute capability and `start` refuses anything that is not 12.1.

## Quick start

Run from the repository root, the directory that holds `MQ-Q4K-SSD-PLE-BF16/`:

    ./deploy-linux-aarch64-sm121/start.sh check
    ./deploy-linux-aarch64-sm121/start.sh start     # 128K, q8_0 rows, port 8121
    ./deploy-linux-aarch64-sm121/start.sh status
    ./deploy-linux-aarch64-sm121/start.sh chat "Say ready."

Boot takes about 28 s: the engine prewarms 512 tokens and, on the first start,
fills the expert pool from the backbone.

## The shape

| Knob | Value | Why |
|---|---|---|
| `CTX` | 131072 | measured; the checkpoint's native window, 1,048,576, also admits here (quote 45.6 GiB of 89.6 GiB available) but is not measured |
| `KV` | q8_0 | 34 bytes per 32 values |
| `PREFILL` | auto | 2048-row chunks below 32K context and 1024 above, then a 2048/1024/512/256 fit ladder at the bank allocation; 1,162 tok/s at 3K on the 2048 rung against 1,100 at 1024, and set a number to pin one rung |
| `MOE_CACHE_MIB` | 17280 | all 10,240 expert slots of blocks 0-39, so decode never streams an expert |
| `PLE_CACHE_MIB` | 2048 | the largest cache this build admits; the 40.96 GB table still pages from NVMe |
| `PLE` | BF16 | set to `FP8` to serve the 20.48 GB `E4M3FN` sidecar at `../PLE-FP8`; on this host the whole table fits in the unified pool (`PLE_CACHE_MIB` above its page count) |
| `THREADS` | 20 | the Spark's cores |
| `PORT` | 8121 | |

Measured through this launcher, greedy, each run carrying a fresh prefix so no
run can reuse another's cache:

| Prompt | Run | TTFT | Prefill | Decode |
|---|---|---|---|---|
| 2,989 tok | 1 | 2,616 ms | 1,162.1 tok/s | 31.7 tok/s |
| 2,989 tok | 2 | 2,614 ms | 1,160.7 tok/s | 32.2 tok/s |
| 32,949 tok | 1 | 42,476 ms | 778.7 tok/s | 20.9 tok/s |
| 32,949 tok | 2 | 32,065 ms | 1,029.8 tok/s | 29.8 tok/s |

The first 32K row is the cold one: the PLE pages for 33K tokens are read from
NVMe the first time. Prefill then holds about 1,030 tok/s at 32K.

The launcher now defaults to MTP on; the rows below ran with PLE_DIR pointing
at the FP8 sidecar, while the plain default stays on the artifact's BF16 ple/
directory. On the same 3,383-token prompt with 64 generated tokens: 1,736 / 1,787 tok/s prefill
and 44.3 / 45.8 tok/s decode. A follow-up turn that resends the reply resumes
at the newest native checkpoint under the shared prefix: 0.17 s against 15.01 s
cold on a 12,029-token conversation, `cached 12,029`, with a fact from the
start of the prompt still answered. A byte-identical resend resumes at the
last checkpoint under the prompt (8,192 rows in the 12K probe).

The pool line in the log is the evidence that everything is resident:

    ds4: Qwen4 expert cache: 10240 slots (global LRU), 17280 MiB, slice 576 KiB

10,240 slots is 40 blocks x 256 experts at 1.6875 MiB each, so block 0 through
39 are all in device memory and a decode token takes no expert miss. Decode
still runs about 32 tok/s here against about 45 tok/s on a 12 GiB RTX 4070
SUPER with the same prompt: at width 1 the step is launch- and latency-bound,
and the GeForce's higher SM clocks win, while the Spark wins prefill (1,160
against 930 at 3K) because its bandwidth carries the expert reads better.

## What is qualified and what is not

Serving text is qualified: chat completions, streaming deltas, prefix reuse
within a session (the bank lane resumes at a native checkpoint when the
launcher passes `--prefix-reuse partial`), and the rows above.

Not qualified on this artifact, and therefore not offered by this launcher:
tools and reasoning-effort controls, vision, video, audio, and more than one
concurrent request. MTP runs on the bank lane; block 40's experts stay outside
the pool, so a draft step reads them from the mmap.

A greedy answer is stable across runs inside one server process; across
freshly started servers this prompt has produced paraphrases with the same
meaning, so do not gate on a token hash across processes.

## The PLE sidecar

The 40.96 GB table is why this artifact is split. Each block reads the rows its
tokens route to, 128 BF16 values (256 bytes) per token, through a host-pinned
cache with chunk lookahead. Keep `MQ-Q4K-SSD-PLE-BF16/` on NVMe: the cold 32K
row above is that read, and a slow disk moves the bottleneck off the GPU.

The cache is capped at 2,048 MiB by the engine (512, 1024 and 2048 are the
accepted values). With 121 GiB of unified memory the Spark could hold the whole
table, which is the obvious next step for this lane; it needs a larger cache
path in the engine, not a launcher setting.


## MTP

The embedded nextn drafter is on by default (`MTP=off` disables it). The bank
lane drafts one token and the two-row verify routes both rows through the
expert pool, so a verify costs one pass instead of a resident-map re-read.
`MTP_DRAFT` sets the draft count, and `MOE_CACHE_MIB` is capped lower while
MTP is on because the admission quote reserves the drafter's state.

Measured on the 2,989-token prompt: 30.8 and 32.3 tok/s decode without MTP and 42.0 and 45.6 with it, at the 17,280 MiB resident pool. `MTP=off` restores the plain
decode path.

## Troubleshooting

- `no pool admits ctx=...` means another process holds memory. Check
  `free -g` and `nvidia-smi`, then stop the other model server.
- Slow first token with fast decode means the PLE sidecar is on a slow disk.
- `compute capability 8.9` warning on start means this is the wrong bundle:
  use `deploy-linux-x86_64-sm89/`.
