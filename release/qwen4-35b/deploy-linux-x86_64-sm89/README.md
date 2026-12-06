# Qwen4-35B-A3B Mixed-Quant SSD-PLE: a deploy lane for Linux x86-64 and CUDA sm_89

This folder runs the Qwen4-35B-A3B `MQ-Q4K-SSD-PLE-BF16` artifact on one 12 GiB
NVIDIA card under Linux x86-64 (x64/amd64): 128K context, q8_0 K/V rows, and
the predictive latent embedding read from the SSD. The weights stay where the
repository already puts them, in `MQ-Q4K-SSD-PLE-BF16/`; this folder carries
only what is needed to serve them.

This is a platform-specific bundle: Linux x86-64 only (not aarch64, not the
Spark), and the engine inside is not a generic CUDA build. `bin/ds4-server` is
compiled for CUDA compute capability **8.9 only** (Ada: RTX 4070/4080/4090 and
their SUPER and laptop variants). It will not run on Ampere sm_86, Hopper
sm_90 or a DGX Spark's sm_121. Use the sibling
`deploy-linux-aarch64-sm121/` on a Spark, or build the engine from source with
the matching architecture.

    Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF/     the model repository
      MQ-Q4K-SSD-PLE-BF16/
        Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf  20.52 GiB, 911 tensors
        ple/                                    40.96 GB, 4 shards + manifest
          ple-manifest.json
          ple-bf16-0000{1..4}-of-00004.bin
        main-artifact-manifest.json
        SHA256SUMS.main
        verify-main-gguf.json
      deploy-linux-x86_64-sm89/
        start.sh                                the launcher
        bin/ds4-server                          the engine binary, sm_89
        SHA256SUMS                              digests of the binary, launcher and this file
        README.md                               this file

The launcher resolves the release from `../MQ-Q4K-SSD-PLE-BF16` (the repository
layout) and accepts `ART` either for that variant directory or for the
repository root holding it. No path needs editing for the layout above.

Download the repository, keeping the layout, then run the launcher in place.

## Requirements

Verified on the reference card, the host this build came from.

| Item | Requirement | Verified here |
|---|---|---|
| GPU | NVIDIA Ada, compute capability **8.9 only** for the bundled binary; 12 GiB or more for 128K | RTX 4070 SUPER, 12,282 MiB, sm_89 |
| Driver | >= 580 for the CUDA 13.x runtime | 610.43.03 |
| CUDA runtime | CUDA 13.x libraries on the loader path (libcudart.so.13, libcublas.so.13, libcublasLt.so.13) | CUDA 13.3, 13.3.20260623 |
| OS, CPU and libc | Linux x86-64 (x64/amd64) only, glibc >= 2.39 (the binary's highest symbol) | Debian 13, glibc 2.41 |
| RAM | 8 GiB of system RAM; the backbone is mmap-backed and read on demand | 64 GiB |
| Disk | 63 GB for the repository, of which 40.96 GB is the PLE sidecar; **NVMe strongly advised** | NVMe |
| Python | 3.8 or newer for `status`, `chat` and `plan` (JSON parsing only) | 3.13 |

The binary is dynamically linked against the CUDA runtime libraries, not a
bundled copy. If `ldd deploy-linux-x86_64-sm89/bin/ds4-server | grep "not found"`
prints anything, the CUDA 13.x runtime is not on the loader path; export
`LD_LIBRARY_PATH=/usr/local/cuda-13.3/targets/x86_64-linux/lib`.

`bin/ds4-server` embeds only sm_89 cubins. Check the target before running it
elsewhere with `cuobjdump -lelf deploy-linux-x86_64-sm89/bin/ds4-server | grep sm_`;
a build for another architecture lists its own `sm_XX.cubin` there.

## Quick start

Run from the repository root, the directory that holds `MQ-Q4K-SSD-PLE-BF16/`:

    ./deploy-linux-x86_64-sm89/start.sh check       # GPU, driver, libraries, parts, shape
    ./deploy-linux-x86_64-sm89/start.sh start       # 128K, q8_0 rows, port 8120
    ./deploy-linux-x86_64-sm89/start.sh status
    ./deploy-linux-x86_64-sm89/start.sh chat "Say ready."

Stopping is `./deploy-linux-x86_64-sm89/start.sh stop`. Logs are
`./deploy-linux-x86_64-sm89/start.sh logs 50`; the process runs in its own
session and survives the terminal.

## The shape

The default is the qualified 12 GiB lane:

| Knob | Value | Why |
|---|---|---|
| `CTX` | 131072 | the card's measured ceiling with this release; the checkpoint's own window is 1,048,576 |
| `KV` | q8_0 | 34 bytes per 32 values; BF16 rows would double the 128K cache and leave no room for the pool |
| `PREFILL` | auto | 2048-row chunks below 32K context and 1024 above, where 2048 needs about 0.8 GB more per bank than the card has left beside the checkpoint pool; set a number to pin one rung |
| `MOE_CACHE_MIB` | 3,072 with MTP on, 3,584 with it off | the launcher searches the largest pool the shape admits and pins it per card; the bank lane also reserves the 2 GiB checkpoint pool |
| `PLE_CACHE_MIB` | 512 | host-pinned cache of PLE rows; 7.5 prefill chunks of lookahead |
| `PLE` | BF16 | set to `FP8` to serve the 20.48 GB `E4M3FN` sidecar at `../PLE-FP8` instead of the 40.96 GB BF16 rows; `PLE_DIR` still wins when set |
| `PORT` | 8120 | |

Measured on the reference card through this launcher at ctx 131072, chunk
1024, a 3.4K-token prompt with 64 generated tokens, greedy, first request on a
fresh server, at the 4,608 MiB pool with `PREFIX_REUSE=off` and
`MOE_CACHE_MIB=4608` (9,946 MiB of 12,282 in use):

| MTP | TTFT | Prefill | Decode |
|---|---|---|---|
| off | 3,079 ms | 1,166 tok/s | 45.2-49.9 tok/s |
| on | 3,049-3,076 ms | 1,105-1,161 tok/s | 70.3-72.4 tok/s |

The launcher's default lands at 2,560 MiB with MTP on, because partial reuse
reserves a 2 GiB checkpoint pool of 32 slots. A follow-up turn that resends
the reply then resumes at the newest checkpoint under the shared prefix:
0.32 s against 9.90 s cold on a 12,029-token conversation, `cached 12,029`,
with a fact from the start of the prompt still answered. A byte-identical
resend resumes at the last checkpoint under the prompt, 8,192 rows in that
probe: 3.17 s. With MTP off the plan runs the serial lane, which resumes in
place, keeps its 3,584 MiB pool, and omits the flag. With prefix reuse off
the 4,608 MiB pool trades that checkpoint for decode throughput; a repeated
turn that still fits the live bank resumes it, a longer one re-prefills.

The first request against a fresh server is the slower one because the expert
pool starts empty and fills from the backbone mmap. The pool is one global LRU
across the 41 blocks, not a partition per layer, and it is what bounds decode:
a miss streams that expert from the backbone mmap.

## What is qualified and what is not

Serving text is qualified: chat completions, streaming deltas, prefix reuse
within a session (the serial lane resumes in place; the bank lane resumes at a
native checkpoint when the launcher passes `--prefix-reuse partial`), and the
shapes in the table above.

Not qualified on this artifact, and therefore not offered by this launcher:

- **Tools and reasoning-effort controls.** The server frames what it samples;
  the tool loop and the effort fields are not qualified for this family.
- **Vision, video and audio.** The artifact is text-only.
- **More than one concurrent request.** The family serves the serial lane.

A greedy answer is stable across runs inside one server process; across
freshly started servers this prompt has produced paraphrases with the same
meaning, which is an open item, so do not gate on a token hash across
processes.

## The PLE sidecar

The 40.96 GB table is the reason this artifact is split. It is not a weight
that can be re-read per token: each block reads the rows its tokens route to,
128 BF16 values (256 bytes) per token per sidecar walk, and the host keeps a
512 MiB pinned cache with a chunk of lookahead. Two consequences:

- Put `MQ-Q4K-SSD-PLE-BF16/` on NVMe. On a spinning disk or a network mount the
  PLE read becomes the bottleneck before the GPU does.
- `PLE_CACHE_MIB` trades RAM for hit rate. 512 MiB is the measured default;
  1024 or 2048 MiB help long prompts on a host with spare RAM.


## MTP

The embedded nextn drafter is on by default (`MTP=off` disables it). The bank
lane drafts one token and the two-row verify routes both rows through the
expert pool, so a verify costs one pass instead of a resident-map re-read.
`MTP_DRAFT` sets the draft count. `MOE_CACHE_MIB` is capped lower while MTP is
on because the admission quote reserves the drafter's state and, on the bank
lane, the 2 GiB checkpoint pool that partial reuse needs. The table above
measures both modes at the 4,608 MiB speed shape; `MTP=off` restores the plain
decode path.

## Speed mode

`PREFIX_REUSE=off MOE_CACHE_MIB=4608 ./start.sh start` funds the largest pool
the 128K quote admits and uses 9,946 of 12,282 MiB. Measured: 1,105 tok/s
prefill and 71 tok/s decode on a 3,383-token prompt, 67 tok/s at 16.8K. The
trade is that a repeated long turn re-prefills instead of resuming.

## Vision

`VISION=1 ./start.sh start` loads `mmproj-BF16.gguf` from the repository root.
The 0.84 GiB tower and the 2 GiB partial-reuse checkpoint pool do not fit the
128K one-bank quote together, so vision keeps the 2560 MiB pool and drops
partial reuse. Measured with the 256-patch test image (95 prompt tokens):
471 ms TTFT, 212 tok/s prefill, 47 tok/s decode. The text lane keeps its
pre-vision decode (51-54 short, 58-60 long).

## Troubleshooting

- `no pool admits ctx=...` means the card is busy or the shape is too large.
  Check `nvidia-smi`; stop other model servers, lower `CTX`, or set
  `MOE_CACHE_MIB` to a value the card takes.
- `first request refused` after the server started means the pool passed the
  admission quote but the 128K session graph did not fit. The launcher caps the
  pool at 3584 MiB for that reason; lower `MOE_CACHE_MIB` rather than raising it.
- Slow first token with fast decode means the PLE sidecar is on a slow disk.
- `compute capability 12.1` warning on start means this is the wrong bundle:
  use `deploy-linux-aarch64-sm121/`.
