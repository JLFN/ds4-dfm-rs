# Qwen4-35B phase 5e: tensor-core QSA, shared expert pool, and the Gemma-4 comparison

Recorded 2026-12-05 on the RTX 4070 SUPER, artifact
MQ-Q4K-SSD-PLE-BF16 (20.52 GiB, 40 trunk blocks + blk.40 nextn),
context 8,192 or 131,072, q8_0 K/V, floor 1 GiB.

## What Gemma-4 does, and why its numbers do not transfer

The fork branch `Gemma4-Hvq-Improvement` (PR #171, head `c8dde346`) gets
~102 tok/s decode at 2K and 1,271-1,898 tok/s prefill on this card. Two
properties explain it:

- Its artifact is 5.73 GB of trunk (`gemma4-hvq8-trunk.gguf`), so every
  expert is device-resident. Its decode uploads no expert at all.
- Its decode-graph lane requires exactly that. Commit 5b50e51b: "The
  capture requires every layer's persistent MoE table bound... The expert
  cache lane admits a pool that holds the whole set once, at open."

Qwen4's artifact is 20.52 GiB: 17.30 GiB of routed experts are host-cold
(`model units base: 84 units, covered 20.52 GiB, promote 3.22 GiB, cold
17.30 GiB`). At 12 GiB no pool can hold the whole set, so the Gemma-4
capture predicate is false for this family on this card. The comparable
target is llama.cpp b12992 on the same artifact and prompt: 65.82 tok/s
decode and 775.9 tok/s prefill (its own slot timings, 2,973-token prompt).

## llama.cpp on the identical prompt

llama.cpp b12992, 128K, q8_0 K/V, `-cmoe --moe-cache-mib 4096`,
`-ot per_layer_token_embd=CPU`:

| run | prefill tok/s | decode tok/s |
|---|---|---|
| 1 (cold) | 775.9 | 49.9 |
| 2 | 60.8 (4-token append) | 64.8 |
| 3 | 75.3 (4-token append) | 65.8 |

ds4, same prompt, 128K, chunk 256, pool 3584: 554.8-570.1 prefill,
46.3-46.8 decode. The generated text was identical (sha `fb8c1f2ddd97`)
in the first comparison.

## Where a ds4 token goes (probe, `DS4_QWEN4_CACHE_PROBE=1`)

Per decode token at the 128K shape, pool 3584, 53-118 expert misses:

| part | ms/token |
|---|---|
| id readback (waits for every earlier kernel) | 10.9-12.2 |
| cache fills (blocking `cudaMemcpy`) | 4.7-10.1 |
| rest (kernels after the last route, logits) | ~5 |

The fills run at ~18.7 GB/s (pinned model map), so the copy itself is at
the link rate; the readback window is host waiting for the layer's
kernels, which is the 1,014-launch structure PR #171 captures for Gemma-4.
On x86 that capture is worth nothing (PR #171's 4070 row: 102.19 captured
against 102.62 direct), and for Qwen4 it cannot cover the cache lane at
all.

## Pool: one LRU across the layers

llama.cpp's `moe_cache_lru` keeps one `key_of` and one list pair over
`n_slots` for all layers (src/llama-moe-cache.cpp:26-52, :540-556); the
per-layer `slot_map` is only an index. ds4 partitioned the pool per layer.
Same 3583 MiB, same prompt, three greedy requests:

| design | slots | hit | decode tok/s |
|---|---|---|---|
| per-layer | 53 x 40 | 76.6% | 46.4 |
| global LRU | 2123 | 78.2% | 46.3 |

The hit rate rises 1.6 points and the time does not move: at this pool
size the misses are the same working set. It is kept because it is the
design that scales with the pool (5e.3), not because it won time now.

## Tensor-core QSA score tile (opt-in)

`cuda/qwen4_qsa_mma.cuh` computes a 16-slot x 8-head tile per warp with
one `mma.m16n8k16` per 16 K values: A is the row's 16 selected keys
staged as f16 in shared, B is the 8 query heads of the KV head in
registers, D is the 16x8 score tile, written to the same
`[row][16][selected_cap]` layout. The scalar gqa8 kernel launched one
block per (slot, KV head, row) and each of eight warps re-decoded the same
q8_0 key: 16.8M blocks on the 2.8K prompt.

Gate: `DS4_QWEN4_QSA_MMA=1` enables; `=2` also runs the scalar kernel on
the same inputs and prints the largest disagreement.

| shape | scalar prefill | MMA prefill | scores max abs diff |
|---|---|---|---|
| ctx 8192, chunk 4096, pool 2560 | 1,183 / 1,177 / 1,165 | 1,302 / 1,324 / 1,280 | 2.4e-3 - 3.4e-3 |
| ctx 131072, chunk 256, pool 3584 | 545.9 cold | 570.1 cold | same |

The score scale is about 1 (q8 key dot times 1/16), so the f16 operand
rounding moves a score by at most 0.34%. Within one process the greedy
answer is stable: four identical requests at ctx 8192 gave one text
(sha `2e4fd21c4db0`) with the MMA lane on.

The 128K greedy answer hash is not a usable gate on this prompt: the same
build gives three different hashes across requests, and different builds
give different stable hashes (`fb8c`, `ccb4`, `e2c1`) with the MMA lane
off. The gate must be a fixed-seed sampled stream or teacher-forced NLL,
as the plan already records.

## Reproduce

    tools/qwen4_35b/probes/bench_serve.sh 3584
    DS4_QWEN4_QSA_MMA=1 tools/qwen4_35b/probes/bench_prefill_width.sh 4096
    DS4_QWEN4_QSA_MMA=2 ...   # prints "QSA MMA diff ... max= bad="
    nvcc -O2 -arch=sm_89 -o /tmp/probe_h2d_copy \
        tools/qwen4_35b/probes/probe_h2d_copy.cu

## Copy-rate probe (why the fills are not the lever)

`probe_h2d_copy.cu`, one 64 MiB warm window of the model map:

| source | GB/s |
|---|---|
| mmap pageable | 10.0 |
| the same bytes `cudaHostAlloc`ed | 20.9 |
| `cudaHostRegisterReadOnly` on the map window | 20.9 |
| pinned, 4.5 MiB copies | 24.0 |

The engine registers the whole 20.53 GiB map read-only at open
(`CUDA registered 20.53 GiB model mapping for device access`), so the
cache fills already move at the pinned rate; the measured 18.7 GB/s
matches. Faster copies are not available on this link.

## Prefill chunk at 128K

Prefill is expert-read bound: a chunk touches all 256 experts of every
layer (256 rows x 8 routes over 256 experts), 432 MiB per layer, so the
cost per token is inversely proportional to the chunk width. Two knobs
decide the width at 128K, both now in the launcher:

- The floor. `DS4_MEM_FLOOR_GB=1` is a host-RAM reserve charged to the
  device budget; on a discrete card it cost 0.7 GB of pool/bank. The
  launcher now passes 0, and the quote keeps the 256 MiB session
  headroom.
- The pool. `--check-config` admits more than a 128K session's lazy graph
  can take. 4096 MiB passes the quote but the first request is refused:
  "need 3.11 GiB + 256 MiB headroom, free 3.15 GiB". The launcher caps the
  128K search at 3584 MiB (`QWEN4_POOL_CAP`). 2048 rows with a 3072 MiB
  pool fails the same way.

Measured at ctx 131072, q8_0 K/V, pool 3584, three greedy requests each,
2,969-token prompt:

| chunk | prefill tok/s (cold / warm) | decode tok/s | answer |
|---|---|---|---|
| 256 | 548.3 / -- | 39.4-42.6 | fb8c |
| 512 | 771.6 / 670.8 | 42.4 / 47.2 | fb8c |
| 1024 | 950.7 / 873.1 | 42.6 / 47.0 | fb8c |

Launcher end to end at 128K: pool 3584, chunk 1024, 950.7 cold and 873
warm prefill, 47.0 decode, 9,451 MiB peak. The next width needs 0.42 GB
of session bank (2048 rows costs 4.37 GB against 3.95 available), which
is the 5e.2 tiling target.
