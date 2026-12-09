# Qwen4-35B hVQ max-speed handoff

Goal: load the completed split hVQ release in the engine and run it with the
RTX 4070 SUPER gpu-unlock path at full rate.

Status 2026-12-09: the split release loads and runs at 128K and 256K
context. The Gemma hVQ placement lesson is applied: a bounded expert cache
keeps the routed GVQ1 blobs and books on the card. MTP draft 2 on the
embedded nextn block adds about 22% decode. Measured: 32K 703.33 prefill /
58.68 decode with MTP 2, 128K 572.21 / 50.11. Without MTP: 719.55 / 48.18
and 583.64 / 41.16. The all-host lane is 305.93 / 27.07 and 305.25 / 26.39.
The unlock is active and is what doubles the tile's FMLA16/FMLA32 rate.

Long-context command (budget chosen to fit the session graph):

```
DS4_QWEN4_HVQ_MMA=1 DS4_QWEN_VISION=0 \
DS4_QWEN4_KV=q8_0 DS4_QWEN4_INDEX_KV=q8_0 \
DS4_QWEN4_HVQ_EXPERT_MIB=4500 DS4_QWEN4_HVQ_DENSE=1 \
./ds4 --cuda -m /app/qwen4-hvq-artifact/full/release -c 131072 --mtp-draft 2 ...
```

Use 5,300 MiB at 32K and 4,500 MiB at 128K with MTP 2; 256K needs about
3,000 MiB and has not been re-measured with MTP. The q8_0 KV and index
caches are what make 256K fit the 12 GiB card; the default F32 estimate is
12.69 GiB at 256K and is refused. `DS4_QWEN_VISION=0` keeps the 0.84 GiB
mmproj tower out of a text-only run. `DS4_QWEN4_HVQ_EXPERTS=0` restores the
all-host lane.

Workspace: `/data/ds4-qwen4-hvq-max`
Branch: `qwen4-hvq-max`, base `1bb0e113` plus the uncommitted loader and tile
work. Do not touch `/data/ds4-dfm-rs`: it is checked out on `qwen4-pr` with
the operator's in-flight edits (`ds4.c`, `crates/ds4-cli/src/lib.rs`).

## Release under test

Root: `/app/qwen4-hvq-artifact/full/release` (11 GB visible; 52.651 GB with
the PLE table and vision tower).

| role | file | bytes | tensors |
| --- | --- | --- | --- |
| trunk | `Qwen4-35B-A3B-vq8k8192-q4k-mtpnative.gguf` | 9,475,952,896 | 31,560 |
| embedding | `...-embedding.gguf` | 540,350,848 | 1 (`token_embd.weight`) |
| mtp | `...-mtp.gguf` | 235,606,144 | 797 (block 40, 2 books) |
| PLE | `ple/ple-bf16-0000{1..4}-of-00004.bin` | 4 x 10,240,262,144 | manifest `ple/ple-manifest.json` |
| vision | `mmproj-BF16.gguf` | 899,282,976 | optional |

`release.json`: architecture `qwen4exp`, format `qwen4-35b-a3b-hvq`, version 3,
parts trunk/embedding/mtp, mtp `required: false`, `resident-when-enabled`.
`files.json` lists the three GGUF parts with their SHA-256 and byte counts.

Measured from the files:

- trunk `qwen4exp.block_count` = 40, `qwen4exp.codebooks` = 80 entries
  (layers 0..39, gate_up + down).
- mtp `qwen4exp.block_count` = 40 (its own file), `qwen4exp.codebooks` = 2
  entries (layer 40), ids 0 and 1.
- The mtp codebook ids collide with the trunk's ids 0/1. A merged single GGUF
  would have to renumber the mtp books and patch every layer-40 GVQ1 header's
  book id. Per-part maps are why the release is split; do not merge.

## What works

Build: `make cuda-generic -j$(nproc)` produces `./ds4`, `./ds4-server`,
`./ds4-bench`, `./ds4-eval`.

```
cd /data/ds4-qwen4-hvq-max
R=/app/qwen4-hvq-artifact/full/release
./ds4 --identify -m "$R"
# identify path=... name=Qwen4-35B-A3B-hVQ family=25 variant=30
#   arch=qwen4exp n_layer=40 n_embd=2048 n_vocab=248320 split_count=3
#   n_kv=102 n_tensors=32358 alignment=128
./ds4 --validate -m "$R"
# ok
./ds4 --cuda -m "$R" --nothink -p "Count from one to ten." -n 32 --temp 0
# 1 2 3 4 5 6 7 8 9 10
```

One-token and short-chat runs also work; the 8-token continuation is identical
under `DS4_QWEN4_HVQ_MMA=0`, `1` and `2` on the same prompt.

Measured with `ds4-bench`, exact tile, q8_0 KV/index, vision off, dense
skeleton on device:

| ctx | expert cache | prefill tok/s | decode tok/s | first token | KV cache |
| --- | --- | --- | --- | --- | --- |
| 32768 | 5,300 MiB | 719.55 | 48.18 | 0.0255 s | 480 MB |
| 32768 + MTP 2 | 5,300 MiB | 703.33 | 58.68 | 0.0414 s | 480 MB |
| 131072 | 4,500 MiB | 583.64 | 41.16 | 0.0246 s | 1.60 GiB |
| 131072 + MTP 2 | 4,500 MiB | 572.21 | 50.11 | 0.0455 s | 1.60 GiB |
| 262144 | 3,000 MiB | pending | pending | | 3.14 GiB |

All-host reference, same kernels without the expert cache:

| ctx | prefill tok/s | decode tok/s | first token | KV cache |
| --- | --- | --- | --- | --- |
| 32768 | 305.93 | 27.07 | 0.0383 s | 480 MB |
| 131072 | 305.25 | 26.39 | 0.0383 s | 1.60 GiB |
| 262144 | 301.85 | 19.44 before the decode-kernel unit | 0.0527 s | 3.14 GiB |

Commands:

```
DS4_QWEN4_HVQ_MMA=1 DS4_QWEN_VISION=0 DS4_QWEN4_KV=q8_0 \
DS4_QWEN4_INDEX_KV=q8_0 ./ds4-bench -m "$R" --cuda \
  --prompt-file /tmp/bench140k.txt --ctx-start 131072 --ctx-max 131072 \
  --ctx-alloc 139264 --gen-tokens 16
```

The tile engages for prefill (`gate/up n_tokens >= 16`, `down assignments >=
128`); decode is below both gates, so its speed is the row kernels and is not
affected by the tile mode. The unlock doubles the BF16 FMLA rate the tile
uses; the row kernels use scalar FFMA and do not benefit.

## What changed to make it load

1. `crates/ds4-core/src/qwen4_35b/release.rs` (new): reads `release.json`,
   selects trunk/embedding/mtp by role, checks each part's GGUF identity
   (`qwen4exp.variant`, `format_version`, `recipe_id`, `part_role`,
   `source_revision`, `block_count` 40, tensor count) and `files.json` sizes
   and hashes, and builds one combined `TensorInventory`. Part order is trunk,
   mtp, embedding; the trunk is shard 0 because native reads model metadata
   from the first shard. Tensor offsets are biased by each part's page-aligned
   base. The nextn part is required: the engine binds layer 40
   unconditionally and the combined catalog is exactly the 41-block bind list.
   Full file SHA-256 is not re-hashed at load (only sizes and identity); the
   structural container checks below read the headers.

2. `crates/ds4-core/src/qwen4_35b/container.rs` (new): the GGUF type table has
   no entry for the GVQ1/GVBC fourcc types, so the generic reader left
   `bytes = 0`. This validator fills the spans from the GVQ1 header (128-byte
   header, canonical offsets at 32/40/48/56, gains at 128, 12-bit row stream,
   13th-bit plane at `align(main_end)`), sizes GVBC as `8 * k` bytes, checks
   the part is one contiguous payload, checks row gains are positive and
   finite, and verifies each matrix's codebook digest against the linked book.
   It is called from `tensors.rs` `parse_one` in the `claims_hvq` branch.

3. Combined inventory path: `identify_gguf`, `TensorInventory::open`,
   `open_input_assets`, `chat_template`, `ple::resolve`, `qwen4_vision::discover`
   and `validate_gguf` now recognize the release directory. The PLE manifest
   and mmproj are resolved from the release root itself, not its parent.
   `Model::open` already selects `ShardMapping::Named` for a directory, so
   native maps the three shards into one reserved virtual range with
   `MAP_FIXED`; no weight is copied and every tensor resolves as
   `model->map + abs_offset`.

4. `ds4.c` `weights_bind_qwen4_hvq`: the plan holds raw device-visible
   pointers into the host map, and the engine's whole-map registration runs
   after `weights_bind`. Per-range registration page-rounds each tensor over
   its neighbour, so the first matrix straddles the book's registration and
   the cold copy fails with `invalid argument`. The binder now calls
   `ds4_gpu_set_model_map(m->map, m->size)` before
   `ds4_gpu_qwen4_hvq_plan`; the later `set_model_map_range` sees the same map
   and returns without repeating the registration. This pins the 9.55 GiB
   map and makes the plan resolvable; the dense promotion below then moves
   the every-token skeleton to the card.

5. `crates/ds4-core/src/tensors.rs` and `metadata.rs`: the hVQ metadata check
   follows the part's own `block_count` (80 books for a 40-block split trunk,
   82 for an embedded 41-block trunk), the rope section length is read rather
   than pinned to four, and the GLM VQ validator no longer claims Qwen4's
   GVQ1/GVBC tensors.

6. The tile work from the previous session is in `cuda/qwen4_hvq.cuh`:
   `Q4HVQ_MMA_BK = 32`, `Q4HVQ_MMA_TILES = 4` (four 16-token tiles per CTA,
   one weight decode reused across them), mode 1 exact
   `w = bf16(gain * codeword)`, mode 2 epilogue gain, 94,208 B shared memory.
   `DS4_QWEN4_HVQ_MMA` selects 0/1/2; unset or 0 keeps the row kernels.

7. Dense promotion: `weights_promote_qwen4_hvq_dense` in `ds4.c` merges the
   non-expert tensors into contiguous spans (two on the split release: the
   trunk skeleton, and the mtp skeleton plus token table) and calls
   `ds4_gpu_qwen4_hvq_promote_dense` in `cuda/qwen4_hvq.cuh`, which copies
   each span to a device buffer and publishes a device range over the host
   map. 3.22 GiB moves to the card; the 6.32 GiB of experts stay mapped.
   `DS4_QWEN4_HVQ_DENSE=0` disables it; the default cap is 4 GiB
   (`DS4_QWEN4_HVQ_DENSE_MAX_MIB`). This is what raised decode from 5.56 to
   about 20 tok/s.

8. `DS4_QWEN_VISION=0` in `Model::open` keeps the 0.84 GiB Qwen4 mmproj tower
   out of a text-only run. It is not needed for text and 128K/256K needs the
   VRAM.

9. Decode GEMV (`cuda/qwen4_hvq.cuh`): one warp per output row with a shuffle
   reduction, the layer's 64 KiB book staged in shared memory once per CTA,
   the row's 12-bit index block loaded as three coalesced words per lane, a
   bf16 x stage reused across rows, and two E4M3 codewords per hardware
   conversion. This took the all-host lane from 20.33 to 27.07 tok/s at 32K.

10. Device expert cache: `ds4_gpu_qwen4_hvq_plan` copies the GVQ1 blobs and
    books to one device buffer up to `DS4_QWEN4_HVQ_EXPERT_MIB` and points the
    plan at the copies. The dense trunk stays on the card; the nextn block and
    token table return to the host map (`qwen4_hvq_dense_tail`). 5,300 MiB
    fits 32K, 4,500 MiB fits 128K, about 3,000 MiB fits 256K. This is the
    Gemma hVQ lesson and the biggest decode gain: 32K 719.55 / 48.18, 128K
    583.64 / 41.16.

## Decode placement

The all-host lane plateaus at 27 tok/s because the GVQ1 decode needs a
per-weight E4M3 conversion, row gain and bf16 round. The GLM VQ decode kernel
measured the same 26.98, and a per-layer staging copy of the eight selected
experts measured 26.41: that copy moved the same 5.1 MB per layer the kernel
would have read, so it did not reduce per-token traffic.

The persistent device cache is different. It keeps 70-82% of the expert set
resident across tokens, so the tile and row kernels read most expert weights
from VRAM. The remaining host-mapped fraction and the conversion arithmetic
still bound the rate; a dynamic cache with eviction (the Gemma 4 GiB pool
shape) or a release that fits entirely would add more. The Q4_K model's
70 tok/s uses int8 DP4A and per-block scales, a different arithmetic; it
cannot hold 256K on the 12 GiB card.

## Remaining work

1. Quality gate for mode 2. Mode 2 is a named deviation (gain applied to the
   f32 dot product instead of to each codeword). The short-prompt greedy
   outputs match modes 0 and 1, but frontier logits, NLL and KL against mode 0
   or the checkpoint are not measured. Mode 1 is the safe default until then.

2. Optional full verification. `release.rs` checks sizes, part identity and
   container structure but does not re-hash the 10.25 GB of part bytes at
   load. A `DS4_QWEN4_RELEASE_VERIFY=1` pass over `files.json` would make a
   corrupted index stream fail before the kernels read it.

3. Tests. Unit tests cover the release roles/paths and the container span
   helper; `crates/ds4-core/tests/qwen4_hvq.rs` covers 40 vs 41 blocks. A
   real-release integration test gated on `QWEN4_HVQ_RELEASE=<dir>` would
   exercise identify, inventory and bind without a GPU.

4. A faster decode dot-product path, if the Q4_K speed is the priority:
   FP8/INT8 tensor cores or a different quantization. Measure frontier logits
   against the current mode 1 before changing the arithmetic.

## Traps

- Do not merge the parts: mtp codebook ids 0/1 collide with the trunk and the
  GVQ1 headers carry the ids.
- The combined inventory must be built before `pack_bind_plan`; the bind map
  indices are positions in that combined table, and native's tensor table is
  the same table.
- `bind_names` and `layouts` assume the embedded 41-block form; the split
  release supplies layer 40 from the mtp part, so the catalog is unchanged.
  An artifact without mtp is refused by the release reader, not silently
  loaded with a missing layer.
- The GLM VQ inventory fallback must not claim qwen4exp again.
- The rope sections are three, not four; the sum must be n_rot/2 = 32.
- The PLE sidecar is 40.96 GB and is named by
  `qwen4exp.ple.sidecar_manifest` relative to the release directory; do not
  move parts.
- The card is 12 GiB; the 3,072 MiB expert pool is disabled for hVQ
  (`DS4_QWEN4_MOE_CACHE_MIB` is ignored for the hVQ variant). The plan keeps
  the experts in the host map.
- qwen4-pr is in flight in `/data/ds4-dfm-rs`; do not touch it.
- The unlock is per boot: verify `dmesg | grep 'gpu_unlock: unlocked'` before
  crediting any tensor number.

## Uncommitted files

```
CHANGELOG.md
crates/ds4-core/src/chat_template.rs
crates/ds4-core/src/identify.rs
crates/ds4-core/src/lib.rs
crates/ds4-core/src/ple.rs
crates/ds4-core/src/qwen4_35b.rs
crates/ds4-core/src/qwen4_35b/container.rs   (new)
crates/ds4-core/src/qwen4_35b/release.rs     (new)
crates/ds4-core/src/qwen4_35b/metadata.rs
crates/ds4-core/src/qwen4_vision.rs
crates/ds4-core/src/tensors.rs
crates/ds4-core/src/validate.rs
crates/ds4-core/tests/qwen4_hvq.rs
cuda/qwen4_hvq.cuh
docs/models/qwen4-35b.md
ds4.c
qwen4-hvq-max-handoff.md
```

First action for the next agent: read this file, run the one-token command to
confirm the frontier, then attack remaining work 1 (decode) with the staged
copy path. Mode 1 is the default recommendation for prefill until mode 2 has a
logits gate.
