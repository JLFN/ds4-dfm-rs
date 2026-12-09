# Qwen4-35B-A3B (qwen4exp)

Status 2026-12-06: the family loads, validates and serves text on both
reference hosts. The converted artifact `Qwen4-35B-A3B-MQ-Q4K.gguf`
(22,041,303,840 bytes, sha256 `1de0ab3d...`, 911 tensors) passes
`--identify`, `--validate`, `--bind-names` (911/911), `--layout`
(911/911 with zero dim mismatches), the structural verifier and the
tokenizer check. On one 12 GiB RTX 4070 SUPER the text model serves from
a bounded device expert pool plus device-resident dense weights: at 4K
with a 6,144 MiB pool, 255 tokens take 6.94 s against 42.87 s on the
mapped lane (6.2x, byte-identical text, 93.2% hit). A q8_0 QSA KV
(`DS4_QWEN4_KV=q8_0`) lets the CLI load 128K with a 4,608 MiB pool at
9,619 MiB peak. The PLE sidecar is resolved from the shape, installed as
a validated host descriptor and priced in the server quote: with the
default 512 MiB cache the server admits 128K with a 3,072 MiB pool. The
index caches are still F32. The context contract is the artifact's native
1,048,576 tokens: `--check-config -c 1048576` accepts it and the quote
prices it. On this
card 128K is the admission ceiling, set by the q8_0 QSA K/V (about
10.6 KiB per token, 11.4 GB at 1M) beside the dense weights; it is not a
serving limit and no code caps context at 128K. The artifact also carries
the nextn predictor and native binds it; serving keeps MTP off until the
serial-lane draft gate passes.
Images are admitted on the batch lane when `--vision` binds the mmproj
tower (`mmproj-BF16.gguf`, or the official `mmproj-F16.gguf`): the request
expands the template's single `<|image_pad|>` into the 2x2-merged patch
count, exactly as Qwen4Exp does. Both towers now read the reference test
prompts correctly (see the open rows); video and audio remain deferred,
and this checkpoint has no audio tower.

## Release

| Item | Value |
| --- | --- |
| Source | `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` (Apache-2.0) |
| Artifact under test | Unsloth `Qwen4-35B-A3B-UD-IQ4_XS`, 2 shards, 911 tensors, sha256 `3e3c24a5...` |
| Variant | `Variant::Qwen4_35B = 29`, `ModelFamily::Qwen4 = 25`, oracle `qwen4` |
| Reference | llama.cpp `b12992`, `src/models/qwen4exp.cpp` |

`qwen4exp` also names Qwen3.8-Flash-Next (48 blocks, 512 experts, hidden
2560). The GGUF header separates them by `block_count` and `expert_count`;
Qwen3.8 stays `ModelFamily::Qwen4Exp` and keeps its files byte-clean.

## Geometry

40 trunk blocks plus one embedded nextn block (`blk.40.nextn`, which the
Unsloth GGUF counts as `block_count` 41), hidden 2048, 248,320 vocabulary,
16 query / 2 KV heads at 256, 256 experts top-8 at width 512, shared expert
512, full attention every 4th block (10 trunk + the nextn block), indexer
4 x 128 top-2048, hyper-connections 4 with low rank 256, linear key/value
heads 16/32 at 128, convolution 4, qk norm, rms/hc eps 1e-6, rope base 1e7,
partial rotary 0.25 with sections [11,11,10], native context 1,048,576.
The source index holds 1,466 tensors: 333 `model.visual.*` in the same
shards and no separate mmproj (there are zero audio/TTS/talker/speech
tensors).

## 12 GiB expert cache

`DS4_QWEN4_MOE_CACHE_MIB=N` sizes a per-layer device slot pool; the
routed experts stay host-cold in the map and the pool fills on a decode
miss. One slot is the gate, up and down Q4_K slice of one expert
(1.6875 MiB); 6,144 MiB is 91 slots per trunk layer, 4,096 MiB is 60.
The same knob makes the non-expert spans device-resident, which is
mandatory on a discrete card: the automatic eager pass is
integrated-only. `DS4_QWEN4_NO_RESIDENT_DENSE=1` keeps them mapped.
Decode only; a prefill width keeps the mapped path. The lane needs
`DS4_MEM_FLOOR_GB=1` and `DS4_SESSION_GRAPH_HEADROOM_MB=256` to admit
the 12 GiB shape.

`DS4_QWEN4_KV=q8_0` stores the main QSA K/V rows as GGUF Q8_0 blocks
(the llama.cpp `-ctk/-ctv` shape); the index caches stay F32. It cuts the
128K graph from 6.08 GiB to 2.41 GiB, which is what admits 128K. At 128K
the quote admits a 3,072 MiB pool; 32K admits the 6,144 MiB pool that the
4K serving row above uses. Numbers, the pool frontier and the numerical
gate are in
[the serving record](../../evidence/campaigns/2026-12/qwen4-35b-optimization-2026-12-06.md).

`DS4_QWEN4_INDEX_KV=q8_0` stores the raw and pooled index caches in the
same 34-byte blocks (128 values = 4 blocks = 136 B, against 512 B F32).
At 128K with chunk 1024 and MTP on it saves 646 MiB of graph and moves the
admission ladder from a 2,560 to a 3,072 MiB pool (1,820 expert slots
against 1,517). The x86 launcher defaults to q8_0 and spends the saving on
the pool; its vision lane, which drops partial reuse and adds the 0.84 GiB
tower, moves from its old 2,560 pin to 3,072. A 2K-64K frontier measured
decode 54.46 against 50.49 tok/s (paired +3.97, 26 of 32 points) with
prefill unchanged; the `/app` launcher's no-MTP ceiling moves from 3,584 to
5,120 MiB. Top-1 is unchanged at
2.7K and 9K tokens, KL is 1.6e-4 at 9K, and a 32K needle answers correctly
on both lanes; the greedy text can diverge at a near-tie after the answer.
F32 stays the engine default and is the rollback. Numbers are in
[the serving record](../../evidence/campaigns/2026-12/qwen4-35b-optimization-2026-12-06.md).

Partial prefix reuse resumes at the prompt's own last token, not one short of
it: the bank keeps a boundary checkpoint with logits at every request end, so
an identical resend prefills nothing and a growing turn prefills only its new
tokens. Other families keep the one-token-back cut their runtime needs for a
suffix row; the gate is `partial_cut_floor` in
crates/ds4-server/src/serve_cont.rs.

## Tensor contract

The 911 names are exactly `crates/ds4-core/src/qwen4_35b/bind.rs` and
`tests/fixtures/qwen4-35b/tensor-names.txt`:

- two hyper-connection mixers per block, with the down and inject halves
  merged into `hc_{attn,ffn}_down_inject` (reference
  `qwen4exp.cpp:258-264`);
- a linear block writes `attn_qkv_gate` (qkv + z gate), `ssm_conv1d`,
  `ssm_dt`, `ssm_a`, `ssm_beta_alpha`, `ssm_norm`, `ssm_out`
  (`qwen4exp.cpp:281-289`);
- a full block writes `attn_q/k/v/output`, `attn_q_norm/k_norm` and
  `indexer.q_proj/k_proj/q_norm/k_norm` (`qwen4exp.cpp:269-279`);
- routed experts are one `ffn_gate_exps`, one `ffn_up_exps` and one
  `ffn_down_exps` (no 3.8-style 128-column down tail; the expert width is
  exactly 512);
- PLE tensors live on `blk.1` only (`qwen4exp.cpp:292-298`);
- the nextn block is `blk.40.nextn.*` (`qwen4exp.cpp:320-334`).

Layout classes in `qwen4_35b/layout.rs`: matrices are IQ4_XS, Q8_0, Q6_K,
Q5_K, Q4_K or BF16; norms, scales and router biases are F32 or BF16.

## PLE sidecar

The ngram table is external. Row width 128 (2048 PLE values over 16 heads),
128 parts x 1,250,028 rows, 4 physical files x 32 parts, 4096-byte
alignment, 256-byte BF16 rows. 160,003,086 usable rows of 160,003,584
padded (498 padding rows); payload 40,960,917,504 bytes, padded file bytes
40,961,048,576. The 3.8 sidecar stays at 160/320 and keeps its exact
aggregate checks. `crates/ds4-core/src/ple.rs` selects the release by
row width and pins the 35B totals and checkpoint hash controls; the C
manifest parser accepts the same release. The native 128-row gather is
`ds4_qwen4_ple.h` and `cuda/qwen4_ple.{h,cu}`. Native applies the table
at `blk.1` in every forward path (chunked prefill, one-row decode,
two-row verify and the two-bank decode) through the bounded page cache;
the forward fails if the sidecar is absent. On the Rust side the shape's
`ple_row_dim` is the switch: it selects the release in `ple.rs`, installs
the host descriptor for native, adds the four sidecar files to the
server cache identity, and prices `DS4_QWEN_PLE_CACHE_MB` in the
admission quote. A short CLI run gathered 1,088 rows in 24 calls with 936
4 KiB reads, and a 128K server request answered correctly with a 512 MiB
cache.

## hVQ variant

The routed experts can ship as hVQ: one GVQ1 matrix per expert and projection
(`model.layers.N.experts.E.{gate,up,down}_proj`, GGUF type `GVQ8`) linked to
one E4M3 book per stack (`model.layers.N.experts.{gate_up,down}_proj.vq_codebook`,
type `GVBC`). Gate and up share the `gate_up` book because the checkpoint
stores them fused and the emitter partitions the fused stack at the expert's
midpoint. The skeleton keeps the published `blk.N.*` names, the architecture
stays `qwen4exp`, and the variant word separates the two artifacts:

| Key | Value |
| --- | --- |
| `qwen4exp.variant` | `qwen4-35b-a3b-hvq` |
| `qwen4exp.format_version` | 3 |
| `qwen4exp.recipe_id` | `qwen4-35b-a3b-hvq` |
| `qwen4exp.codebooks` | JSON map: book id to the book tensor name |

hVQ is the only refit this family has; there is no separate VQ8 release.
`Variant::Qwen4_35B_Hvq` is the engine contract
(`crates/ds4-core/src/qwen4_35b.rs`), the layout and bind catalog replace the
three Q4_K expert stacks with the 82 books and 31,488 matrices
(`crates/ds4-core/src/qwen4_35b/layout.rs`, `bind.rs`), and the CUDA path
restores a row per output with the container's own arithmetic: `w =
bf16(gain * codeword)`, `x = bf16(x)`, f32 accumulation
(`cuda/qwen4_hvq.cuh`). One launch covers gate and up, one covers down.

The published release is split because the nextn block's codebook ids
restart at 0 and would collide with the trunk's in one file. `release.json`
names three parts: the 40-block trunk, the token table (`token_embd.weight`,
a separate part because the checkpoint leaves it untied) and the nextn block
40 with its two books. `crates/ds4-core/src/qwen4_35b/release.rs` reads the
descriptor, checks each part's GGUF identity, and builds one combined tensor
directory with page-aligned part bases; native maps the parts into one
reserved virtual range, so every tensor still resolves as
`model->map + abs_offset`. The nextn part is required by the engine's
41-block bind. `crates/ds4-core/src/qwen4_35b/container.rs` fills the
GVQ1/GVBC byte spans from the container headers, which the generic GGUF type
table cannot size, and checks the part is one contiguous payload. A plain
single-file GGUF keeps the old path.

### hVQ tiled GEMM (opt-in)

- Switch: `DS4_QWEN4_HVQ_MMA`: `0`/unset keeps the row kernels; `1` is the exact bf16 tile; `2` is the tile with the row gain moved to the epilogue.
- Source: `cuda/qwen4_hvq.cuh`.
- `q4hvq_group_kernel` `:180` — 256-expert histogram, serial prefix over the table, atomic scatter; writes `rows[assignments]` and `offsets[257]`.
- `q4hvq_mma_kernel<false, EPI>` `:223` — gate/up; 1 CTA per expert, 256 threads, `Q4HVQ_MMA_SMEM_BYTES` = 94,208 B dynamic shared.
- `q4hvq_mma_kernel<true, EPI>` — down; same geometry, `PN=1`, `base_proj=2`.
- `q4hvq_mma_mode` `:420` — switch. `q4hvq_mma_scratch` `:433` — grows the grouping scratch to the widest call. `q4hvq_mma_ready<DOWN, EPI>` `:456` — one `cudaFuncSetAttribute` per instantiation.
- Entries: `ds4_gpu_qwen4_hvq_gate_up_tensor` `:542`, `ds4_gpu_qwen4_hvq_down_tensor` `:605`.
- Constants `:40`: `Q4HVQ_MMA_BM=16`, `Q4HVQ_MMA_BK=32`, `Q4HVQ_MMA_TILES=4`, `Q4HVQ_MMA_THREADS=256`, `Q4HVQ_MMA_WARPS=8`, `Q4HVQ_MMA_BOOK_BYTES=65536`.
- Engagement: gate/up `n_tokens >= 16`; down `assignments >= 128`; `in_dim % 32 == 0`; `out_dim % 16 == 0`; scratch allocation succeeds.
- Tiles: four 16-token tiles per CTA share one weight decode; 16 outputs per warp; BK 32 (two 16-wide mma groups per round); `mma.sync.m16n8k16` BF16 with FP32 accumulate.
- Arithmetic, mode 1: `w = bf16(gain * codeword)`, `x = bf16(x)`, f32 sum reassociated versus the row kernels.
- Arithmetic, mode 2: `w = bf16(codeword)`, gain applied to the f32 sum at the store; a named deviation that needs the frontier-logits and NLL gate.
- Fallback: `q4hvq_gate_up_kernel` `:119` / `q4hvq_down_kernel` `:150` on any failed condition, attribute, or launch.
- Assumes the 8192-word book, router ids 0..255, and `in_dim` equal to the matrix column count.
- Scratch is process-static: serial lane only, not banks. First-call `cudaMalloc` is not capture-safe. One CTA per SM at 94,208 B.
- Status: built and measured on the split release at 1024 context. Exact tile `DS4_QWEN4_HVQ_MMA=1`: 210.87 prefill tok/s against 43.06 for the row kernels (4.9x); mode 2: 215.56; decode 5.56 tok/s in every mode because it is below both tile gates. The unlock is active and doubles the BF16 FMLA rate the tile uses.
- Gate still open: frontier logits and NLL for mode 2; a 2K/8K/16K row-versus-tile sweep.
- Tests: `tests/test_qwen4_hvq.cu` covers the row GEMV; no tile test exists.
- Model estimate, superseded by the measurement above: 8-12x prefill at 2K-8K; ~10x expert GEMM; 3-5x if row indexes hit L2; 1.2-2x at 32K+; decode unchanged; HMMA doubling worth a few percent because the kernel is decode-bound.

### Long context (128K/256K)

The 12 GiB lane runs 128K and 256K with the q8_0 K/V and index caches:

```
DS4_QWEN4_HVQ_MMA=1 DS4_QWEN_VISION=0 \
DS4_QWEN4_KV=q8_0 DS4_QWEN4_INDEX_KV=q8_0 \
./ds4 --cuda -m <release-dir> -c 262144 ...
```

The F32 KV estimate is 12.69 GiB at 256K and the fit gate refuses it; the
q8_0 estimate is 4.20 GiB (1.17 GiB committed for the graph). The dense
skeleton is copied to the card at bind (`weights_promote_qwen4_hvq_dense`,
3.22 GiB in two spans) and only the 6.32 GiB of experts stay host-mapped.
`DS4_QWEN_VISION=0` keeps the 0.84 GiB mmproj tower out of a text-only run.
Measured with `ds4-bench`, exact tile, 16 greedy tokens:

| ctx | prefill tok/s | decode tok/s | first token | KV cache |
| --- | --- | --- | --- | --- |
| 32768 | 305.93 | 27.07 | 0.0383 s | 480 MB |
| 131072 | 305.25 | 26.39 | 0.0383 s | 1.60 GiB |
| 262144 | 301.85 | 19.44 before the decode-kernel unit | 0.0527 s | 3.14 GiB |

The prefill holds because the routed-expert tile is per-token work and the
indexer selects a bounded top-k; the growing KV cache is q8_0. Decode is the
row kernels and stays near 27 tok/s from 32K through 128K when every expert
stays host-mapped. The decode kernel is instruction-bound on the per-weight
E4M3 conversion, row gain and bf16 round; the GLM VQ decode kernel and a
per-layer expert staging copy both plateau at the same 27, so host-mapped
latency is not the limit. The Q4_K MMQ path's higher decode rate uses int8
DP4A and per-block scales, a different arithmetic.

### Device expert cache

The Gemma hVQ lane is fast because its routed experts are device-resident.
The same placement works here: `DS4_QWEN4_HVQ_EXPERT_MIB` copies as many
GVQ1 blobs and books as fit into one device buffer at bind, and the plan
points at the copies. The dense trunk stays on the card; the nextn block and
token table go back to the host map because the table is read one row per
token and the nextn block only runs under MTP. `DS4_QWEN4_HVQ_DENSE=1`
forces the dense promotion beside the experts; without it the experts win the
VRAM.

| ctx | expert cache | prefill tok/s | decode tok/s | first token |
| ---: | ---: | ---: | ---: | ---: |
| 32768 | 5,300 MiB | 719.55 | 48.18 | 0.0255 s |
| 32768 + MTP 2 | 5,300 MiB | 703.33 | 58.68 | 0.0414 s |
| 131072 | 4,500 MiB | 583.64 | 41.16 | 0.0246 s |
| 131072 + MTP 2 | 4,500 MiB | 572.21 | 50.11 | 0.0455 s |
| 262144 | 3,000 MiB | pending | pending | |

Against the all-host rows above that is 2.35x prefill and 1.78x decode at
32K, and 1.91x / 1.56x at 128K. The embedded nextn block as an MTP drafter
(`--mtp-draft 2`) adds about 22% decode at both frontiers for a small prefill
and first-token cost. The budget is what keeps the session graph inside
12 GiB: 32K fits 5,300 MiB, 128K 4,500 MiB, and 256K about 3,000 MiB beside
its 4.30 GiB graph and 3.14 GiB q8_0 KV. `DS4_QWEN4_HVQ_EXPERTS=0` restores
the all-host lane.

```
DS4_QWEN4_HVQ_MMA=1 DS4_QWEN_VISION=0 \
DS4_QWEN4_KV=q8_0 DS4_QWEN4_INDEX_KV=q8_0 \
DS4_QWEN4_HVQ_EXPERT_MIB=4500 DS4_QWEN4_HVQ_DENSE=1 \
./ds4 --cuda -m <release-dir> -c 131072 --mtp-draft 2 ...
```

The slot cache is disabled on this variant because its slot size is a Q4_K
slice. The artifact
is produced by `vq-tools` (`hvq/QWEN4-AGENTS.md`); until its layer-0 gate and
an identical-resend serving check pass, the variant is a loader and kernel
contract, not a qualified lane.

Gates: `cargo test -p ds4-core --test qwen4_hvq` (variant and book map),
`cargo test -p ds4-core --lib qwen4_35b` (layout and bind counts), and
`make test-qwen4-hvq` (12- and 13-bit GEMV against the container reference).

## Rows still open

1. PLE numerical gate: the 35B width (128-value rows, Q8_0 2048->8192 and
   2048->2048 projections) has no real-artifact forward test yet. The
   shared kernels are gated by the 3.8 test and the runtime gather is
   measured, so this is a gate to add, not a known defect. The converted
   GGUF also omits `qwen4exp.ple.eos_token_id`; the checkpoint's text EOS
   is 248,044, which is the value both the host descriptor and the C
   parser use, but the key should be written for reference loaders.
2. Vision fidelity. The sidecar is converted (`mmproj-BF16.gguf`, 333
   tensors, probed by `qwen4_vision::probe`), the tower binds and native
   runs it (`Qwen vision ready: images=1 patches=... features=...`). The
   earlier misreads (`gray, red, black` on a red/green/blue stripe image,
   gray on maroon for a red circle on green) came from folding the two
   temporal patch halves into one 1536-input GEMM: the mmproj keeps
   `v.patch_embd.weight` and `.1` as two separate 768-input convolutions,
   and llama.cpp sums their projections over the same frame
   (mtmd-graph.cpp:371-375), so a single matrix pairs inputs with the
   wrong filters. Both halves are now projected separately and summed
   (`ds4_gpu_qwen4exp_vision_patch_project_tensor`), and the merger GELU
   matches llama.cpp's tanh form. Measured 2026-12-07 on the 12 GiB RTX
   4070 lane (`VISION=1`, 128K, 3072 MiB pool, q8_0 K/V and index caches):
   with `mmproj-F16.gguf` and with `mmproj-BF16.gguf`, the stripe image
   reads `red, green, blue`, the circle reads a red circle on a green
   background, the letters read `AB`, and the two-band image reads
   `red, blue`, matching llama.cpp b12992 on the same host. The Spark
   sm_121a lane has not repeated the prompts yet; the minimum image budget
   (65536 px here, 8 tokens in the reference) stays as a separate row.
   Video frames and the audio-absent gate stay deferred.
3. Serving API qualification: tools, streaming, reasoning efforts (the
   template accepts `off`/`xhigh`, not the server's `none`/`max`) and
   long-prompt prefill.
4. MTP draft qualification: the nextn weights are bound and serving
   declares embedded MTP on the serial lane, but drafting stays off until
   a token-level gate on the artifact passes. `--mtp-mode on` is the
   experiment; `auto` starts drafting only after the support flag is
   raised.
5. hVQ tile measurement. The opt-in tiled GEMM (`DS4_QWEN4_HVQ_MMA=1`) is
   built and measured. Exact mode 1 reads 305.93 prefill / 27.07 decode at
   32K all-host, and 719.55 / 48.18 with the 5,300 MiB expert cache; the
   row kernels read 43.06 prefill at the same frontier. Mode 2 reads 215.56
   at 1K but its frontier-logits and NLL gate is still open.

Evidence: [serving on 12 GiB and GB10](../evidence/campaigns/2026-12/qwen4-35b-optimization-2026-12-06.md).
