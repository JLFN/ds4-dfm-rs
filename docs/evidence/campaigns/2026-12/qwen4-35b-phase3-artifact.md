# Qwen4-35B-A3B: Phase 3 artifact (source map, PLE plan, metadata skeleton)

2026-12-04, branch `Qwen4` at `7ecd5111`, worktree `/data/ds4-dfm-rs-qwen4`.
Reference: llama.cpp `b12992`, `src/models/qwen4exp.cpp:258-334`.
Source: `Qwen/Qwen4-35B-A3B@849378c8` (Apache-2.0, 33 shards,
113,664,855,284 bytes).

The checkpoint is downloading; the weights are not on disk yet. The source
map and the PLE plan were built from the pinned metadata and the safetensors
headers alone, read with HTTP range requests, so they do not depend on the
download.

## Source map

`tools/qwen4_35b/source_map.py` emits the 911 text-GGUF tensors and checks
them against `tests/fixtures/qwen4-35b/tensor-names.txt` (exact set, no
duplicates). Variant `MQ-Q4K-SSD-PLE-BF16`, 20.517 GiB payload:

| Class | Tensors |
| --- | --- |
| Q4_K routed experts | 123 |
| Q8_0 matrices | 284 |
| F32 norms, controls, state | 305 |
| BF16 hyper-connections and convolutions | 199 |

Three cases the 3.8 map did not need:

- 143 merges: 82 hyper-connection down+inject pairs, 60 qkv_gate and
  beta+alpha pairs (30 linear blocks), 1 nextn eh_proj. Each row carries a
  `staging` component list and points at a staged safetensors name.
- slices: gate_up_proj axis 1 into gate/up; index_qk_proj axis 0 into
  q [512, 2048] and k [128, 2048].
- reshape/squeeze: 1-D [8192] mixer norms become [hc, n_embd] so GGML ne is
  [n_embd, hc]; conv1d [8192,1,4] becomes [8192,4]; the shared-expert gate
  [1,2048] becomes [2048].

## PLE sidecar

`tools/qwen4_35b/ple_sidecar.py` plans 128 parts of 1,250,028 rows at 128
BF16 values (256 B), 4 files of 32 parts, 4096-byte alignment. The hash
controls are the checkpoint I64 tensors:

- usable rows 160,003,086 of 160,003,584 padded (498 padding rows)
- multipliers [23703573157769, 20109073645365, 8052911324071]
- 16 head sizes from 10,000,019 to 10,003,339, contiguous offsets from 0
- payload 40,960,917,504 bytes, file bytes 40,961,048,576

## Metadata-only GGUF

`tools/qwen4_35b/convert_35b.py` imports the vendored converter unmodified
and replaces only the 3.8-specific metadata and tokenizer writers. A
`--template-only` run with the staged index wrote 911 tensor infos and 79 KV
pairs (11,009,353 bytes).

Verified against the Rust host:

```
$ ./ds4 -m Qwen4-35B-A3B-MQ-Q4K.gguf --identify
name=Qwen4-35B-A3B family=25 variant=29 model_id=29 arch=qwen4exp
n_layer=40 n_embd=2048 n_vocab=248320 split_count=0 n_kv=79 n_tensors=911
$ ./ds4 -m Qwen4-35B-A3B-MQ-Q4K.gguf --validate
ok
```

The 35B key set is written: block_count 41, boolean
attention.recurrent_layers (41 entries), hyper_connection.low_rank 256,
embedding_length_per_layer_input 128, the five ssm.* keys, PLE layers
[1], the three PLE UINT64 arrays, and rope sections [11,11,10,0].

Raw tensor-directory dims match `qwen4_35b/layout.rs` exactly:

| Tensor | GGML dims | Type |
| --- | --- | --- |
| blk.0.attn_qkv_gate.weight | [2048, 12288] | Q8_0 |
| blk.0.hc_attn_down_inject.weight | [8192, 260] | BF16 |
| blk.0.hc_attn_norm.weight | [2048, 4] | F32 |
| blk.0.ssm_conv1d.weight | [4, 8192] | BF16 |
| blk.0.ffn_gate_exps.weight | [2048, 512, 256] | Q4_K |
| blk.40.nextn.eh_proj.weight | [2048, 4096] | Q8_0 |
| blk.1.ple_key.weight | [2048, 8192] | Q8_0 |
| blk.0.ffn_gate_inp_shexp.weight | [2048] | F32 |

## Still open

1. `stage_merges.py`: materialise the 143 merged rows into
   `staged.safetensors` and add its names to an index, so the unmodified
   converter reads them as ordinary tensors.
2. The full conversion (payload writing) needs the checkpoint.
3. `ple_sidecar.py --extract` writes the four BF16 files and their sha256.
4. Acceptance after the payload exists: `--validate`, a 911-name bind and
   layout check against the real data, PLE hashes against the source, and
   the 35B sidecar in `crates/ds4-core/src/ple.rs` (width 128 and the
   160,003,086/160,003,584 row totals) without changing the 160 path.

# Qwen4-35B-A3B: Phase 3 artifact, completed

2026-12-05, branch `Qwen4`, commit before this record `75511793`.
All paths are outside the repository unless named.

## Checkpoint

The pinned `hf download` resumed and completed: 33 shards, 113,646,722,552
shard bytes, every safetensors header parses, no `.incomplete` left. The
stale partial blobs from the interrupted first attempt (6.2 GB) were
removed from `.cache/huggingface/download`.

## Staging

`stage_merges.py` wrote 143 merged tensors, 1.75 GiB, to
`/data/qwen4-35B-art/staged-model/staged.safetensors`, and its index adds
all 143 names; the source map's 911 names are all present.

## PLE sidecar

`ple_sidecar.py --extract` wrote four files of 10,240,262,144 bytes:

| File | sha256 |
| --- | --- |
| ple-bf16-00001-of-00004.bin | 13e4a3a235e9afe51467d4b36f47e429bc1b443133186275b1902bb97c4734d6 |
| ple-bf16-00002-of-00004.bin | ffe131f014292c1f43321e2ee015dcfabbc2ca84dd4c63cd1f1372d183d9afaf |
| ple-bf16-00003-of-00004.bin | d4421bfd357a9f9b156d5e0c47658620b2f26184776f91da141068fc5d096cf3 |
| ple-bf16-00004-of-00004.bin | 94244b33aa757f9b0c91ebc515bb22e2349e2dcb415827df1372b23db9927c2a |

The manifest reports `checksum_status: verified`. Rows 0, 12,345,
1,250,027, 1,250,028, 80,000,000, 158,750,000 and 160,003,085 were read
through `ds4_ple_store_open` (C manifest parser) and
`ds4_ple_store_open_host` (the ds4.c path) and compared with the
checkpoint's safetensors rows; every byte matched.

Three tool defects surfaced only on the first real run and are fixed:
BF16 tensors have no numpy view (reinterpret as int16), the output was
opened write-only while the digest reads it back (`w+b`), and the vendored
converter's quantizer default path belongs to the fork layout. The
structural verifier gained `--license SPDX NAME LINK` (default unchanged)
because it hardcoded the 3.8 qwen-community licence while this artifact is
Apache-2.0; `tools/qwen4_35b/upstream/SHA256SUMS` records the new digest.

## Converted artifact

`tools/qwen4_35b/convert_35b.py` with variant `MQ-Q4K-SSD-PLE-BF16`,
15.5 minutes of payload writing:

- `Qwen4-35B-A3B-MQ-Q4K.gguf`, 22,041,303,904 bytes,
  sha256 `b2410e2093a1a7160f00924462c5a04f6f5906b04dfc3781bd1ef3aacf1019df`
- one shard (the 20.517 GiB payload is below the 30 GiB ceiling)
- 123 Q4_K (18,572,378,112 bytes), 284 Q8_0 (2,656,600,064), 305 F32
  (89,267,712), 199 BF16 (712,048,640); byte counts equal the source map
- 911 tensor infos, 79 KV pairs, declared end equals the file size

```
$ ./ds4 -m Qwen4-35B-A3B-MQ-Q4K.gguf --identify
name=Qwen4-35B-A3B family=25 variant=29 model_id=29 arch=qwen4exp
n_layer=40 n_embd=2048 n_vocab=248320 split_count=0 n_kv=79 n_tensors=911 alignment=32
$ ./ds4 -m ... --validate
ok
$ ./ds4 -m ... --bind-names qwen4-35b
COUNT n=911 req=911 opt=0
$ ./ds4 -m ... --layout qwen4-35b
COUNT n=911
```

`verify_gguf_structure.py` with
`--license apache-2.0 Apache-2.0 <checkpoint LICENSE URL>`: `ok: true`,
`errors: []`, tensor count 911, shard count 1.

## Serving-side release

`crates/ds4-core/src/ple.rs` now selects a release by
`(format_version, embedding_row_dimension)`: 160/320 BF16 (Q5/Q6), 160/160
FP8 (V2), and 128/256 BF16 (`MQ-Q4K-SSD-PLE-BF16`). The 35B release pins
usable 160,003,086, padded 160,003,584, payload 40,960,917,504, file bytes
40,961,048,576, the checkpoint multipliers, the 16 head sizes and the part
layout; the implementation sha256 is optional for it because the
checkpoint controls are the pin. `ds4_ple.c` mirrors the same release in
the legacy manifest parser. The 160 path keeps its constants and tests.

Tests: `cargo test -p ds4-core --lib ple::tests` (16 passed, the new
`qwen4_bf16_layout_passes`, `qwen38_bf16_layout_passes` and
`qwen4_mutations_fail` among them), the ignored
`real_qwen4_manifest` against the extracted manifest, and
`make test-ple-formats` (7 tests, including the sparse 40.9 GB-layout
read and its rejection cases).

## Recipe

The publishable snapshot is on the fast disk at
`/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF`: model
card, the variant directory with the GGUF, manifest, checksums and `ple/`
sidecar, and `reproduction/` with the pinned tools, manifests, header
cache, quantizer sources and commands. It is not uploaded.

The package was copied from `/data`, every file re-hashed in place
(`verify_artifact.py`: four PLE files and the GGUF, sha256 ok in 57 s) and
then the `/data` copies were removed, freeing 57 GB. `--identify`,
`--validate` and the sampled PLE row parity were re-run from the new
location and still pass. The published main file is named
`Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16.gguf`; it is the converter's
`Qwen4-35B-A3B-MQ-Q4K.gguf` renamed, with the same sha256. Upload is
deferred to the Phase 4 serving gate.
