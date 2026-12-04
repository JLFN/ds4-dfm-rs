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
