# Qwen4-35B-A3B artifact tooling

Status 2026-12-05: Phase 3 complete. The checkpoint is downloaded
(113,664,855,284 bytes, revision
`849378c8db0d4537b7c6731738147378729d8920`), the 143 merges are
staged, the BF16 PLE sidecar is extracted and checked against the
checkpoint, and the main GGUF is converted and verified:

- `Qwen4-35B-A3B-MQ-Q4K.gguf`, 22,041,303,904 bytes,
  sha256 `b2410e2093a1a7160f00924462c5a04f6f5906b04dfc3781bd1ef3aacf1019df`
- 911 tensors: 123 Q4_K (18,572,378,112 bytes), 284 Q8_0
  (2,656,600,064), 305 F32 (89,267,712), 199 BF16 (712,048,640)
- `./ds4 --identify`: family=25 variant=29, n_tensors=911, 79 KV
- `./ds4 --validate`: ok; `--bind-names` 911/911; `--layout` 911 specs
- `verify_gguf_structure.py`: ok, every tensor byte count equals the map
- PLE: 4 x 10,240,262,144-byte BF16 files; sampled rows across every
  part and file boundary match the checkpoint safetensors byte for byte
  through both `ds4_ple_store_open` and `ds4_ple_store_open_host`

The converter, extractor and verifier are vendored in `upstream/`;
`source_map.py` builds and validates the 911-name map from the
checkpoint's safetensors headers. The HF recipe snapshot lives on the
fast disk at
`/app/qwen4-35B-art/hf/Qwen4-35B-A3B-Mixed-Quant-SSD-PLE-GGUF`
(outside the repo) and is reproducible from this directory.

## Pins

| Item | Value |
| --- | --- |
| Source | `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0, 56,823,261,843 parameters, 33 shards |
| Published recipe | `Baekpica/Qwen3.8-Flash-Next-Mixed-Quant-SSD-PLE-GGUF@f92da0134498acfefe55aac7bd29e4dcdbbdbfe7` |
| Reference | llama.cpp `b12992`, `src/models/qwen4exp.cpp` |

The vendored files are unmodified. `upstream/SHA256SUMS` records their
digests and matches the downloaded copies.

## Geometry

From `config.json` `text_config`: 40 trunk blocks, hidden 2048, 16 query / 2
KV heads at 256, 256 experts top-8 at width 512, shared expert 512, one
embedded nextn block (block 40), full attention every 4th block, linear
key/value heads 16/32 at 128, hc 4, hc low rank 256, vocabulary 248,320,
context 1,048,576, rope base 1e7, partial rotary 0.25 with sections
[11,11,10]. Vision: depth 27, hidden 1152, FF 4304, 16 heads, patch 16,
merge 2, 2304 positions. The text GGUF carries 911 tensors and no `vblk.*`.
The tower is not a separate repository file: its 333 `model.visual.*`
tensors sit in the same 33 shards and the main source map excludes them; the
vision sidecar is converted from them separately.

## PLE sidecar

`ple_embed_dim` 2048 over 16 ngram heads gives 128 values per row (256 B
BF16, 128 B FP8), matching `qwen4exp.embedding_length_per_layer_input`.
`split_ngram_parts` 128, one shard per logical part, 1,250,028 rows per
shard, 160,003,584 rows total.

- payload = 160,003,584 x 256 = 40,960,917,504 bytes
- each part is page-aligned: ceil(320,007,168 / 4096) x 4096 = 320,008,192
- 4 physical files x 32 parts = 10,240,262,144 bytes each
- total file bytes = 40,961,048,576; padding = 131,072 bytes

The hash controls come from the checkpoint's I64 tensors. The planned
sidecar has 160,003,086 usable rows and 160,003,584 padded rows (padding
498), multipliers [23703573157769, 20109073645365, 8052911324071] and 16
per-head sizes from 10,000,019 to 10,003,339.

## Source map rules

Every GGUF name comes from `crates/ds4-core/src/qwen4_35b/{bind,layout}.rs`
(911 names, equal to `tests/fixtures/qwen4-35b/tensor-names.txt`). Source
names are the checkpoint index's `model.language_model.layers.N.*`, `mtp.*`,
`lm_head.weight` and `model.language_model.embed_tokens.weight`.

Unmerged rows (source is one tensor):

| GGUF | Source | Torch shape (converter order) |
| --- | --- | --- |
| token_embd.weight | model.language_model.embed_tokens.weight | [248320, 2048] |
| output.weight | lm_head.weight | [248320, 2048] |
| output_hc_norm.weight | hyper_connection_mixer.hc_norm.weight | [8192] |
| output_hc_up.weight | hyper_connection_mixer.input_mix_weight_up.weight | [8192, 256] |
| blk.N.hc_attn_norm | layers.N.attn_hyper_connection.hc_norm.weight | [8192] |
| blk.N.hc_attn_up | layers.N.attn_hyper_connection.input_mix_weight_up.weight | [8192, 256] |
| blk.N.hc_ffn_norm | layers.N.mlp_hyper_connection.hc_norm.weight | [8192] |
| blk.N.hc_ffn_up | layers.N.mlp_hyper_connection.input_mix_weight_up.weight | [8192, 256] |
| blk.N.attn_q/k/v/output | layers.N.self_attn.{q,k,v,o}_proj.weight | [8192/512/512/2048, 2048] |
| blk.N.attn_q_norm/k_norm | self_attn.{q,k}_norm.weight | [256] |
| blk.N.indexer.q_norm/k_norm | self_attn.indexer.{q,k}_layernorm.weight | [128] |
| blk.N.ssm_conv1d | linear_attn.conv1d.weight | [4096, 1, 4] -> 2D |
| blk.N.ssm_dt.bias | linear_attn.dt_bias | [32] |
| blk.N.ssm_a | linear_attn.A_log | [32] |
| blk.N.ssm_norm | linear_attn.norm.weight | [128] |
| blk.N.ssm_out | linear_attn.out_proj.weight | [2048, 4096] |
| blk.N.ffn_gate_inp | mlp.gate.weight | [256, 2048] |
| blk.N.ffn_gate_inp_shexp | mlp.shared_expert_gate.weight | [1, 2048] |
| blk.N.ffn_gate/up/down_shexp | mlp.shared_expert.{gate,up,down}_proj.weight | [512, 2048] / [2048, 512] |
| blk.N.ple_key | ple.key_proj.weight | [8192, 2048] |
| blk.N.ple_value | ple.value_proj.weight | [2048, 2048] |
| blk.N.ple_norm_* | ple.norm_{key,query,conv}.weight | [8192] |
| blk.N.ple_conv1d | ple.conv1d.weight | [8192, 1, 4] -> 2D |
| blk.40.nextn.enorm | mtp.pre_fc_norm_embedding.weight | [2048] |
| blk.40.nextn.hnorm | mtp.pre_fc_norm_hidden.weight | [2048] |
| blk.40.nextn.hc_head_norm | mtp.hyper_connection_mixer.hc_norm.weight | [8192] |
| blk.40.nextn.hc_head_down/up | mtp.hyper_connection_mixer.input_mix_weight_{down,up}.weight | [256, 8192] / [8192, 256] |
| PLE scalar tensors | ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes} | [3], [16], [16] I64 |

Merged rows (several sources, concatenated along the torch out axis):

| GGUF | Sources | Result |
| --- | --- | --- |
| blk.N.hc_{attn,ffn}_down_inject | `input_mix_weight_down.weight` [8192, 256] + `block_inject_weight.weight` [8192, 4] | [8192, 260] |
| blk.N.attn_qkv_gate | `in_proj_qkv.weight` [8192, 2048] + `in_proj_z.weight` [4096, 2048] | [12288, 2048] |
| blk.N.ssm_beta_alpha | `in_proj_b.weight` [32, 2048] + `in_proj_a.weight` [32, 2048] | [64, 2048] |
| blk.40.nextn.eh_proj | `mtp.fc_embedding.weight` + `mtp.fc_hidden.weight` [2048, 2048] each | [4096, 2048] |
| blk.N.ffn_gate_exps | `experts.gate_up_proj` [256, 1024, 2048], slice axis 1 [0, 512) | [256, 512, 2048] |
| blk.N.ffn_up_exps | same, slice axis 1 [512, 1024) | [256, 512, 2048] |
| blk.N.ffn_down_exps | `experts.down_proj` [256, 2048, 512] | no slice |
| blk.N.indexer.q_proj | `indexer.index_qk_proj.weight` [640, 2048], slice axis 0 [0, 512) | [512, 2048] |
| blk.N.indexer.k_proj | same, slice axis 0 [512, 640) | [128, 2048] |

The vendored converter supports one source slice per row, not a merge. The
35B layer therefore needs a merge path: either a pre-pass that materialises
the four merged tensors into a staging safetensors file and adds it to the
index, or a small wrapper that concatenates the sources before
`writer.write_tensor_data`. The staging pre-pass keeps the upstream file
unmodified and is the preferred shape.

## Built so far

`source_map.py` (checked against `tests/fixtures/qwen4-35b/tensor-names.txt`
and the real headers):

- 911 tensors, all names match the fixture, no duplicates
- 123 Q4_K, 284 Q8_0, 305 F32, 199 BF16
- 20.517 GiB payload for the Q4_K variant
- 143 staged merges: 82 hyper-connection down+inject pairs, 60 qkv_gate and
  beta+alpha pairs across the 30 linear blocks, 1 nextn eh_proj
- 2 slices per full block (`gate_up_proj`, `index_qk_proj`)

`ple_sidecar.py` (plan and extraction):

- 128 parts, 4 files, 1,250,028 rows per part, 128 values per row
- usable 160,003,086, padded 160,003,584, padding 498
- payload 40,960,917,504, file bytes 40,961,048,576
- four files of 10,240,262,144 bytes, each with its sha256 in the
  manifest and `checksum_status: verified`

`convert_35b.py --template-only` (metadata skeleton):

- 911 tensor infos, 79 KV pairs, 11,009,353 bytes
- `./ds4 --identify` reports family=25 variant=29, n_tensors=911
- `./ds4 --validate` prints ok
- raw dims match `qwen4_35b/layout.rs`, including qkv_gate [2048,12288],
  down_inject [8192,260], conv1d [4,8192], gate_exps [2048,512,256] and the
  1-D shared gate [2048]

## Resolved against the real headers

- `in_proj_qkv` [8192, 2048] + `in_proj_z` [4096, 2048] gives qkv_gate
  [12288, 2048], matching `qwen4_35b/layout.rs`.
- `input_mix_weight_down` [256, 8192] + `block_inject_weight` [4, 8192]
  gives down_inject [260, 8192].
- `in_proj_b` + `in_proj_a` [32, 2048] each gives beta_alpha [64, 2048];
  beta comes first (reference `qwen4exp.cpp:288`).
- `fc_embedding` + `fc_hidden` [2048, 2048] each gives eh_proj
  [4096, 2048].
- `gate_up_proj` [256, 1024, 2048] splits on axis 1; `down_proj` is
  [256, 2048, 512] with no tail.
- `index_qk_proj` [640, 2048] splits on axis 0 into q [512, 2048] and
  k [128, 2048].
- 1-D `[8192]` hyper-connection and PLE norms are reshaped to
  `[hc, n_embd]` so GGML ne is `[n_embd, hc]`, the canonical
  `ALLOW_RESHAPE` form; the 1-D form is not emitted.
- `conv1d` [8192, 1, 4] squeezes to [8192, 4] so GGML ne is [4, 8192].
- `shared_expert_gate` [1, 2048] squeezes to [2048], the reference's
  `{n_embd}`.

## Deviations from the vendored files

- `upstream/verify_gguf_structure.py` gains `--license SPDX NAME LINK`
  (default: the 3.8 tuple). The 35B artifact is Apache-2.0, so the
  hardcoded 3.8 license made the audit fail on the license line alone.
  With the flag unset the check is unchanged.
- `ple_sidecar.py` reinterprets BF16 tensors as int16 for numpy (numpy
  has no bfloat16) and opens the output as `w+b` so the digest can be
  taken from the same handle. Both were dead code until the first real
  extraction.
- `convert_35b.py` points `DS4_QUANTS_LIBRARY` at this repository's
  `gguf-tools/libds4quants.so`, the vendored converter's default path
  belongs to the fork layout.

## Commands

```bash
# header cache (tensor name -> shard, shape, byte range); reads no payload
python3 read_headers.py --model-dir /data/qwen4-35B-src/checkpoint \
  --out /data/qwen4-35B-src/meta/safetensors-headers.json

# source map and sidecar plan (no weights needed)
python3 source_map.py --meta-dir /data/qwen4-35B-src/meta \
  --headers /data/qwen4-35B-src/meta/safetensors-headers.json \
  --fixture ../../tests/fixtures/qwen4-35b/tensor-names.txt \
  --out /data/qwen4-35B-art/manifests/main-gguf-source-map.json

python3 ple_sidecar.py --model-dir /data/qwen4-35B-src/checkpoint \
  --headers /data/qwen4-35B-src/meta/safetensors-headers.json \
  --out /data/qwen4-35B-art/ple --extract

python3 stage_merges.py --checkpoint /data/qwen4-35B-src/checkpoint \
  --meta /data/qwen4-35B-src/meta \
  --source-map /data/qwen4-35B-art/manifests/main-gguf-source-map.json \
  --out /data/qwen4-35B-art/staged-model

make -C ../../gguf-tools libds4quants.so
PYTHONPATH=/data/llama.cpp-b12992-src/gguf-py python3 convert_35b.py \
  --model-dir /data/qwen4-35B-art/staged-model \
  --source-map /data/qwen4-35B-art/manifests/main-gguf-source-map.json \
  --variant MQ-Q4K-SSD-PLE-BF16 \
  --ple-plan /data/qwen4-35B-art/ple/ple-manifest.plan.json \
  --out /data/qwen4-35B-art/main/Qwen4-35B-A3B-MQ-Q4K.gguf \
  --artifact-manifest /data/qwen4-35B-art/main/main-artifact-manifest.json \
  --split-max-size-gib 30 --hash-output \
  --sha256sums /data/qwen4-35B-art/main/SHA256SUMS.main

python3 upstream/verify_gguf_structure.py \
  /data/qwen4-35B-art/main/Qwen4-35B-A3B-MQ-Q4K.gguf \
  --source-map /data/qwen4-35B-art/manifests/main-gguf-source-map.json \
  --variant MQ-Q4K-SSD-PLE-BF16 \
  --license apache-2.0 Apache-2.0 \
  "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/LICENSE" \
  --out /data/qwen4-35B-art/main/verify-main-gguf.json
```

The Python environment needs `torch`, `safetensors`, `numpy`, `gguf` and
`transformers` (the 3.8 `requirements-q5.txt` is the starting point). Build
`libds4quants.so` from `gguf-tools/quants.c` for K-quant payloads.

## Probes

Every serving and hardware probe lives here, under `probes/`; nothing is
kept in a scratch directory. Each starts and stops its own server on
`PORT` (default 8097) and refuses an arm the server will not admit.

- `probes/bench_serve.sh <pool ...>`: one fresh process per expert-pool
  size at a fixed context and chunk, three greedy requests on the 2.8K
  prompt; prints TTFT, prefill and decode tok/s, the answer hash and the
  cache report line. `CTX`, `CHUNK`, `POOL_ENV`, `ART` override.
- `probes/bench_prefill_width.sh <chunk ...>`: the same protocol sweeping
  `DS4_QWEN_PREFILL_CHUNK` at a fixed context and pool.
- `probes/probe_h2d_copy.cu`: H2D rate from the model mmap (pageable),
  from a `cudaHostAlloc` copy of the same bytes, and at a 4.5 MiB size.
  Build: `nvcc -O2 -arch=sm_89 -o /tmp/probe_h2d_copy probe_h2d_copy.cu`.

The cache's own diagnostic switch `DS4_QWEN4_CACHE_PROBE=1` prints the
per-token route time (id readback plus fills) at each completed token.
