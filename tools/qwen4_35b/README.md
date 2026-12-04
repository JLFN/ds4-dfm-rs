# Qwen4-35B-A3B artifact tooling

Status 2026-12-04: Phase 3 started. The official checkpoint is downloading
under `/data/qwen4-35B-src/checkpoint` (113,664,855,284 bytes, revision
`849378c8db0d4537b7c6731738147378729d8920`). The converter, extractor and
verifier are vendored byte-identical in `upstream/`. The source map and the
PLE sidecar are not built yet; the design and the open questions are below.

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
merge 2, 2304 positions. The text GGUF carries 911 tensors and no `vblk.*`:
the vision tower ships as a separate mmproj, so the main source map excludes
`model.visual.*`.

## PLE sidecar

`ple_embed_dim` 2048 over 16 ngram heads gives 128 values per row (256 B
BF16, 128 B FP8), matching `qwen4exp.embedding_length_per_layer_input`.
`split_ngram_parts` 128, one shard per logical part, 1,250,028 rows per
shard, 160,003,584 rows total.

- payload = 160,003,584 x 256 = 40,960,917,504 bytes
- each part is page-aligned: ceil(320,007,168 / 4096) x 4096 = 320,008,192
- 4 physical files x 32 parts = 10,240,262,144 bytes each
- total file bytes = 40,961,048,576; padding = 131,072 bytes

The hash controls come from the checkpoint's `ngram_heads_offsets` and
`ngram_heads_vocab_sizes` (I64, 16 entries) and `layer_multipliers` (I64, 3
entries), not from the 3.8 values.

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

## Open questions to settle against the first GGUF

1. `ffn_gate_inp_shexp`: the reference wants a 1-D `{n_embd}` tensor
   (`qwen4exp.cpp:312`), the source is 2-D `[1, 2048]`, and the 3.8 map
   wrote it 2-D. Decide whether the converter squeezes it or the layout
   accepts `[2048, 1]`.
2. `ssm_conv1d` and `ple_conv1d`: source is `[dim, 1, 4]`, the reference
   wants 2-D `{4, dim}`. Squeeze the middle axis.
3. Quant classes for the 35B: routed experts Q4_K (gate/up/down; expert
   width is exactly 512, so there is no 3.8-style 128-column tail), shared
   expert and attention Q8_0, norms F32, hyper-connections BF16. Confirm
   against `crates/ds4-core/src/qwen4_35b/layout.rs` and the ds4 quant
   library before writing.

## Commands

```bash
# after the checkpoint finishes
cd tools/qwen4_35b
python3 source_map.py --model-dir /data/qwen4-35B-src/checkpoint \
  --out /data/qwen4-35B-art/manifests/main-gguf-source-map.json
python3 ple_sidecar.py --model-dir /data/qwen4-35B-src/checkpoint \
  --out /data/qwen4-35B-art/ple
python3 upstream/convert_qwen4exp_gguf.py ...  # see docs/models/qwen4-35b.md
python3 upstream/verify_gguf_structure.py ...
```

The Python environment needs `torch`, `safetensors`, `numpy`, `gguf` and
`transformers` (the 3.8 `requirements-q5.txt` is the starting point). Build
`libds4quants.so` from `ds4/gguf-tools/quants.c` for K-quant payloads.
