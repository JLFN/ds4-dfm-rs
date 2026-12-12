# Qwen4-35B-A3B metadata fixture

Qwen4-35B-A3B (`qwen4exp`, Unsloth UD-IQ4_XS) geometry for the Phase 1 shape
and validator work. No weights are stored here.

Sources, both read 2026-12-04:

- `gguf-metadata.json`: the GGUF header KVs of the first shard,
  `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (local download parts,
  `000000`, sha256 `3e3c24a59dda4c99b5f66d6e5d3d97b45525a52312ba94477d8681e5202d5edc`).
  Three tokenizer arrays are omitted because they hold 248,320 strings each:
  `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, and
  `tokenizer.ggml.merges` (247,587 entries). Every other KV is verbatim.
- `config.json`: `Qwen/Qwen4-35B-A3B` at `main`, fetched from
  `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`
  (sha256 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`).
- `tensor-names.txt`: the 911 tensor names in shard 1. Block 40 is the
  embedded nextn/MTP block (`blk.40.nextn.*`), so `block_count` 41 is
  40 trunk layers plus one MTP layer.

Geometry the GGUF and the config agree on: 40 trunk layers plus one nextn
layer, hidden 2048, 16 attention heads, 2 KV heads, head_dim 256, 256 experts
top-8, shared expert width 512, expert width 512, 16 linear key heads,
32 linear value heads, linear key/value length 128, conv kernel 4, hc count 4,
hc low-rank 256, indexer 4 heads x 128 top-2048, PLE row width 128,
`ngram_vocab_size_base` 10,000,000, `split_ngram_parts` 128, context
1,048,576.

The GGUF names two keys differently from the 3.8 artifact:
`qwen4exp.hyper_connection.low_rank` (3.8: `.lowrank`) and
`qwen4exp.embedding_length_per_layer_input` (the PLE row width). It also
carries no `ple.ngram_vocab_size_base`, `ple.ngram_parts`, `vocab_size`,
`feed_forward_length`, `expert_shared_count`, vision or source-revision
keys; those live in `config.json` or the published recipe, so the 35B
validator reads them from the shape instead of the GGUF.
