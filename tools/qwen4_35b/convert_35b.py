#!/usr/bin/env python3
"""Convert the Qwen4-35B-A3B checkpoint with the vendored 3.8 converter.

The upstream converter is imported unmodified. This layer replaces only the
parts that are Qwen3.8-specific: the metadata keys, the tokenizer path and
the variant label. The tensor inventory, source map, quantizer, sharding and
manifest logic stay upstream.

The 35B metadata contract is the one enforced by
crates/ds4-core/src/qwen4_35b/metadata.rs and mirrors llama.cpp b12992
src/models/qwen4exp.cpp:
- block_count counts the embedded nextn block (41)
- hyper_connection.low_rank (not lowrank), embedding_length_per_layer_input
- boolean attention.recurrent_layers of length block_count
- ssm.conv_kernel / state_size / group_count / time_step_rank / inner_size
- ple.ngram_size / heads_per_ngram / conv_kernel, no ngram vocab base

Tokenizer: the official repository keeps the reader under tokenizer-compat/.
`tokenizer.ggml.pre` is written as `qwen4`, matching the Unsloth artifact;
Phase 4 decides whether the converter should write `qwen4exp` plus the NFC
normalizer for the declared input transform.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream" / "convert_qwen4exp_gguf.py"
SOURCE_REPO = "Qwen/Qwen4-35B-A3B"
SOURCE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
SOURCE_LICENSE = "apache-2.0"
SOURCE_LICENSE_NAME = "Apache-2.0"
SOURCE_LICENSE_URL = f"https://huggingface.co/{SOURCE_REPO}/blob/{SOURCE_REVISION}/LICENSE"
PLE_PLAN: str | None = None


def load_upstream():
    spec = importlib.util.spec_from_file_location("qwen4_upstream", UPSTREAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recurrent_layers(text: dict) -> list[bool]:
    trunk = int(text["num_hidden_layers"])
    interval = int(text["full_attention_interval"])
    layers = [((il % interval) != interval - 1) for il in range(trunk)]
    for _ in range(int(text["mtp_num_hidden_layers"])):
        layers.append(False)  # the nextn block is full attention
    return layers


def add_metadata(writer, model_dir: Path, source_map_path: Path, variant: str) -> None:
    from gguf import GGUFValueType, LlamaFileType

    config = json.loads((model_dir / "config.json").read_text())
    text = config["text_config"]
    generation = json.loads((model_dir / "generation_config.json").read_text())
    ple = json.loads(Path(PLE_PLAN).read_text()) if PLE_PLAN else None
    blocks = int(text["num_hidden_layers"]) + int(text["mtp_num_hidden_layers"])

    writer.add_name(f"Qwen4-35B-A3B {variant}")
    writer.add_type("model")
    writer.add_basename("Qwen4-35B-A3B")
    writer.add_size_label("35B-A3B")
    writer.add_license(SOURCE_LICENSE)
    writer.add_license_name(SOURCE_LICENSE_NAME)
    writer.add_license_link(SOURCE_LICENSE_URL)
    writer.add_repo_url(f"https://huggingface.co/{SOURCE_REPO}")
    writer.add_source_repo_url(f"https://huggingface.co/{SOURCE_REPO}")
    writer.add_string("general.source.revision", SOURCE_REVISION)
    writer.add_string("general.quantization", variant)
    writer.add_quantization_version(2)
    # Per-tensor types come from the source map; general.file_type names the
    # dominant tier for readers that look at that field alone.
    if "Q5" in variant:
        file_type = int(LlamaFileType.MOSTLY_Q5_K_M)
    elif variant.startswith("Q8"):
        file_type = int(LlamaFileType.MOSTLY_Q8_0)
    else:
        file_type = int(LlamaFileType.MOSTLY_Q4_K_M)
    writer.add_file_type(file_type)

    writer.add_block_count(blocks)
    writer.add_context_length(int(text["max_position_embeddings"]))
    writer.add_embedding_length(int(text["hidden_size"]))
    writer.add_vocab_size(int(text["vocab_size"]))
    writer.add_feed_forward_length(int(text["moe_intermediate_size"]))
    writer.add_head_count(int(text["num_attention_heads"]))
    writer.add_head_count_kv(int(text["num_key_value_heads"]))
    writer.add_key_length(int(text["head_dim"]))
    writer.add_value_length(int(text["head_dim"]))
    writer.add_layer_norm_rms_eps(float(text["rms_norm_eps"]))
    writer.add_rope_freq_base(float(text["rope_parameters"]["rope_theta"]))
    writer.add_rope_dimension_count(
        int(text["head_dim"] * text["partial_rotary_factor"]))
    sections = list(text["rope_parameters"]["mrope_section"])
    # The artifact writes four sections; the text config names three.
    sections += [0] * (4 - len(sections))
    writer.add_rope_dimension_sections(sections)
    writer.add_expert_count(int(text["num_experts"]))
    writer.add_expert_used_count(int(text["num_experts_per_tok"]))
    writer.add_expert_feed_forward_length(int(text["moe_intermediate_size"]))
    writer.add_expert_shared_count(1)
    writer.add_expert_shared_feed_forward_length(
        int(text["shared_expert_intermediate_size"]))
    writer.add_nextn_predict_layers(int(text["mtp_num_hidden_layers"]))
    writer.add_full_attention_interval(int(text["full_attention_interval"]))
    writer.add_indexer_head_count(int(text["indexer_n_heads"]))
    writer.add_indexer_key_length(int(text["indexer_head_dim"]))
    writer.add_indexer_top_k(int(text["indexer_budget"]))

    arch = "qwen4exp"
    custom = {
        f"{arch}.hyper_connection.count": int(text["hc_count"]),
        f"{arch}.hyper_connection.low_rank": int(text["hc_lowrank"]),
        f"{arch}.attention.recurrent_layers": recurrent_layers(text),
        f"{arch}.attention.linear_key_head_count": int(text["linear_num_key_heads"]),
        f"{arch}.attention.linear_value_head_count": int(text["linear_num_value_heads"]),
        f"{arch}.attention.linear_key_length": int(text["linear_key_head_dim"]),
        f"{arch}.attention.linear_value_length": int(text["linear_value_head_dim"]),
        f"{arch}.attention.linear_conv_kernel": int(text["linear_conv_kernel_dim"]),
        f"{arch}.attention.indexer.compress_ratio": int(text["indexer_compress_ratio"]),
        f"{arch}.attention.indexer.kv_head_count": int(text["indexer_kv_heads"]),
        f"{arch}.ssm.conv_kernel": int(text["linear_conv_kernel_dim"]),
        f"{arch}.ssm.state_size": int(text["linear_key_head_dim"]),
        f"{arch}.ssm.group_count": int(text["linear_num_key_heads"]),
        f"{arch}.ssm.time_step_rank": int(text["linear_num_value_heads"]),
        f"{arch}.ssm.inner_size": int(text["linear_num_value_heads"]) * int(text["linear_value_head_dim"]),
        f"{arch}.embedding_length_per_layer_input": int(text["ple_embed_dim"]) // (
            (int(text["ngram_size"]) - 1) * int(text["heads_per_ngram"])),
        f"{arch}.ple.ngram_size": int(text["ngram_size"]),
        f"{arch}.ple.heads_per_ngram": int(text["heads_per_ngram"]),
        f"{arch}.ple.conv_kernel": int(text["ple_conv_kernel_size"]),
        f"{arch}.mtp.present": True,
        f"{arch}.mtp.block_count": int(text["mtp_num_hidden_layers"]),
        f"{arch}.tokenizer.eog_token_ids": list(generation["eos_token_id"]),
        f"{arch}.source.config_sha256": sha256_file(model_dir / "config.json"),
        f"{arch}.source.index_sha256": sha256_file(model_dir / "model.safetensors.index.json"),
        f"{arch}.source.license_sha256": sha256_file(model_dir / "LICENSE"),
        f"{arch}.source.gguf_map_sha256": sha256_file(source_map_path),
    }
    if ple:
        custom[f"{arch}.ple.layers"] = [int(ple["ple_checkpoint_layer_zero_based"])]
        custom[f"{arch}.ple.layer_multipliers"] = ("u64array", list(ple["layer_multipliers"]))
        custom[f"{arch}.ple.head_offsets"] = ("u64array", list(ple["per_head_offsets"]))
        custom[f"{arch}.ple.head_vocab_sizes"] = (
            "u64array", list(ple["per_head_vocabulary_sizes"]))
    for key, value in custom.items():
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint64(key, value) if value > 0xFFFFFFFF else writer.add_uint32(key, value)
        elif isinstance(value, tuple) and value[0] == "u64array":
            writer.add_key_value(key, value[1], GGUFValueType.ARRAY,
                                 sub_type=GGUFValueType.UINT64)
        elif isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        else:
            raise TypeError(f"unsupported metadata value {key}: {type(value)}")


def add_tokenizer(writer, model_dir: Path) -> None:
    from gguf import TokenType

    config = json.loads((model_dir / "config.json").read_text())
    generation = json.loads((model_dir / "generation_config.json").read_text())
    compat = model_dir / "tokenizer-compat"
    tokenizer = json.loads((compat / "tokenizer.json").read_text())
    vocab_size = int(config["text_config"]["vocab_size"])
    reverse = {token_id: token for token, token_id in tokenizer["model"]["vocab"].items()}
    # tokenizer.json's added_tokens live outside model.vocab: without this
    # merge every special control (<|endoftext|>, <|im_start|>, <|im_end|>,
    # tool and vision markers) is written as an UNUSED placeholder and the
    # artifact cannot render a chat turn.
    for row in tokenizer.get("added_tokens", []):
        reverse[int(row["id"])] = row["content"]
    added = {int(row["id"]): row for row in tokenizer.get("added_tokens", [])}
    tokens: list[str] = []
    token_types: list[int] = []
    for token_id in range(vocab_size):
        token = reverse.get(token_id)
        if token is None:
            tokens.append(f"[UNUSED_{token_id}]")
            token_types.append(TokenType.UNUSED)
        else:
            tokens.append(token)
            if token_id in added:
                token_types.append(
                    TokenType.CONTROL if added[token_id].get("special") else TokenType.USER_DEFINED
                )
            else:
                token_types.append(TokenType.NORMAL)
    merges = tokenizer["model"]["merges"]
    if merges and not isinstance(merges[0], str):
        merges = [" ".join(pair) for pair in merges]
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen4")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(int(generation["bos_token_id"]))
    writer.add_eos_token_id(int(generation["eos_token_id"][0]))
    writer.add_pad_token_id(int(generation["pad_token_id"]))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_chat_template((compat / "chat_template.jinja").read_text())


def materialize_source(row, store):
    """Read a source row, slice it, and reshape when the target differs.

    The vendored converter only slices; the 35B needs a reshape for the
    ALLOW_RESHAPE norms (1-D [n_embd*hc] to [hc, n_embd] torch order) and
    the conv 3-D to 2-D squeeze. Element counts must match exactly.
    """
    tensor = store.load(row["source_name"])
    if list(tensor.shape) != row["source_shape"]:
        raise ValueError(
            f"{row['source_name']}: loaded {list(tensor.shape)} != {row['source_shape']}")
    source_slice = row.get("source_slice")
    if source_slice is not None:
        index = [slice(None)] * tensor.ndim
        axis = int(source_slice["axis"])
        index[axis] = slice(int(source_slice["start"]), int(source_slice["stop"]))
        tensor = tensor[tuple(index)]
    if list(tensor.shape) != row["shape"]:
        count = 1
        for dim in row["shape"]:
            count *= int(dim)
        if int(tensor.numel()) != count:
            raise ValueError(
                f"{row['name']}: {list(tensor.shape)} cannot reshape to {row['shape']}")
        tensor = tensor.reshape(row["shape"])
    return tensor.contiguous()


def main() -> int:
    global PLE_PLAN
    # The vendored converter expects the fork's ds4/gguf-tools layout;
    # this repository builds the same library at <root>/gguf-tools.
    os.environ.setdefault(
        "DS4_QUANTS_LIBRARY", str(ROOT.parents[1] / "gguf-tools" / "libds4quants.so")
    )
    argv = sys.argv
    if "--ple-plan" in argv:
        index = argv.index("--ple-plan")
        PLE_PLAN = argv[index + 1]
        del argv[index:index + 2]
    upstream = load_upstream()
    upstream.materialize_source = materialize_source
    license_sha = sha256_file(Path(argv[argv.index("--model-dir") + 1]) / "LICENSE")
    upstream.SOURCE_REPO = SOURCE_REPO
    upstream.SOURCE_REVISION = SOURCE_REVISION
    upstream.SOURCE_LICENSE = SOURCE_LICENSE
    upstream.SOURCE_LICENSE_NAME = SOURCE_LICENSE_NAME
    upstream.SOURCE_LICENSE_URL = SOURCE_LICENSE_URL
    upstream.SOURCE_LICENSE_SHA256 = license_sha
    upstream.add_metadata = add_metadata
    upstream.add_tokenizer = add_tokenizer
    return upstream.main()


if __name__ == "__main__":
    raise SystemExit(main())
