#!/usr/bin/env python3
"""Build the Qwen4-35B-A3B main-GGUF source map.

Reads the pinned checkpoint metadata (config.json, model.safetensors.index.json
and a safetensors header cache) and emits the 911 GGUF tensors of the 35B text
artifact with their source tensors, torch shapes, slices, merges and target
quant types.

Torch shape order is the converter's order; gguf-py reverses it to GGML ne
order when writing. Three cases need the 35B parameterization layer:

- merge: the checkpoint has two tensors where the GGUF has one
  (qkv_gate = in_proj_qkv + in_proj_z, ssm_beta_alpha = in_proj_b + in_proj_a,
  hc down_inject = mix_down + block_inject, nextn eh_proj = fc_embedding +
  fc_hidden).  The first three merge on the torch out axis (0); eh_proj
  merges on the input axis (1) because one matmul reads the concatenated
  [embedding; hidden] vector.  The converter supports one source per row, so
  these rows point at staged tensors and carry a `staging` entry whose axis
  the staging script honours.
- reshape: a 1-D [n_embd*hc] norm is written as [hc, n_embd] so GGML ne is
  [n_embd, hc], the canonical form for the reference's ALLOW_RESHAPE tensors.
- slice: gate_up_proj is split into gate/up and index_qk_proj into q/k.

References: llama.cpp b12992 src/models/qwen4exp.cpp:258-334; the mapping
table and the open questions are in tools/qwen4_35b/README.md.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ARCH = "qwen4exp"
VARIANT = "MQ-Q4K-SSD-PLE-BF16"
SOURCE_REPO = "Qwen/Qwen4-35B-A3B"
SOURCE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

# GGML block writers used by the vendored ds4 quantizer: values per block,
# bytes per block.
QUANT_BLOCKS = {
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_0": (32, 34),
    "BF16": (1, 2),
    "F32": (1, 4),
    "I64": (1, 8),
}

F32_ROLES = {
    "norm", "bias", "state", "control", "router",
}


def row_bytes(qtype: str, ne0: int) -> int:
    values, size = QUANT_BLOCKS[qtype]
    if values > 1:
        if ne0 % values:
            raise SystemExit(f"{qtype} row width {ne0} is not a multiple of {values}")
        return (ne0 // values) * size
    return ne0 * size


def tensor_bytes(qtype: str, shape: list[int]) -> int:
    nrows = 1
    for dim in shape[:-1]:
        nrows *= dim
    return nrows * row_bytes(qtype, shape[-1])


def quant_of(gguf: str, role: str) -> str:
    if role in F32_ROLES and role != "router":
        return "F32"
    if gguf.endswith(".ffn_gate_inp.weight"):
        return "F32"  # router logits are kept exact
    if ".ffn_gate_inp_shexp." in gguf:
        return "F32"
    if role in {"hc", "conv"}:
        return "BF16"
    if ".ffn_gate_exps." in gguf or ".ffn_up_exps." in gguf or ".ffn_down_exps." in gguf:
        return "Q4_K"
    if role == "scalar":
        return "I64"
    return "Q8_0"


class Mapper:
    def __init__(self, config: dict, headers: dict):
        self.text = config["text_config"]
        self.headers = headers
        t = self.text
        self.n_layer = int(t["num_hidden_layers"])
        self.embd = int(t["hidden_size"])
        self.hc = int(t["hc_count"])
        self.hc_dim = self.embd * self.hc
        self.idx_q_dim = int(t["indexer_n_heads"]) * int(t["indexer_head_dim"])
        self.idx_dim = int(t["indexer_head_dim"])
        self.ff = int(t["moe_intermediate_size"])

    def src(self, name: str) -> dict:
        row = self.headers.get(name)
        if row is None:
            raise SystemExit(f"missing source tensor {name}")
        return row

    def layer_prefix(self, il: int) -> str:
        return "mtp.layers.0." if il == self.n_layer else f"model.language_model.layers.{il}."

    def main(self) -> list[dict]:
        rows: list[dict] = []

        def emit(gguf, sources, role, family, layer=None, reshape=None,
                 slices=None, merge=None, merge_axis=0):
            """sources: one name or a merge component list."""
            if merge:
                shaped = []
                for comp in merge:
                    meta = self.src(comp["name"])
                    shape = list(meta["shape"])
                    if comp.get("slice"):
                        axis = comp["slice"]["axis"]
                        shape[axis] = comp["slice"]["stop"] - comp["slice"]["start"]
                    shaped.append((meta, shape, comp))
                target = list(shaped[0][1])
                target[merge_axis] = sum(s[1][merge_axis] for s in shaped)
                dtype = shaped[0][0]["dtype"]
                staged = f"qwen4_staged.{gguf}"
                rows.append({
                    "name": gguf,
                    "source_name": staged,
                    "source_shape": target,
                    "shape": target,
                    "source_slice": None,
                    "source_shard": "staged.safetensors",
                    "target_types": {VARIANT: quant_of(gguf, role)},
                    "family": family, "layer": layer, "role": role,
                    "scope": "base", "physical_part": None,
                    "canonical_region": "A staged merge of checkpoint tensors",
                    "staging": {
                        "components": [
                            {
                                "name": c["name"],
                                "shard": m["shard"],
                                "slice": c.get("slice"),
                            }
                            for m, _, c in shaped
                        ],
                        "axis": merge_axis,
                        "source_dtypes": [m["dtype"] for m, _, c in shaped],
                    },
                })
                return
            name = sources
            meta = self.src(name)
            shape = list(meta["shape"])
            if reshape == "hc_norm":
                shape = [self.hc, self.embd]
            elif reshape == "squeeze_mid":
                if len(shape) != 3 or shape[1] != 1:
                    raise SystemExit(f"{gguf}: expected [dim,1,k], got {shape}")
                shape = [shape[0], shape[2]]
            elif reshape == "squeeze_first":
                if len(shape) != 2 or shape[0] != 1:
                    raise SystemExit(f"{gguf}: expected [1,dim], got {shape}")
                shape = [shape[1]]
            slice_spec = None
            if slices:
                slice_spec = slices
                axis = slice_spec["axis"]
                shape[axis] = slice_spec["stop"] - slice_spec["start"]
            rows.append({
                "name": gguf,
                "source_name": name,
                "source_shape": list(meta["shape"]),
                "shape": shape,
                "source_slice": slice_spec,
                "source_shard": meta["shard"],
                "target_types": {VARIANT: quant_of(gguf, role)},
                "family": family, "layer": layer, "role": role,
                "scope": "base", "physical_part": None,
                "canonical_region": "Qwen4-35B",
            })

        # Top-level.
        emit("token_embd.weight", "model.language_model.embed_tokens.weight",
             "matrix", "embedding")
        emit("output.weight", "lm_head.weight", "matrix", "lm_head")
        for gguf, comp in [
            ("output_hc_norm.weight", "hc_norm.weight"),
            ("output_hc_down.weight", "input_mix_weight_down.weight"),
            ("output_hc_up.weight", "input_mix_weight_up.weight"),
        ]:
            source = f"model.language_model.hyper_connection_mixer.{comp}"
            emit(gguf, source,
                 "hc" if comp != "hc_norm.weight" else "norm",
                 "hyper_connection_mixer",
                 reshape="hc_norm" if comp == "hc_norm.weight" else None)

        for il in range(self.n_layer + 1):
            prefix = self.layer_prefix(il)
            block = f"blk.{il}"
            full = il >= self.n_layer or (il % int(self.text["full_attention_interval"]) ==
                                          int(self.text["full_attention_interval"]) - 1)
            # Hyper-connections.
            emit(f"{block}.hc_attn_norm.weight", prefix + "attn_hyper_connection.hc_norm.weight",
                 "norm", "attention_hyper_connection", il, reshape="hc_norm")
            emit(f"{block}.hc_attn_up.weight", prefix + "attn_hyper_connection.input_mix_weight_up.weight",
                 "hc", "attention_hyper_connection", il)
            emit(f"{block}.hc_attn_down_inject.weight", None,
                 "hc", "attention_hyper_connection", il,
                 merge=[
                     {"name": prefix + "attn_hyper_connection.input_mix_weight_down.weight"},
                     {"name": prefix + "attn_hyper_connection.block_inject_weight.weight"},
                 ])
            emit(f"{block}.hc_ffn_norm.weight", prefix + "mlp_hyper_connection.hc_norm.weight",
                 "norm", "mlp_hyper_connection", il, reshape="hc_norm")
            emit(f"{block}.hc_ffn_up.weight", prefix + "mlp_hyper_connection.input_mix_weight_up.weight",
                 "hc", "mlp_hyper_connection", il)
            emit(f"{block}.hc_ffn_down_inject.weight", None,
                 "hc", "mlp_hyper_connection", il,
                 merge=[
                     {"name": prefix + "mlp_hyper_connection.input_mix_weight_down.weight"},
                     {"name": prefix + "mlp_hyper_connection.block_inject_weight.weight"},
                 ])
            if full:
                emit(f"{block}.attn_q.weight", prefix + "self_attn.q_proj.weight",
                     "matrix", "qsa", il)
                emit(f"{block}.attn_k.weight", prefix + "self_attn.k_proj.weight",
                     "matrix", "qsa", il)
                emit(f"{block}.attn_v.weight", prefix + "self_attn.v_proj.weight",
                     "matrix", "qsa", il)
                emit(f"{block}.attn_output.weight", prefix + "self_attn.o_proj.weight",
                     "matrix", "qsa", il)
                emit(f"{block}.attn_q_norm.weight", prefix + "self_attn.q_norm.weight",
                     "norm", "qsa", il)
                emit(f"{block}.attn_k_norm.weight", prefix + "self_attn.k_norm.weight",
                     "norm", "qsa", il)
                emit(f"{block}.indexer.q_proj.weight",
                     prefix + "self_attn.indexer.index_qk_proj.weight",
                     "matrix", "qsa", il,
                     slices={"axis": 0, "start": 0, "stop": self.idx_q_dim})
                emit(f"{block}.indexer.k_proj.weight",
                     prefix + "self_attn.indexer.index_qk_proj.weight",
                     "matrix", "qsa", il,
                     slices={"axis": 0, "start": self.idx_q_dim,
                             "stop": self.idx_q_dim + self.idx_dim})
                emit(f"{block}.indexer.q_norm.weight",
                     prefix + "self_attn.indexer.q_layernorm.weight",
                     "norm", "qsa", il)
                emit(f"{block}.indexer.k_norm.weight",
                     prefix + "self_attn.indexer.k_layernorm.weight",
                     "norm", "qsa", il)
            else:
                emit(f"{block}.attn_qkv_gate.weight", None,
                     "matrix", "linear_attn", il,
                     merge=[
                         {"name": prefix + "linear_attn.in_proj_qkv.weight"},
                         {"name": prefix + "linear_attn.in_proj_z.weight"},
                     ])
                emit(f"{block}.ssm_conv1d.weight", prefix + "linear_attn.conv1d.weight",
                     "conv", "linear_conv", il, reshape="squeeze_mid")
                emit(f"{block}.ssm_dt.bias", prefix + "linear_attn.dt_bias",
                     "state", "linear_state", il)
                emit(f"{block}.ssm_a", prefix + "linear_attn.A_log",
                     "state", "linear_state", il)
                emit(f"{block}.ssm_beta_alpha.weight", None,
                     "matrix", "linear_state", il,
                     merge=[
                         {"name": prefix + "linear_attn.in_proj_b.weight"},
                         {"name": prefix + "linear_attn.in_proj_a.weight"},
                     ])
                emit(f"{block}.ssm_norm.weight", prefix + "linear_attn.norm.weight",
                     "norm", "linear_norm", il)
                emit(f"{block}.ssm_out.weight", prefix + "linear_attn.out_proj.weight",
                     "matrix", "linear_projection", il)
            emit(f"{block}.ffn_gate_inp.weight", prefix + "mlp.gate.weight",
                 "router", "router", il)
            emit(f"{block}.ffn_gate_inp_shexp.weight", prefix + "mlp.shared_expert_gate.weight",
                 "control", "shared_expert_gate", il, reshape="squeeze_first")
            emit(f"{block}.ffn_gate_exps.weight", prefix + "mlp.experts.gate_up_proj",
                 "matrix", "routed_gate_up", il,
                 slices={"axis": 1, "start": 0, "stop": self.ff})
            emit(f"{block}.ffn_up_exps.weight", prefix + "mlp.experts.gate_up_proj",
                 "matrix", "routed_gate_up", il,
                 slices={"axis": 1, "start": self.ff, "stop": 2 * self.ff})
            emit(f"{block}.ffn_down_exps.weight", prefix + "mlp.experts.down_proj",
                 "matrix", "routed_down", il)
            emit(f"{block}.ffn_gate_shexp.weight", prefix + "mlp.shared_expert.gate_proj.weight",
                 "matrix", "shared_expert", il)
            emit(f"{block}.ffn_up_shexp.weight", prefix + "mlp.shared_expert.up_proj.weight",
                 "matrix", "shared_expert", il)
            emit(f"{block}.ffn_down_shexp.weight", prefix + "mlp.shared_expert.down_proj.weight",
                 "matrix", "shared_expert", il)
            if il == int(self.text["ple_layer_ids"][0]) - 1:
                ple = prefix + "ple."
                emit(f"{block}.ple_key.weight", ple + "key_proj.weight",
                     "matrix", "ple", il)
                emit(f"{block}.ple_value.weight", ple + "value_proj.weight",
                     "matrix", "ple", il)
                emit(f"{block}.ple_norm_key.weight", ple + "norm_key.weight",
                     "norm", "ple", il, reshape="hc_norm")
                emit(f"{block}.ple_norm_query.weight", ple + "norm_query.weight",
                     "norm", "ple", il, reshape="hc_norm")
                emit(f"{block}.ple_norm_conv.weight", ple + "norm_conv.weight",
                     "norm", "ple", il, reshape="hc_norm")
                emit(f"{block}.ple_conv1d.weight", ple + "conv1d.weight",
                     "conv", "ple", il)
            if il == self.n_layer:
                emit(f"{block}.nextn.eh_proj.weight", None,
                     "matrix", "nextn", il,
                     merge=[
                         {"name": "mtp.fc_embedding.weight"},
                         {"name": "mtp.fc_hidden.weight"},
                     ], merge_axis=1)
                emit(f"{block}.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight",
                     "norm", "nextn", il)
                emit(f"{block}.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight",
                     "norm", "nextn", il, reshape="hc_norm")
                emit(f"{block}.nextn.hc_head_norm.weight",
                     "mtp.hyper_connection_mixer.hc_norm.weight",
                     "norm", "nextn", il, reshape="hc_norm")
                emit(f"{block}.nextn.hc_head_down.weight",
                     "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                     "hc", "nextn", il)
                emit(f"{block}.nextn.hc_head_up.weight",
                     "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                     "hc", "nextn", il)
        return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-dir", type=Path, required=True)
    parser.add_argument("--headers", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    config = json.loads((args.meta_dir / "config.json").read_text())
    headers = json.loads(args.headers.read_text())
    mapper = Mapper(config, headers)
    rows = mapper.main()

    fixture = [line.split()[0] for line in args.fixture.read_text().splitlines() if line.strip()]
    names = [row["name"] for row in rows]
    if sorted(names) != sorted(fixture):
        missing = sorted(set(fixture) - set(names))
        extra = sorted(set(names) - set(fixture))
        raise SystemExit(f"name mismatch: missing={missing[:5]} extra={extra[:5]}")
    if len(set(names)) != len(names):
        raise SystemExit("duplicate GGUF names")

    for row in rows:
        row["bytes_by_variant"] = {
            VARIANT: tensor_bytes(row["target_types"][VARIANT], row["shape"])
        }

    staged = [row for row in rows if "staging" in row]
    counts: dict[str, int] = {}
    payload = 0
    for row in rows:
        qtype = row["target_types"][VARIANT]
        counts[qtype] = counts.get(qtype, 0) + 1
        payload += row["bytes_by_variant"][VARIANT]

    print(f"tensors={len(rows)} staged_merges={len(staged)} payload={payload/2**30:.3f} GiB")
    print(f"types={dict(sorted(counts.items()))}")
    for row in staged:
        print(f"  stage {row['name']} shape={row['shape']} "
              f"components={[c['name'] for c in row['staging']['components']]}")

    if args.out:
        doc = {
            "schema_version": 1,
            "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION},
            "architecture": ARCH,
            "variants": [VARIANT],
            "gguf_tensor_count": len(rows),
            "logical_parameters": sum(
                int(math.prod(meta["shape"]))
                for meta in headers.values()
            ),
            "tensors": rows,
            "external_artifacts": {
                "ple": {
                    "storage": "ssd_backed_bounded_page_cache",
                    "dtype": "BF16",
                    "alignment": 4096,
                    "manifest": "ple/ple-manifest.json",
                    "resident": False,
                }
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
