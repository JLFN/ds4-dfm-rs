#!/usr/bin/env python3
"""Convert the MQ-Q4K backbone GGUF into a Strata trunk view (Strata v0.2.28, qwen4exp engine).

Strata's GGUF path reads Unsloth's llama.cpp-converted file through a "trunk view" written by its own
tools/qwen4_split_gguf.py. This script writes the same trunk view, tensor for tensor, but with the MQ-Q4K weights:

    <strata>/control/python/bin/python3 -I convert_to_strata.py \
        --strata-control <strata>/control \
        --mq    MQ-Q4K-SSD-PLE-BF16/Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16-00001-of-00001.gguf \
        --reference Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
        --out   trunk40-MQ-Q4K.gguf

Run it with Strata Control's own Python: it imports Strata's GGUF library and the merged-tensor table from
qwen4_split_gguf.py, so the split is the release's.

What it does
  * Metadata comes from the reference file (unsloth/Qwen4-35B-A3B-GGUF, UD-IQ4_XS shard 1): the same model and
    vocabulary, and the keys Strata reads (attention.compress_ratios, ple.*_token_id), which the MQ file does not
    carry. block_count is cut to the 40-layer trunk exactly as qwen4_split_gguf.py does.
  * Tensor data comes from the MQ file, for every tensor, in the reference's order, names and shapes:
      - quantized tensors and BF16 matrices keep their type and bytes; the merged tensors (attn_qkv_gate,
        ssm_beta_alpha, hc_*_down_inject) are split into byte-exact row slices like qwen4_split_gguf.py;
      - small float tensors take the reference's shape and float type (norms [2048, 4] -> [8192], ssm_conv1d
        BF16 -> F32); every such conversion is checked to be exact, and ple_conv1d stays BF16 where F16 would round.
  * Three conventions differ between the ds4 converter (Hugging Face layout) and llama.cpp, which Strata follows:
      - RMSNorm weights: HF w, llama.cpp 1 + w (hc_attn/hc_ffn, attn_q/k, indexer q/k, ple and output_hc norms);
      - ssm_a: HF A_log, llama.cpp -exp(A_log);
      - linear-attention value heads: HF groups them by key head, llama.cpp interleaves them, so llama.cpp head i
        is HF head (i % groups) * (v_heads / groups) + i // groups. Whole rows or whole quant blocks move, so the
        quantized bytes are unchanged (attn_qkv v rows, attn_gate, ssm_alpha/beta, ssm_dt, ssm_a, ssm_conv1d
        v channels, ssm_out column blocks).
  * blk.40 (the MTP block) and per_layer_token_embd (the PLE table) are left out, as in qwen4_split_gguf.py: Strata
    builds its own drafter and reads the PLE table with --ple-gguf.

verify_against_reference.py checks the result tensor by tensor against the reference trunk view.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

NORMS = ('hc_attn_norm.weight', 'hc_ffn_norm.weight', 'attn_q_norm.weight', 'attn_k_norm.weight', 'ple_norm_conv.weight',
         'ple_norm_key.weight', 'ple_norm_query.weight', 'indexer.k_norm.weight', 'indexer.q_norm.weight',
         'output_hc_norm.weight')


class Heads:
    """The linear-attention value-head reordering, from the model's metadata."""

    def __init__(self, meta):
        p = 'qwen4exp.'
        self.v_heads = int(meta[p + 'ssm.time_step_rank'])
        self.groups = int(meta[p + 'ssm.group_count'])
        self.head_v = int(meta[p + 'ssm.inner_size']) // self.v_heads
        r = self.v_heads // self.groups
        self.perm = np.array([(i % self.groups) * r + i // self.groups for i in range(self.v_heads)])

    def take(self, arr, axis, start, unit):
        """arr with v_heads blocks of `unit` along `axis` from `start`, from HF order to llama.cpp order."""
        idx = np.arange(arr.shape[axis])
        idx[start:start + self.v_heads * unit] = np.concatenate(
            [np.arange(start + h * unit, start + (h + 1) * unit) for h in self.perm])
        return np.ascontiguousarray(np.take(arr, idx, axis=axis))


def kind(name):
    return name.split('.', 2)[2] if name.startswith('blk.') else name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--strata-control', required=True, help="Strata's control/ folder (tools/ inside it)")
    ap.add_argument('--mq', required=True, help='Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16-00001-of-00001.gguf')
    ap.add_argument('--reference', required=True, help='Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf (metadata, order, shapes)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.strata_control) / 'tools'))
    from _paths import gguf_lib
    from qwen4_split_gguf import merged_splits
    gguf = gguf_lib()
    Q = gguf.GGMLQuantizationType
    floats = {Q.F32, Q.F16, Q.BF16}

    def as_float32(t):
        raw = np.ascontiguousarray(t.data).reshape(-1).view(np.uint8)
        if t.tensor_type == Q.F32:
            return raw.view(np.float32)
        if t.tensor_type == Q.F16:
            return raw.view(np.float16).astype(np.float32)
        if t.tensor_type == Q.BF16:
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        raise ValueError(t.tensor_type)

    def exact(values, qtype, name):
        if qtype == Q.F32:
            return values.astype(np.float32)
        if qtype == Q.F16:
            out = values.astype(np.float16)
            if not np.array_equal(out.astype(np.float32), values):
                return None
            return out
        raise SystemExit(f'{name}: no exact conversion to {qtype.name}')

    ref = gguf.GGUFReader(a.reference)
    mq = gguf.GGUFReader(a.mq)
    mq_tensors = {t.name: t for t in mq.tensors}
    meta = {k: f.contents() for k, f in ref.fields.items() if not k.startswith('GGUF.')}
    for r, label in ((meta, 'reference'), ({k: f.contents() for k, f in mq.fields.items() if k == 'general.architecture'}, 'MQ')):
        if r.get('general.architecture') != 'qwen4exp':
            raise SystemExit(f'the {label} file is not a qwen4exp GGUF')
    p = 'qwen4exp.'
    trunk = int(meta[p + 'block_count']) - int(meta.get(p + 'nextn_predict_layers', 0) or 0)
    splits = merged_splits(meta)
    heads = Heads(meta)
    drop = 'blk.%d.' % trunk
    ref_names = {t.name for t in ref.tensors}

    def fix_values(name, values, linear):
        k = kind(name)
        if k in NORMS:
            values = values + np.float32(1)
        if linear and k == 'ssm_a':
            values = heads.take(-np.exp(values.astype(np.float64)).astype(np.float32), 0, 0, 1)
        if linear and k == 'ssm_dt.bias':
            values = heads.take(values, 0, 0, 1)
        if linear and k == 'ssm_conv1d.weight':
            values = heads.take(values, 0, values.shape[0] - heads.v_heads * heads.head_v, heads.head_v)
        return values

    def fix_rows(name, rows, linear):
        if not linear:
            return rows
        k = kind(name)
        if k in ('ssm_alpha.weight', 'ssm_beta.weight'):
            return heads.take(rows, 0, 0, 1)
        if k == 'attn_gate.weight':
            return heads.take(rows, 0, 0, heads.head_v)
        if k == 'attn_qkv.weight':
            return heads.take(rows, 0, rows.shape[0] - heads.v_heads * heads.head_v, heads.head_v)
        if k == 'ssm_out.weight':
            if rows.shape[1] % heads.v_heads:
                raise SystemExit(f'{name}: {rows.shape[1]} row bytes do not split into {heads.v_heads} heads')
            return heads.take(rows.reshape(rows.shape[0], heads.v_heads, -1), 1, 0, 1).reshape(rows.shape)
        return rows

    def needs_values(name, linear):
        k = kind(name)
        return k in NORMS or (linear and k in ('ssm_a', 'ssm_dt.bias', 'ssm_conv1d.weight'))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(a.out, arch='qwen4exp')
    w.data_alignment = ref.alignment
    for key, f in ref.fields.items():
        if key.startswith('GGUF.') or key == 'general.architecture' or key.startswith('split.'):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + 'block_count':
            val = trunk
        elif key == p + 'nextn_predict_layers':
            continue
        elif key in (p + 'attention.compress_ratios', p + 'attention.recurrent_layers'):
            val = list(val)[:trunk]
        elif key == 'general.name':
            val = 'Qwen4-35B-A3B MQ-Q4K for Strata'
        w.add_key_value(key, val, vtype, subtype)

    count = {'kept': 0, 'split': 0, 'converted': 0, 'reordered': 0}
    for rt in ref.tensors:
        n = rt.name
        if n.startswith(drop) or n == 'per_layer_token_embd.weight':
            continue
        t = mq_tensors[n]
        rshape = [int(x) for x in rt.shape]
        mshape = [int(x) for x in t.shape]
        if int(np.prod(rshape)) != int(np.prod(mshape)):
            raise SystemExit(f'{n}: {mshape} vs reference {rshape}')
        layer = n.split('.')[1] if n.startswith('blk.') else None
        linear = layer is not None and f'blk.{layer}.ssm_a' in ref_names
        if t.tensor_type in floats and rt.tensor_type in floats and rt.tensor_type != Q.BF16 \
                and (t.tensor_type != rt.tensor_type or mshape != rshape or needs_values(n, linear)):
            fixed = fix_values(n, as_float32(t).reshape(list(reversed(rshape))), linear).reshape(-1)
            values = exact(fixed, rt.tensor_type, n)
            if values is None:
                # BF16 -> F16 would round: keep the BF16 values in the reference's shape (Strata reads BF16 here too).
                if t.tensor_type != Q.BF16 or needs_values(n, linear):
                    raise SystemExit(f'{n}: no exact conversion to {rt.tensor_type.name}')
                raw = np.ascontiguousarray(t.data).reshape(-1).view(np.uint8)
                w.add_tensor(n, raw.reshape(list(reversed(rshape))[:-1] + [rshape[0] * 2]), raw_dtype=Q.BF16)
            else:
                w.add_tensor(n, values.reshape(list(reversed(rshape))), raw_dtype=rt.tensor_type)
            count['converted'] += 1
            continue
        if mshape != rshape:
            raise SystemExit(f'{n}: shape {mshape} vs reference {rshape} for {t.tensor_type.name}; not handled')
        data, qtype = t.data, t.tensor_type
        if n in splits:
            rows = rshape[1]
            row_bytes = data.nbytes // rows
            flat = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
            for name, r0, r1 in splits[n]:
                part = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                fixed = fix_rows(name, part, linear)
                count['reordered'] += fixed is not part
                w.add_tensor(name, fixed, raw_dtype=qtype)
                count['split'] += 1
        else:
            arr = np.ascontiguousarray(data)
            rows2d = arr.reshape(-1, arr.shape[-1])
            fixed = fix_rows(n, rows2d, linear)
            count['reordered'] += fixed is not rows2d
            w.add_tensor(n, fixed.reshape(arr.shape), raw_dtype=qtype)
            count['kept'] += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: {count['kept']} kept, {count['split']} split parts, {count['converted']} small float tensors "
          f"converted exactly, {count['reordered']} head-reordered; trunk {trunk} layers")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
