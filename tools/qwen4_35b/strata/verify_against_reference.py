#!/usr/bin/env python3
"""Compare the converted trunk with the reference trunk tensor by tensor.

The reference is the trunk view Strata's own tool writes for Unsloth's file (same model, another quantization):

    <strata>/control/python/bin/python3 -I <strata>/control/tools/qwen4_split_gguf.py \
        --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out trunk40-UD-IQ4_XS.gguf
    <strata>/control/python/bin/python3 -I verify_against_reference.py --strata-control <strata>/control \
        --reference trunk40-UD-IQ4_XS.gguf --candidate trunk40-MQ-Q4K.gguf

Names and shapes must match exactly. Values are compared after dequantization (the first 4 experts of each expert stack
and the first 4,096 rows of token_embd and output, everything else whole); a convention left unconverted shows as a
correlation far below 1, while two quantizations of the same weights stay above 0.99. Exits 1 if any kind is below.
"""
import argparse
import collections
import re
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--strata-control', required=True)
    ap.add_argument('--reference', required=True)
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--min-corr', type=float, default=0.99)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.strata_control) / 'tools'))
    from _paths import gguf_lib
    gguf = gguf_lib()
    Q = gguf.GGMLQuantizationType

    def values(t):
        data = np.ascontiguousarray(t.data)
        data = data.reshape(-1, data.shape[-1])
        if len(t.shape) == 3:
            data = data[:4 * int(t.shape[1])]
        elif t.name in ('token_embd.weight', 'output.weight'):
            data = data[:4096]
        if t.tensor_type == Q.BF16:
            return (data.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        if t.tensor_type in (Q.F32, Q.F16):
            return data.reshape(-1).view(np.float32 if t.tensor_type == Q.F32 else np.float16).astype(np.float32)
        return gguf.quants.dequantize(data, t.tensor_type).astype(np.float32).reshape(-1)

    ref = {t.name: t for t in gguf.GGUFReader(a.reference).tensors}
    cand = {t.name: t for t in gguf.GGUFReader(a.candidate).tensors}
    if set(ref) != set(cand):
        print('tensor names differ:', sorted(set(ref) ^ set(cand))[:10])
        return 1
    kinds = collections.defaultdict(list)
    for n in ref:
        if [int(x) for x in ref[n].shape] != [int(x) for x in cand[n].shape]:
            print('shape differs:', n, list(ref[n].shape), list(cand[n].shape))
            return 1
        x, y = values(ref[n]), values(cand[n])
        rel = float(np.abs(x - y).mean() / (np.abs(x).mean() + 1e-12))
        if x.std() > 0 and y.std() > 0:
            corr = float(np.corrcoef(x, y)[0, 1])
        else:
            corr = 1.0 if np.allclose(x, y) else 0.0
        kinds[re.sub(r'blk\.\d+\.', '', n)].append((corr, rel, ref[n].tensor_type.name, cand[n].tensor_type.name, bool(np.isfinite(y).all())))
    bad = 0
    print(f'{"":3s} {"tensor kind":32s} {"n":>4s} {"min corr":>9s} {"max rel":>8s}  types (reference -> candidate)')
    for k, rows in sorted(kinds.items(), key=lambda kv: min(r[0] for r in kv[1])):
        corr, _, rt, ct, _ = min(rows)
        ok = corr >= a.min_corr and all(r[4] for r in rows)
        bad += not ok
        print(f'{"ok " if ok else "BAD"} {k:32s} {len(rows):4d} {corr:9.5f} {max(r[1] for r in rows):8.4f}  {rt} -> {ct}')
    print(f'{len(ref)} tensors, {len(kinds)} kinds: ' + ('all within quantization noise' if not bad else f'{bad} kinds off'))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
