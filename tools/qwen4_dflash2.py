#!/usr/bin/env python3
"""Convert RadixArk/Qwen4-35B-A3B-Dflash2 (BF16 safetensors) into the GGUF
the Qwen4 engine drafts with.

The drafter is a five-layer causal GQA block model over the target's hidden
taps (z-lab dflash, DFlash2DraftModel).  It ships no token embedding and no
output head: both are the target's, so the file carries only the draft trunk
and the selector.

Layouts: matrices Q8_0 (llama.cpp's 32-input blocks), norms and conv base
kernels F32 (the device kernel reads them as floats), the selector codebooks
BF16 (the host reads their rows), the selector projection Q8_0.  HF [out, in]
order becomes GGUF [in, out]; a 1-D tensor keeps its HF order.

  qwen4_dflash2.py SRC_DIR OUT.gguf [--revision SHA]

Source checked in this session: config.json and model.safetensors of
RadixArk/Qwen4-35B-A3B-Dflash2 (81 tensors, 790,326,352 bytes, sha256
50dd263e...); no tensor is renamed, so the file's names match the HF ones.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

ALIGN = 32
F32, Q8_0, BF16, U32 = 0, 8, 30, 4
U32_META, F32_META, STRING, BOOL = 4, 6, 8, 7
QK = 32

# Metadata the engine binds against; values come from the checkpoint's own
# config.json and dflash_config block, never from a constant table.
ARCH = "qwen4_dflash2"


def string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def meta_value(typ, val):
    if typ == STRING:
        return string(val)
    if typ == BOOL:
        return struct.pack('<B', 1 if val else 0)
    if typ == U32_META:
        return struct.pack('<I', val)
    if typ == F32_META:
        return struct.pack('<f', val)
    raise ValueError(typ)


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def safetensors(path):
    with path.open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        head = json.loads(f.read(n))
    head.pop('__metadata__', None)
    return 8 + n, head


def bf16_to_f32(raw, shape):
    bits = np.frombuffer(raw, dtype='<u2').astype('<u4') << 16
    return bits.view('<f4').reshape(shape)


def q8_0(x):
    rows, cols = x.shape
    assert cols % QK == 0, cols
    blocks = x.reshape(rows, cols // QK, QK)
    d = np.abs(blocks).max(axis=-1, keepdims=True) / 127.0
    q = np.where(d > 0, np.round(blocks / np.where(d > 0, d, 1)), 0).clip(-127, 127).astype('<i1')
    out = np.empty((rows, cols // QK), dtype=[('d', '<f2'), ('q', '<i1', QK)])
    out['d'] = d[..., 0].astype('<f2')
    out['q'] = q
    return out.tobytes()


def type_of(name, shape):
    # The conv base kernels are read as floats by the device conv kernel
    # (their dynamic partner arrives as a projection), like Beam's.
    if name.endswith('_codebook'):
        return BF16
    if name.endswith('.weight') and len(shape) == 2:
        return Q8_0
    return F32


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--revision', default='162f0a55c9d0649a91eaf7d4514df15f6c5c95c8')
    a = p.parse_args()
    cfg = json.loads((a.src / 'config.json').read_text())
    df = cfg['dflash_config']
    st = a.src / 'model.safetensors'
    with st.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    base, head = safetensors(st)
    hidden = cfg['hidden_size']
    taps = df['target_layer_ids']
    assert len(taps) == 5, taps
    assert head['fc.weight']['shape'] == [hidden, len(taps) * hidden], head['fc.weight']['shape']
    assert head['candidate_selector.hidden_projection.weight']['shape'][1] == hidden
    assert head['candidate_selector.predecessor_codebook']['shape'] == [cfg['vocab_size'], df['selector_rank']]

    # fc accumulates one input block per tapped layer, so the engine binds it
    # as five [hidden, hidden] matrices (Beam's DFlash2 conversion does the
    # same): fc.k reads the k-th target tap.
    fc = head.pop('fc.weight')
    assert fc['shape'] == [hidden, len(taps) * hidden], fc['shape']
    for k in range(len(taps)):
        head[f'fc.{k}.weight'] = {'dtype': 'BF16', 'shape': [hidden, hidden], 'fc': (fc, k)}
    names = sorted(head)
    entries, offset = [], 0
    for name in names:
        shape, dtype = head[name]['shape'], head[name]['dtype']
        assert dtype == 'BF16', (name, dtype)
        typ = type_of(name, shape)
        count = int(np.prod(shape))
        nbytes = count // QK * 34 if typ == Q8_0 else count * (2 if typ == BF16 else 4)
        entries.append({'name': name, 'shape': shape, 'typ': typ, 'off': offset, 'bytes': nbytes})
        offset = align(offset + nbytes)

    meta = {
        'general.architecture': (STRING, ARCH),
        'general.name': (STRING, 'Qwen4-35B-A3B-Dflash2'),
        'general.license': (STRING, 'apache-2.0'),
        'general.source.repo': (STRING, 'RadixArk/Qwen4-35B-A3B-Dflash2'),
        'general.source.revision': (STRING, a.revision),
        'general.source.sha256': (STRING, digest),
        'general.alignment': (U32_META, ALIGN),
        f'{ARCH}.block_count': (U32_META, cfg['num_hidden_layers']),
        f'{ARCH}.embedding_length': (U32_META, cfg['hidden_size']),
        f'{ARCH}.feed_forward_length': (U32_META, cfg['intermediate_size']),
        f'{ARCH}.attention.head_count': (U32_META, cfg['num_attention_heads']),
        f'{ARCH}.attention.head_count_kv': (U32_META, cfg['num_key_value_heads']),
        f'{ARCH}.attention.key_length': (U32_META, cfg['head_dim']),
        f'{ARCH}.attention.sliding_window': (U32_META, cfg['sliding_window']),
        f'{ARCH}.attention.layer_norm_rms_epsilon': (F32_META, cfg['rms_norm_eps']),
        f'{ARCH}.rope.freq_base': (F32_META, float(cfg['rope_theta'])),
        f'{ARCH}.vocab_size': (U32_META, cfg['vocab_size']),
        f'{ARCH}.block_size': (U32_META, df['block_size']),
        f'{ARCH}.mask_token_id': (U32_META, df['mask_token_id']),
        f'{ARCH}.conv_kernel_size': (U32_META, df['conv_kernel_size']),
        f'{ARCH}.conv_group_size': (U32_META, df['conv_group_size']),
        f'{ARCH}.selector_rank': (U32_META, df['selector_rank']),
        f'{ARCH}.selector_top_k': (U32_META, df['selector_top_k']),
        f'{ARCH}.output_multiplier': (F32_META, float(df['output_multiplier'])),
        f'{ARCH}.attention.causal': (BOOL, bool(cfg['is_causal'])),
        f'{ARCH}.target_layers': (STRING, ','.join(str(i) for i in taps)),
        f'{ARCH}.target_hidden_size': (U32_META, hidden),
    }
    out = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(entries), len(meta)))
    for key, (typ, val) in meta.items():
        out += string(key) + struct.pack('<I', typ) + meta_value(typ, val)
    for e in entries:
        dims = list(reversed(e['shape']))
        out += string(e['name']) + struct.pack('<I', len(dims)) + struct.pack('<' + 'Q' * len(dims), *dims)
        out += struct.pack('<IQ', e['typ'], e['off'])
    out += bytes(align(len(out)) - len(out))
    with st.open('rb') as src, a.out.open('wb') as dst:
        dst.write(out)
        for e in entries:
            whole, k = head[e['name']].get('fc', (head[e['name']], None))
            begin, end = whole['data_offsets']
            src.seek(base + begin)
            raw = src.read(end - begin)
            if k is not None:
                block = bf16_to_f32(raw, whole['shape'])[:, k * hidden:(k + 1) * hidden]
                data = q8_0(np.ascontiguousarray(block))
            elif e['typ'] == Q8_0:
                data = q8_0(bf16_to_f32(raw, e['shape']))
            elif e['typ'] == F32:
                data = bf16_to_f32(raw, (-1,)).tobytes()
            else:
                data = raw
            assert len(data) == e['bytes'], (e['name'], len(data), e['bytes'])
            dst.write(data)
            dst.write(bytes(align(e['bytes']) - e['bytes']))
    result = {
        'out': str(a.out),
        'tensors': len(entries),
        'bytes': a.out.stat().st_size,
        'source_sha256': digest,
        'revision': a.revision,
        'target_layers': taps,
        'block_size': df['block_size'],
    }
    print(json.dumps(result))


if __name__ == '__main__':
    main()
