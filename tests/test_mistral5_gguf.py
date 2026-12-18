#!/usr/bin/env python3
"""Model-free GGUF contract test for gguf-tools/mistral5_convert.py.

Builds libds4quants.so, runs the converter for the synthetic Mini and vision
fixtures, parses the emitted GGUF header with stdlib only, and checks the
metadata, tensor inventory, quantization types and reference logit size.
"""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "gguf-tools" / "mistral5_convert.py"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

QTYPE_F32 = 0
QTYPE_Q8_0 = 8
QTYPE_BF16 = 30
QTYPE_MXFP4 = 39

QTYPE_BY_NAME = {"f32": QTYPE_F32, "bf16": QTYPE_BF16, "q8_0": QTYPE_Q8_0, "mxfp4": QTYPE_MXFP4}
QTYPE_LAYOUT = {
    QTYPE_F32: (1, 4),
    QTYPE_Q8_0: (32, 34),
    QTYPE_BF16: (1, 2),
    QTYPE_MXFP4: (32, 17),
}

KV_TYPE_FMT = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}

MINI_PATTERN = "M-M*EMEM-"
MINI_VOCAB = 1024
MINI_TOKENS = 5
MINI_BLOCKS = [
    ("M", None),
    (None, "-"),
    ("M", None),
    ("*", "E"),
    ("M", "E"),
    ("M", None),
    (None, "-"),
]

DSA_HEADS = 2
DSA_DIM = 32
DSA_TOP_K = 4


def fail(msg: str) -> None:
    raise AssertionError(msg)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def align_up(val: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return (val + alignment - 1) // alignment * alignment


def prod(vals) -> int:
    out = 1
    for v in vals:
        out *= v
    return out


def run(cmd: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        fail(
            "command failed: " + " ".join(cmd) + "\n"
            + f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def read_string(fp) -> str:
    n = struct.unpack("<Q", fp.read(8))[0]
    return fp.read(n).decode("utf-8")


def read_value(vtype: int, fp):
    if vtype == 8:
        return read_string(fp)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", fp.read(12))
        if elem_type == 8:
            return [read_string(fp) for _ in range(count)]
        fmt = KV_TYPE_FMT.get(elem_type)
        check(fmt is not None, f"unsupported GGUF array element type {elem_type}")
        size = struct.calcsize("<" + fmt)
        raw = fp.read(size * count)
        check(len(raw) == size * count, "truncated GGUF array payload")
        return list(struct.unpack("<" + fmt * count, raw))
    fmt = KV_TYPE_FMT.get(vtype)
    check(fmt is not None, f"unsupported GGUF value type {vtype}")
    size = struct.calcsize("<" + fmt)
    raw = fp.read(size)
    check(len(raw) == size, "truncated GGUF metadata value")
    return struct.unpack("<" + fmt, raw)[0]


def read_gguf(path: Path) -> dict:
    """Parse and validate a GGUF v3 header, tensor table and payload layout."""
    with open(path, "rb") as fp:
        size = os.path.getsize(path)
        check(fp.read(4) == GGUF_MAGIC, f"{path.name}: bad GGUF magic")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fp.read(20))
        check(version == GGUF_VERSION, f"{path.name}: version {version} != {GGUF_VERSION}")

        kvs = {}
        for _ in range(n_kv):
            key = read_string(fp)
            vtype = struct.unpack("<I", fp.read(4))[0]
            check(key not in kvs, f"{path.name}: duplicate metadata key {key}")
            kvs[key] = read_value(vtype, fp)

        tensor_list = []
        seen = set()
        for _ in range(n_tensors):
            name = read_string(fp)
            check(name not in seen, f"{path.name}: duplicate tensor {name}")
            seen.add(name)
            ndim = struct.unpack("<I", fp.read(4))[0]
            dims = struct.unpack("<" + "Q" * ndim, fp.read(8 * ndim))
            qtype, offset = struct.unpack("<IQ", fp.read(12))
            tensor_list.append((name, dims, qtype, offset))

        data_start = align_up(fp.tell())

    cur = 0
    tensors = {}
    for name, dims, qtype, offset in tensor_list:
        check(offset == align_up(cur), f"{path.name}: tensor {name} offset {offset}, expected {align_up(cur)}")
        layout = QTYPE_LAYOUT.get(qtype)
        check(layout is not None, f"{path.name}: tensor {name} unknown qtype {qtype}")
        blk, blk_bytes = layout
        check(dims and dims[0] % blk == 0, f"{path.name}: tensor {name} shape {dims} incompatible with qtype {qtype}")
        nbytes = (dims[0] // blk) * blk_bytes * prod(dims[1:])
        tensors[name] = {"shape": tuple(dims), "qtype": qtype, "offset": offset}
        cur = offset + nbytes

    check(size == data_start + cur, f"{path.name}: file size {size} != expected {data_start + cur}")
    return {"path": path, "kvs": kvs, "tensors": tensors, "size": size}


def assert_kvs(label: str, kvs: dict, expected: dict) -> None:
    for key, want in expected.items():
        check(key in kvs, f"{label}: missing metadata key {key}")
        got = kvs[key]
        if isinstance(want, float):
            check(
                isinstance(got, (int, float)) and not isinstance(got, bool)
                and math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-7),
                f"{label}: {key}={got!r}, expected {want!r}",
            )
        elif isinstance(want, int) and not isinstance(want, bool):
            check(
                isinstance(got, int) and not isinstance(got, bool) and got == want,
                f"{label}: {key}={got!r}, expected {want!r}",
            )
        else:
            check(got == want, f"{label}: {key}={got!r}, expected {want!r}")


def mini_expected_tensors(quant: str, expert_quant: str | None, dsa: bool) -> dict:
    q_dense = QTYPE_BY_NAME[quant]
    q_expert = QTYPE_BY_NAME[expert_quant or quant]
    E, V, FD, WR = 128, MINI_VOCAB, 256, 3
    H, HD = 4, 64
    QK_HEADS, V_HEADS, QK_DIM, V_DIM = 4, 4, 32, 32
    NH, CK = 3, 4
    NE, LD, FE = 16, 64, 128
    expected = {}

    def put(name: str, shape: tuple[int, ...], qtype: int) -> None:
        check(name not in expected, f"duplicate expected tensor {name}")
        expected[name] = (tuple(shape), qtype)

    put("token_embd.weight", (E, V), q_dense)
    put("output_wide_read.weight", (WR,), QTYPE_F32)
    put("output_norm.weight", (E,), QTYPE_F32)
    put("output.weight", (E, V), q_dense)

    for il, (mixer, ffn) in enumerate(MINI_BLOCKS):
        if mixer is not None:
            put(f"blk.{il}.attn_read.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.attn_write.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.attn_retain.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.attn_norm.weight", (E,), QTYPE_F32)

        if mixer == "*":
            put(f"blk.{il}.attn_q.weight", (E, H * HD), q_dense)
            put(f"blk.{il}.attn_k.weight", (E, HD), q_dense)
            put(f"blk.{il}.attn_v.weight", (E, HD), q_dense)
            put(f"blk.{il}.attn_output.weight", (H * HD, E), q_dense)
            if dsa:
                put(f"blk.{il}.idx_q_norm.weight", (E,), QTYPE_F32)
                put(f"blk.{il}.idx_q_norm.bias", (E,), QTYPE_F32)
                put(f"blk.{il}.idx_wq_b.weight", (E, DSA_HEADS * DSA_DIM), q_dense)
                put(f"blk.{il}.idx_wk.weight", (E, DSA_DIM), q_dense)
                put(f"blk.{il}.idx_k_norm.weight", (DSA_DIM,), QTYPE_F32)
                put(f"blk.{il}.idx_k_norm.bias", (DSA_DIM,), QTYPE_F32)
                put(f"blk.{il}.idx_weights.weight", (E, DSA_HEADS), q_dense)

        if mixer == "M":
            put(f"blk.{il}.gdp_q.weight", (E, QK_HEADS * QK_DIM), q_dense)
            put(f"blk.{il}.gdp_k.weight", (E, NH * QK_HEADS * QK_DIM), q_dense)
            put(f"blk.{il}.gdp_v.weight", (E, NH * V_HEADS * V_DIM), q_dense)
            put(f"blk.{il}.gdp_decay.weight", (E, V_HEADS), q_dense)
            put(f"blk.{il}.gdp_beta.weight", (E, NH * V_HEADS), q_dense)
            put(f"blk.{il}.gdp_gate.weight", (E, V_HEADS * V_DIM), q_dense)
            put(f"blk.{il}.gdp_out.weight", (V_HEADS * V_DIM, E), q_dense)
            put(f"blk.{il}.gdp_q_conv.weight", (CK, QK_HEADS * QK_DIM), QTYPE_F32)
            put(f"blk.{il}.gdp_k_conv.weight", (CK, NH * QK_HEADS * QK_DIM), QTYPE_F32)
            put(f"blk.{il}.gdp_v_conv.weight", (CK, NH * V_HEADS * V_DIM), QTYPE_F32)
            put(f"blk.{il}.gdp_a_log.weight", (V_HEADS,), QTYPE_F32)
            put(f"blk.{il}.gdp_dt_bias.weight", (V_HEADS,), QTYPE_F32)
            put(f"blk.{il}.gdp_o_norm.weight", (V_HEADS * V_DIM,), QTYPE_F32)

        if ffn is not None:
            put(f"blk.{il}.ffn_read.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.ffn_write.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.ffn_retain.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.ffn_norm.weight", (E,), QTYPE_F32)

        if ffn == "-":
            put(f"blk.{il}.ffn_up.weight", (E, FD), q_dense)
            put(f"blk.{il}.ffn_down.weight", (FD, E), q_dense)

        if ffn == "E":
            put(f"blk.{il}.moe_sc_read.weight", (WR,), QTYPE_F32)
            put(f"blk.{il}.moe_sc_norm.weight", (E,), QTYPE_F32)
            put(f"blk.{il}.ffn_gate_inp.weight", (E, NE), QTYPE_F32)
            put(f"blk.{il}.ffn_exp_probs_b", (NE,), QTYPE_F32)
            put(f"blk.{il}.moe_down_proj.weight", (E, LD), q_dense)
            put(f"blk.{il}.moe_up_norm.weight", (LD,), QTYPE_F32)
            put(f"blk.{il}.moe_up_proj.weight", (LD, E), q_dense)
            put(f"blk.{il}.ffn_up_exps.weight", (LD, FE, NE), q_expert)
            put(f"blk.{il}.ffn_down_exps.weight", (FE, LD, NE), q_expert)
            put(f"blk.{il}.ffn_up_shexp.weight", (E, FE), q_dense)
            put(f"blk.{il}.ffn_down_shexp.weight", (FE, E), q_dense)

    return expected


def assert_tensors(label: str, parsed: dict, expected: dict) -> None:
    tensors = parsed["tensors"]
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    check(not missing, f"{label}: missing tensors {missing[:6]} ({len(missing)} total)")
    check(not extra, f"{label}: unexpected tensors {extra[:6]} ({len(extra)} total)")
    for name, (shape, qtype) in expected.items():
        got = tensors[name]
        check(got["shape"] == shape, f"{label}: tensor {name} shape {got['shape']}, expected {shape}")
        check(got["qtype"] == qtype, f"{label}: tensor {name} qtype {got['qtype']}, expected {qtype}")


def mini_metadata(bias_space: str, dsa: bool) -> dict:
    return {
        "general.architecture": "mistral5",
        "general.name": "Mistral 5 Mini (Synthetic)",
        "mistral5.variant": "mini",
        "mistral5.hybrid_layer_pattern": MINI_PATTERN,
        "mistral5.block_count": len(MINI_BLOCKS),
        "mistral5.embedding_length": 128,
        "mistral5.feed_forward_length": 256,
        "mistral5.context_length": 4096,
        "mistral5.attention.head_count": 4,
        "mistral5.attention.head_count_kv": 1,
        "mistral5.attention.key_length": 64,
        "mistral5.attention.value_length": 64,
        "mistral5.attention.layer_norm_rms_epsilon": 1e-5,
        "mistral5.wide_residual.count": 3,
        "mistral5.wide_residual.max_forget": 0.1,
        "mistral5.gdp.qk_head_count": 4,
        "mistral5.gdp.v_head_count": 4,
        "mistral5.gdp.qk_head_dim": 32,
        "mistral5.gdp.v_head_dim": 32,
        "mistral5.gdp.conv_kernel": 4,
        "mistral5.gdp.num_householder": 3,
        "mistral5.gdp.decay_lower_bound": -20.0,
        "mistral5.expert_count": 16,
        "mistral5.expert_used_count": 4,
        "mistral5.expert_shared_count": 1,
        "mistral5.expert_latent_dim": 64,
        "mistral5.expert_feed_forward_length": 128,
        "mistral5.expert_weight_scale": 3.16,
        "mistral5.router_bias_space": bias_space,
        "mistral5.squared_relu_tanh_clamp_scale": 16.0,
        "mistral5.dsa.head_count": DSA_HEADS if dsa else 0,
        "mistral5.dsa.head_dim": DSA_DIM if dsa else 0,
        "mistral5.dsa.top_k": DSA_TOP_K if dsa else 0,
        "mistral5.nextn_predict_layers": 0,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "tekken",
        "tokenizer.ggml.tekken_special_count": 64,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
    }


def assert_tokenizer(label: str, kvs: dict) -> None:
    tokens = kvs.get("tokenizer.ggml.tokens")
    check(isinstance(tokens, list), f"{label}: tokenizer.ggml.tokens missing or not an array")
    check(len(tokens) == MINI_VOCAB, f"{label}: vocab length {len(tokens)} != {MINI_VOCAB}")
    check(tokens[1] == "<s>", f"{label}: token 1 = {tokens[1]!r}, expected '<s>'")
    check(tokens[2] == "</s>", f"{label}: token 2 = {tokens[2]!r}, expected '</s>'")
    check(tokens[34] == "[THINK]", f"{label}: token 34 = {tokens[34]!r}, expected '[THINK]'")
    check(kvs.get("tokenizer.ggml.merges") == [], f"{label}: tokenizer.ggml.merges is not empty")


def run_mini_case(tmp: Path, label: str, quant: str, expert_quant: str | None, bias_space: str, dsa: bool) -> None:
    gguf = tmp / f"{label}.gguf"
    ref = tmp / f"{label}_ref.bin"
    cmd = [
        sys.executable, str(CONVERTER),
        "--synthetic-mini",
        "--out", str(gguf),
        "--ref-out", str(ref),
        "--quant", quant,
        "--bias-space", bias_space,
    ]
    if expert_quant:
        cmd += ["--expert-quant", expert_quant]
    if dsa:
        cmd += ["--with-dsa"]
    run(cmd)

    parsed = read_gguf(gguf)
    assert_kvs(label, parsed["kvs"], mini_metadata(bias_space, dsa))
    assert_tokenizer(label, parsed["kvs"])
    expected = mini_expected_tensors(quant, expert_quant, dsa)
    assert_tensors(label, parsed, expected)

    tensors = parsed["tensors"]
    if quant == "q8_0" and expert_quant == "mxfp4":
        expert_names = [n for n, t in tensors.items() if t["qtype"] == QTYPE_MXFP4]
        check(sorted(expert_names) == sorted(n for n in tensors if n.endswith("_exps.weight")),
              f"{label}: MXFP4 must land only on routed expert matrices, got {sorted(expert_names)}")
        check(len(expert_names) == 4, f"{label}: expected 4 MXFP4 expert matrices, got {len(expert_names)}")
        check(tensors["token_embd.weight"]["qtype"] == QTYPE_Q8_0, f"{label}: token_embd is not Q8_0")
        check(tensors["output.weight"]["qtype"] == QTYPE_Q8_0, f"{label}: output is not Q8_0")
        check(tensors["blk.3.ffn_up_exps.weight"]["qtype"] == QTYPE_MXFP4,
              f"{label}: routed up expert matrix is not MXFP4")
        check(tensors["output_wide_read.weight"]["qtype"] == QTYPE_F32, f"{label}: F32 tensor changed qtype")

    ref_size = os.path.getsize(ref)
    expected_ref = MINI_TOKENS * MINI_VOCAB * 4
    check(ref_size == expected_ref, f"{label}: ref size {ref_size} != {expected_ref}")
    with open(ref, "rb") as fp:
        raw = fp.read()
    vals = struct.unpack("<" + "f" * (expected_ref // 4), raw)
    check(any(v != 0.0 for v in vals), f"{label}: reference logits are all zero")
    check(all(math.isfinite(v) for v in vals), f"{label}: reference logits contain non-finite values")

    print(
        f"PASS mistral5-gguf {label}: tensors={len(tensors)}, qtype_map={quant}"
        + (f"+{expert_quant}" if expert_quant else "")
        + f", ref={ref_size} bytes, dsa={dsa}, bias={bias_space}",
        flush=True,
    )


def vision_expected_tensors(quant: str) -> dict:
    q_dense = QTYPE_BY_NAME[quant]
    V_D, V_FF, V_L, V_H, P, S, E = 64, 128, 2, 4, 8, 2, 128
    expected = {}

    def put(name: str, shape: tuple[int, ...], qtype: int) -> None:
        expected[name] = (tuple(shape), qtype)

    put("v.patch_conv.weight", (3 * P * P, V_D), QTYPE_F32)
    put("v.ln_pre.weight", (V_D,), QTYPE_F32)
    for il in range(V_L):
        put(f"v.blk.{il}.attn_norm.weight", (V_D,), QTYPE_F32)
        put(f"v.blk.{il}.attn_q.weight", (V_D, V_D), q_dense)
        put(f"v.blk.{il}.attn_k.weight", (V_D, V_D), q_dense)
        put(f"v.blk.{il}.attn_v.weight", (V_D, V_D), q_dense)
        put(f"v.blk.{il}.attn_out.weight", (V_D, V_D), q_dense)
        put(f"v.blk.{il}.ffn_norm.weight", (V_D,), QTYPE_F32)
        put(f"v.blk.{il}.ffn_gate.weight", (V_D, V_FF), q_dense)
        put(f"v.blk.{il}.ffn_down.weight", (V_FF, V_D), q_dense)
        put(f"v.blk.{il}.ffn_up.weight", (V_D, V_FF), q_dense)
    put("v.pre_proj_norm.weight", (V_D,), QTYPE_F32)
    put("v.patch_merger.weight", (V_D * S * S, V_D), q_dense)
    put("v.proj.0.weight", (V_D, E), q_dense)
    put("v.proj.2.weight", (E, E), q_dense)
    return expected


def run_vision_case(tmp: Path, quant: str = "q8_0") -> None:
    label = "vision"
    gguf = tmp / f"{label}.gguf"
    run([sys.executable, str(CONVERTER), "--synthetic-vision", "--out", str(gguf), "--quant", quant])

    parsed = read_gguf(gguf)
    assert_kvs(label, parsed["kvs"], {
        "general.architecture": "mistral5-vision",
        "general.name": "Mistral 5 Vision Mini (Synthetic)",
        "mistral5.vision.embedding_length": 64,
        "mistral5.vision.feed_forward_length": 128,
        "mistral5.vision.block_count": 2,
        "mistral5.vision.attention.head_count": 4,
        "mistral5.vision.patch_size": 8,
        "mistral5.vision.spatial_merge_size": 2,
        "mistral5.vision.image_size": 64,
        "mistral5.vision.projection_dim": 128,
        "mistral5.vision.rope_theta": 10000.0,
        "mistral5.vision.norm_eps": 1e-5,
        "mistral5.vision.gelu_tanh": 0,
        "mistral5.vision.use_img_breaks": 1,
        "mistral5.vision.image_mean_r": 0.48145466,
        "mistral5.vision.image_mean_g": 0.45782750,
        "mistral5.vision.image_mean_b": 0.40821073,
        "mistral5.vision.image_std_r": 0.26862954,
        "mistral5.vision.image_std_g": 0.26130258,
        "mistral5.vision.image_std_b": 0.27577711,
    })
    assert_tensors(label, parsed, vision_expected_tensors(quant))
    check("tokenizer.ggml.tokens" not in parsed["kvs"], f"{label}: vision sidecar unexpectedly carries tokenizer")
    print(
        f"PASS mistral5-gguf vision: architecture={parsed['kvs']['general.architecture']}, "
        f"tensors={len(parsed['tensors'])}, quant={quant}",
        flush=True,
    )


def run_invalid_pattern_case(tmp: Path) -> None:
    label = "invalid-pattern"
    src = tmp / "invalid_src"
    src.mkdir()
    (src / "params.json").write_text(json.dumps({
        "dim": 128,
        "hidden_dim": 256,
        "vocab_size": 32,
        "n_heads": 4,
        "hybrid_layer_pattern": "M-X",
    }), encoding="utf-8")
    hdr = b"{}"
    (src / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr)
    (src / "tekken.json").write_text(json.dumps({"config": {"default_num_special_tokens": 2}}), encoding="utf-8")

    out = tmp / "invalid_src.gguf"
    proc = run([sys.executable, str(CONVERTER), "--src", str(src), "--out", str(out), "--quant", "f32"], expect_ok=False)
    check(proc.returncode != 0, f"{label}: converter accepted invalid hybrid_layer_pattern")
    combined = proc.stdout + proc.stderr
    check("invalid hybrid_layer_pattern char 'X' at pos 2" in combined,
          f"{label}: missing rejection message in converter output:\n{combined}")
    check(not out.exists(), f"{label}: converter left an output file after rejecting the pattern")
    print(f"PASS mistral5-gguf {label}: rejected 'M-X' with exit={proc.returncode}", flush=True)


def run_quant_helper_case(tmp: Path) -> None:
    """Released Mistral 5 checkpoints store MXFP4 experts in sequential pairs
    (low nibble even, high nibble odd) and MXFP8 trunk linears as FP8 E4M3 with
    block-32 scales. Check the C helpers that stream both into GGUF rows."""
    sys.path.insert(0, str(ROOT / "gguf-tools"))
    import mistral5_convert as m5c

    ql = m5c.QuantsLib()
    vals = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    def code(v: float) -> int:
        a = vals.index(abs(v))
        return a | (8 if v < 0 else 0)

    rows = 2
    scales = []
    gguf_rows = []
    seq_rows = []
    expected = []
    for r in range(rows):
        blocks = []
        seq = bytearray()
        for b in range(2):
            row32 = [vals[(i + b + r) % 8] * (-1 if (i // 8 + b) % 2 else 1) for i in range(32)]
            scale = 127 + r + b
            scales.append(scale)
            d = 2.0 ** (scale - 127)
            row32s = [v * d for v in row32]
            expected.extend(row32s)
            # f32_to_mxfp4_bytes picks the same scale because amax/d == 6.
            blocks.append(m5c.f32_to_mxfp4_bytes(m5c.array.array("f", row32s)))
            for j in range(16):
                seq.append(code(row32[2 * j]) | (code(row32[2 * j + 1]) << 4))
        seq_rows.append(bytes(seq))
        gguf_rows.append(b"".join(blocks))
    packed = ql.mxfp4_repack(b"".join(seq_rows), bytes(scales), (64, 1, rows), n_threads=2)
    want = b"".join(gguf_rows)
    check(packed == want, "mxfp4_repack: sequential-pair transport did not match GGUF block order")
    decoded = ql.mxfp4_transport_quantize(b"".join(seq_rows), bytes(scales), (64, 1, rows), 0, n_threads=2)
    got = struct.unpack(f"<{len(expected)}f", decoded)
    check(all(abs(a - b) <= 1e-6 for a, b in zip(got, expected)),
          "mxfp4_transport_quantize: decoded values differ from the transport pairs")

    # FP8 E4M3 block-32 with E8M0 and FP32 power-of-two scales decodes identically.
    w = bytes([0x38, 0x30, 0xb8, 0x00] * 16)  # two rows: 1, 0.5, -1, 0 repeated
    sc_e8 = bytes([127, 126])
    sc_f32 = struct.pack("<ff", 1.0, 0.5)
    got_e8 = struct.unpack("<64f", ql.encode_fp8_block32(w, sc_e8, "U8", (32, 2), 0, n_threads=1))
    got_f32 = struct.unpack("<64f", ql.encode_fp8_block32(w, sc_f32, "F32", (32, 2), 0, n_threads=1))
    check(got_e8 == got_f32, "fp8 block32 E8M0 and FP32 scale paths differ")
    check(got_e8[:4] == (1.0, 0.5, -1.0, 0.0) and got_e8[32:36] == (0.5, 0.25, -0.5, 0.0),
          f"fp8 block32 decode mismatch: {got_e8[:4]} / {got_e8[32:36]}")
    print("PASS mistral5-gguf quant helpers: mxfp4 repack/decode and fp8 block32", flush=True)


def main() -> int:
    run(["make", "-C", str(ROOT / "gguf-tools"), "libds4quants.so"])
    print("PASS mistral5-gguf build: libds4quants.so", flush=True)

    with tempfile.TemporaryDirectory(prefix="mistral5_gguf_") as tmp_name:
        tmp = Path(tmp_name)
        cases = [
            ("f32", "f32", None, "score", False),
            ("bf16", "bf16", None, "score", False),
            ("q8_0", "q8_0", None, "score", False),
            ("q8_0_mxfp4", "q8_0", "mxfp4", "score", False),
            ("logit", "f32", None, "logit", False),
            ("dsa", "f32", None, "score", True),
        ]
        for label, quant, expert_quant, bias_space, dsa in cases:
            run_mini_case(tmp, label, quant, expert_quant, bias_space, dsa)
        run_vision_case(tmp)
        run_invalid_pattern_case(tmp)
        run_quant_helper_case(tmp)

    print("PASS test_mistral5_gguf: 7 converter fixtures verified", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"FAIL: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
