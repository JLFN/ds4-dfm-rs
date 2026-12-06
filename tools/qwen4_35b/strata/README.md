# MQ-Q4K on Strata

Runs the MQ-Q4K backbone on [Strata](https://github.com/Niko1221/Strata)
v0.2.28 (engine strata-q4-lite 0.1.75.1, Control 0.1.75.2) without engine
changes. `convert_to_strata.py` writes the trunk view Strata's
`tools/qwen4_split_gguf.py` writes for Unsloth's file, with MQ-Q4K's
weights. `verify_against_reference.py` checks it tensor by tensor against
that view.

## Conversion

Quantized tensors and BF16 matrices keep type and bytes. Changed:

| Item | ds4 (HF) | Strata (llama.cpp) |
| --- | --- | --- |
| RMSNorm weights: hc, attn q/k, indexer q/k, ple, output_hc | `w` | `1 + w` |
| `ssm_a` | `A_log` | `-exp(A_log)` |
| Linear value heads, 32 in 16 groups | grouped by key head | head `i` = HF head `(i % 16) * 2 + i // 16` |
| `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject` | merged | split, byte-exact rows |
| Small vectors | e.g. norms `[2048, 4]`, `ssm_conv1d` BF16 | `[8192]`, F32, exact |

Head reordering moves whole rows or quant blocks: `attn_qkv` v rows,
`attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_dt`, `ssm_a`, `ssm_conv1d` v
channels, `ssm_out` column blocks.

Metadata comes from Unsloth's `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`:
the MQ file lacks `attention.compress_ratios` and `ple.*_token_id`, which
Strata reads. `blk.40` and `per_layer_token_embd` are left out, as in
Strata's tool: Strata builds its own drafter and reads PLE with
`--ple-gguf` (Unsloth's shard 2, IQ4_NL, in the runs below; the BF16
sidecar is not a GGUF).

## Verification

Against Unsloth's UD-IQ4_XS trunk, 1,021 tensors (4 experts per stack,
4,096 rows of `token_embd`/`output`):

| Tensors | Min corr. | Types |
| --- | ---: | --- |
| Experts gate/up/down | 0.9933 / 0.9937 / 0.9963 | IQ4_XS, Q4_K -> Q4_K |
| `attn_qkv`, `attn_gate` | 0.9990 | Q5_K -> Q8_0 |
| `token_embd`, `output` | 0.9993, 0.9998 | Q5_K, Q6_K -> Q8_0 |
| `hc_*`, indexer, `ple_key/value` | >= 0.9994 | mixed |
| Norms, `ssm_*`, shared experts, full attention | 1.00000 | same type |

Without the three convention fixes `ssm_a`, `ssm_alpha`, `ssm_out` and
`ssm_dt` correlate near 0 and the engine returns NaN at the first token.

`convert_to_strata.py` writes sha256
`e51ffc658e6c66fa3978fd82d803ee9dee33c6ac5620c3f911b7d5709a655701` from the
published `Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16-00001-of-00001.gguf`
(`1de0ab3d...facc2`) and Unsloth shard 1 (`513d029c...3120c`). The runs
below used a build of the same script whose 1,021 tensors are
byte-identical; only `general.name` differs.

## Use

```sh
S=<strata>/control
$S/python/bin/python3 -I convert_to_strata.py --strata-control $S \
  --mq Qwen4-35B-A3B-MQ-Q4K-SSD-PLE-BF16-00001-of-00001.gguf \
  --reference Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out trunk40-MQ-Q4K.gguf
$S/python/bin/python3 -I $S/tools/iq_pack.py --gguf trunk40-MQ-Q4K.gguf \
  --out pack-MQ-Q4K --compat-bf16
```

`--compat-bf16` rounds 82 small projections to BF16 (max abs error
0.0012); Unsloth's file gets 302. Engine arguments are Strata's GGUF
build (`qwen4_family.gguf_engine_args`) with this trunk and pack,
Unsloth's shard 2 as `--ple-gguf`, and `model_name`
`qwen4-35b-a3b-ud-iq4_xs`.

## Measured

RTX 4070 Ti SUPER 16 GB, 128K, int8 KV, MTP K=3, Strata v0.2.28.

| | MQ-Q4K | Unsloth UD-IQ4_XS |
| --- | ---: | ---: |
| Load | 13 s | 11 s |
| VRAM | 15.4 GB | 15.3 GB |
| First token, 2.7K / 30K / 100K | 0.8 / 5.7 / 14.6 s | 0.6 / 4.5 / 11.8 s |
| Decode | 132-145 tok/s | ~150 tok/s |
| Follow-up turn | 0.13-0.24 s | 0.15-0.24 s |

## Coding test

20 Python tasks written for this test (hidden unit tests), 3 samples
each; temperature 1.0, top_p 0.95, top_k 20, thinking high, 12,000-token
budget. Both on Strata, same seeds.

| | Passed | Median answer | Median thinking |
| --- | ---: | ---: | ---: |
| MQ-Q4K | 44/60 | 23 s | 3,424 tokens |
| Unsloth UD-IQ4_XS | 41/60 | 17 s | 2,819 tokens |

Pairs that differ: 10 for MQ-Q4K, 7 for UD-IQ4_XS (sign test p = 0.63).
A lean towards MQ-Q4K, not a significant difference at this size.
