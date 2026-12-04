# Qwen4-35B-A3B: Phase 0 baseline and Phase 1 shape variant

2026-12-04, branch `Qwen4` at `8ae78ebc`, worktree `/data/ds4-dfm-rs-qwen4`.
Host: RTX 4070 SUPER 12,282 MiB, CUDA 13.3.73, rustc 1.100.0.
Reference: llama.cpp `b12992`, commit `a274a3948fa5c917d54a3f28fe8af74bca513688`
(`/data/llama.cpp-b12992-src`).

Artifact metadata read from the local Unsloth UD-IQ4_XS download
(`/app/qwen4-35B/models/UD-IQ4_XS/...parts/000000`, sha256
`3e3c24a59dda4c99b5f66d6e5d3d97b45525a52312ba94477d8681e5202d5edc`)
and `Qwen/Qwen4-35B-A3B` `config.json`. Fixture copies live in
`tests/fixtures/qwen4-35b/`. No weights were downloaded or loaded.

## Phase 0 baseline

`make cuda CUDA_ARCH=sm_89` built in 282 s. `.ds4-cuda-config.mk` was absent,
so the plan's "sm_89 is already configured" was stale.

| Test | Result |
| --- | --- |
| test-qwen4exp-primitives | pass |
| test-qwen4exp-gdn | pass |
| test-qwen4exp-qsa | pass |
| test-qwen4exp-moe | fail: `Qwen edge-layer Q5_K gate/up worklist pair narrow tiles`, rel_rms 4.574e-02, max 813.3 |
| test-qwen4exp-loader | did not compile before the repair below |
| test-qwen4exp-tokenizer | did not compile before the repair below |
| test-qwen4exp-ple | not run: `DS4_QWEN4EXP_ROOT` unset, no 3.8 SSD-PLE artifact on disk |
| test-qwen4exp-ple-cuda | not run: same missing artifact |
| Rust `--test shape`, `--test bind`, `--test catalog` | pass after building the four C oracles |

The loader/tokenizer tests failed to compile on the untouched base: `ds4.c`
line 75914 calls `inkling2_drafting`, which lives in
`ds4_inkling2_graph.inc`, included under `#ifndef DS4_NO_GPU`. A CPU-only
test build therefore had no declaration. `git blame` puts the call at
`eee778b3d` (2026-11-14), before this branch. Fixed with an `#ifdef
DS4_NO_GPU` arm returning false; no CUDA engine can exist there.

`cargo test -p ds4-core --lib`: 809 pass, one pre-existing failure,
`minimax_h3::render::tests::mux_pipe_lifetimes` (fails in isolation; the file
is untouched by this work).

Against the 35B GGUF before Phase 1, the Rust validator reported
`mismatch block_count` (41 vs the 3.8 shape's 48). That was the recorded
starting failure; the C path reported `tensor points outside GGUF file`
because only one shard of the split is on disk.

## Phase 1 change

`Variant::Qwen4_35B = 29` and `SHAPE_QWEN4_35B` carry the official geometry:
40 trunk blocks, 2048 hidden, 248,320 vocab, 16 heads / 2 KV, head_dim 256,
256 experts top-8, expert and shared width 512, 10 full-attention blocks,
indexer 4 x 128 top-2048, hc 4, nextn 1, ssm conv 4, qk norm, rms/hc eps
1e-6, rope base 1e7, context 1,048,576.

`n_layer` is 40, not 41. The reference agrees:
`llama_hparams::n_layer()` is `n_layer_all - n_layer_nextn`
(`src/llama-hparams.cpp:362-364`), and the 35B `block_count` 41 includes the
embedded `blk.40.nextn` block. The 3.8 artifact keeps its MTP block in a
separate `mtp.blk.0` namespace, so 40 is the shared trunk count.

The five family widths moved from validator literals into `Shape`:
`linear_key_head_count`, `linear_value_head_count`, `hc_lowrank`,
`ngram_vocab_size_base`, `ple_row_dim`. The 3.8 values are byte-for-byte the
old literals (16, 48, 320, 20,000,000, 160), so the 3.8 validation path is
unchanged.

### Validator diff (literal replacement)

```diff
 fn validate_qwen4exp(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
+    if shape.variant == Variant::Qwen4_35B {
+        return validate_qwen4exp_35b(g, shape);
+    }
     let u32s = [
         ("block_count", "qwen4exp.block_count", shape.n_layer),
@@
         (
             "attention.linear_key_head_count",
             "qwen4exp.attention.linear_key_head_count",
-            16,
+            shape.linear_key_head_count,
         ),
         (
             "attention.linear_value_head_count",
             "qwen4exp.attention.linear_value_head_count",
-            48,
+            shape.linear_value_head_count,
         ),
@@
         (
             "hyper_connection.lowrank",
             "qwen4exp.hyper_connection.lowrank",
-            320,
+            shape.hc_lowrank,
         ),
@@
         (
             "ple.ngram_vocab_size_base",
             "qwen4exp.ple.ngram_vocab_size_base",
-            20_000_000,
+            shape.ngram_vocab_size_base,
         ),
```

The 35B branch is `validate_qwen4exp_35b` at
`crates/ds4-core/src/validate.rs:1812`. It differs from 3.8 because the
Unsloth GGUF renames and drops keys:

| 3.8 key | 35B key |
| --- | --- |
| `hyper_connection.lowrank` | `hyper_connection.low_rank` |
| (none) | `embedding_length_per_layer_input` = PLE row width |
| `attention.layer_types` (strings) | `attention.recurrent_layers` (bools) |
| `ple.ngram_vocab_size_base`, `ple.ngram_parts` | absent; from `config.json` |
| `qwen4exp.vocab_size` | absent; the token table length is the vocab |
| vision and MTP keys | absent; checked only when present |

Faithful details taken from the reference:
`ple_n_heads = (ngram_size - 1) * heads_per_ngram` (`src/models/qwen4exp.cpp:116`),
`ple_head_dim = embedding_length_per_layer_input` (`:112-117`), the recurrent
array length is `n_layer_all` (`:152`), and the layer schedule is
`(i + 1) % full_attention_interval != 0` for trunk blocks, false for nextn
(`:156-159`). All three PLE arrays are UINT64 in the file
(`src/llama-hparams.h:412-415`).

### Route selector

`ArchRoute::Qwen4ExpSelect` replaces the fixed 3.8 arm
(`crates/ds4-core/src/shape.rs:386,400`). `route_architecture_gguf`
(`crates/ds4-core/src/identify.rs:171`) reads `qwen4exp.block_count` and
`qwen4exp.expert_count` and calls `select_variant`
(`crates/ds4-core/src/qwen4_35b.rs:26`). Four unit tests cover (48,512),
(41,256), (40,256) and mixed pairs.

### Compiler-forced matches

`Variant::Qwen4_35B` and `ArchRoute::Qwen4ExpSelect` force an arm in every
exhaustive match:

| Site | Kind |
| --- | --- |
| `crates/ds4-core/src/shape.rs:426` `shape_for_variant` | Variant |
| `crates/ds4-core/src/shape.rs:461` `arch_dump_name` | ArchRoute |
| `crates/ds4-core/src/serving.rs:1825` `ServingCaps::variant_name` | Variant |
| `crates/ds4-core/src/validate.rs:2442` `dump_validate` route match | ArchRoute |
| `crates/ds4-core/src/validate.rs:2457` `dump_validate` variant match | Variant |
| `crates/ds4-core/src/identify.rs:191` `identify_file` route match | ArchRoute |
| `crates/ds4-core/src/serving_check.rs:1244` test variant list | Variant |

The only one the compiler actually rejected after the first edit was the
test-only list in `serving_check.rs`; the others were updated in the same
change. `serving.rs:3006` (`qualified_note`, 35B arm at 3037) has a wildcard arm, so its 35B
note is a choice, not a compiler obligation.

### Non-match registration points

- `crates/ds4-core/src/bind.rs:1544`: `qwen4-35b` resolves to the new variant
  for `--bind-names`; bare `qwen4exp` stays the 3.8 catalog because a name
  has no header to read.
- `crates/ds4-core/src/serving.rs:917`: `ctx_max` now comes from the shape.
  3.8 keeps 4x (already gated); 35B is capped at its native 1M because its
  `rope_type` is `default` and no extension is qualified. `qualified_ctx`
  is 3.8-only.
- `tests/parity/shape_c_oracle.c:617` and
  `tests/parity/catalog_c_oracle.c:386` mirror the metadata selector so the
  catalog parity suite still compares like with like.
- `crates/ds4-core/tests/catalog.rs:226` exercises both selections.

## Acceptance

```
$ ./ds4 -m <UD-IQ4_XS part 000000> --identify
name=Qwen4-35B-A3B family=5 variant=29 n_layer=40 n_embd=2048 n_vocab=248320
$ ./ds4 -m <UD-IQ4_XS part 000000> --validate
ok
```

`cargo test -p ds4-core --test shape --test catalog --test bind`: 19 pass.
`cargo test -p ds4-core --lib`: 809 pass, the same unrelated minimax failure.
The 3.8 C tests that need an artifact cannot run here; no 3.8 GGUF or SSD-PLE
root exists on this host. The 35B validator must not be read as a 3.8
regression signal, but the 3.8 literals are numerically identical.

## Unit 2: Qwen4 family split

The operator direction is that Qwen4-35B-A3B is its own family and shape,
built like Gemma4; Qwen3.8 keeps `qwen4exp` and `ModelFamily::Qwen4Exp`
exclusively. The 3.8 files stay byte-clean: no Qwen4 constant or branch
enters `validate_qwen4exp`, `expected_qwen4exp`, `ds4_ple.*`,
`cuda/qwen38_ple.cu`, or the 3.8 bind/layout bodies. Shared files receive
registration arms only.

Family and shape:

- `ModelFamily::Qwen4 = 25`, oracle name `qwen4`
  (`crates/ds4-core/src/shape.rs:48`).
- `SHAPE_QWEN4_35B.family = ModelFamily::Qwen4`
  (`crates/ds4-core/src/shape.rs:1138`).
- `Variant::Qwen4_35B` stays 29 and `n_layer` stays 40, so the variant and
  identity output are unchanged.

Family-owned files, all new:

| File | Contents |
| --- | --- |
| `crates/ds4-core/src/qwen4_35b/metadata.rs` | the 35B GGUF validator moved out of `validate.rs`; `validate_metadata(g, shape)` |
| `crates/ds4-core/src/qwen4_35b/bind.rs` | the 911-name bind catalog, derived from the same per-block script as the layout |
| `crates/ds4-core/src/qwen4_35b/layout.rs` | 911 `LayoutSpec` entries, IQ4_XS/IQ4_NL-aware `Qwen4Matrix` and `Qwen4Plain` classes |

Shared registration points:

- `validate.rs`: `ModelFamily::Qwen4 => qwen4_35b::metadata::validate_metadata`;
  the 35B match arm is gone from `validate_qwen4exp`, and the shared
  `req_*`/`expect_*`/`array_*` helpers are `pub(crate)` so the family module
  can reuse them.
- `bind.rs`: `ModelFamily::Qwen4 => qwen4_35b::bind::bind_names` and
  `--bind-names qwen4-35b` resolves the variant.
- `layout.rs`: `ModelFamily::Qwen4 => qwen4_35b::layout::layouts`, plus
  `Qwen4` in the per-block gate/up parity check.
- `bind.rs:179`: `qwen4exp_layer_is_full_attention` now admits both
  `Qwen4Exp` and `Qwen4`. The family split had silently disabled the
  3-then-1 schedule for the 35B, and the first real validator run reported
  `layer-type 3`. The helper keeps the Qwen3.8 body untouched; it is a
  shared predicate.
- `serving.rs`: a dedicated `ModelFamily::Qwen4` caps arm with persistent
  banks, partial reuse, embedded MTP, `ctx_max` from the shape
  (1,048,576), and every qualified field `None`; the 3.8 arm is not
  extended. `native_prefill_env` reports `DS4_QWEN4_PREFILL_CHUNK`;
  `serving_host.rs` reads it with defaults 256 and a 16,384 cap.
- `tok.rs`: `Qwen4` joins the Qwen ChatML load-specials, chat-carriage,
  stop-set and special-token arms, but not the declared NFC input transform.
  `tokenizer.ggml.pre = qwen4` still keeps the source transform off, so the
  text path falls back to the pre-4 splitter (`qwen4exp::enabled` requires
  `qwen4exp`). C tokenizer parity has no `qwen4` family, so the C-family
  list in `tests/tokenizer.rs` is unchanged; the Rust arms exist and compile.
- `crates/ds4-server/src/worker_run.rs`,
  `crates/ds4-cli/src/session_exec.rs`: the worker hidden width follows the
  `Qwen4Exp` arm (`n_embd`).
- `tests/parity/catalog_c_oracle.c`: the 35B identify line is now
  `family=25 variant=29`. The C shape oracle does not dump the 35B shape, so
  it is unchanged.

### Acceptance

```
$ ./ds4 -m <UD-IQ4_XS part 000000> --identify
name=Qwen4-35B-A3B family=25 variant=29 model_id=29 arch=qwen4exp n_layer=40 n_embd=2048 n_vocab=248320 split_count=2 n_kv=70 n_tensors=911 alignment=32
$ ./ds4 -m <UD-IQ4_XS part 000000> --validate
ok
```

`cargo test -p ds4-core --test shape --test catalog --test bind --test
tokenizer`: 19 + 5 + 1 + 7 pass. `cargo test -p ds4-core --lib serving`:
252 pass. `make ds4 CUDA_ARCH=sm_89`: exit 0.

`--bind-names qwen4-35b` and `--layout qwen4-35b` each list 911 entries; the
name set is identical to `tests/fixtures/qwen4-35b/tensor-names.txt`
(sorted diff empty). Blocks 0 through 40 are present, every block carries
the MoE tensors, and the six `ple_*` tensors appear only on `blk.1`.

The Phase 1 acceptance block above records the pre-split binary
(`family=5`); this section is the post-split output at the same artifact.

### Gaps left for later phases

- The per-bank graph estimate in `serving_host.rs` still covers only
  `Qwen4Exp` with the 3.8 constants `QWEN_GRAPH_LOWRANK = 320`,
  `QWEN_GDN_KEY_HEADS = 16`, `QWEN_GDN_VALUE_HEADS = 48`. A 35B quote would
  need those three derived from `hc_lowrank`, `linear_key_head_count` and
  `linear_value_head_count` (35B: 256/16/32). Until then a Qwen4 resident
  quote charges no per-bank graph; this is a Phase 4/5 item, not a Unit 2
  one.
- PLE row 128, the C variant/shape, the converter and the 12 GiB cache
  remain Phases 2 through 5.

## Open items

1. `ds4.c` has no `DS4_VARIANT_QWEN4_35B` and no shape arm; the host shape
   install switch (`ds4.c:3058` (switch at 3062)) dies on variant 29, so any load fails until
   Phase 3/4 adds the native shape and enum.
2. `serving_host.rs:310-316` still hardcodes 48/320/16 for the Qwen graph
   estimate; the 35B tensor layout itself now comes from
   `qwen4_35b/layout.rs` (Phases 4 and 5).
3. PLE row width is still a 160 literal in `ds4_ple.h`, `ds4_ple.c`,
   `cuda/qwen38_ple.cu` (Phase 2).
4. The Unsloth GGUF writes `tokenizer.ggml.pre = qwen4`; `crates/ds4-core/src/tok/qwen4exp.rs:9`
   requires `qwen4exp`, so the input transform is off for that artifact
   (Phase 4 converter decision). The Qwen4 family arms added in Unit 2 make
   the fallback deliberate and panic-free.
5. `prefill`/decode performance, the artifact conversion and the 12 GiB
   expert cache are untouched.
