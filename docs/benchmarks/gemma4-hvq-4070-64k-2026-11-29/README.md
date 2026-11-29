# Gemma-4 26B A4B hVQ on one RTX 4070 SUPER: 2K–64K

Three full-prompt server passes over the hVQ release, with the drafter bound
and MTP draft 2. Every request carries a unique nonce, so the user content is
cold; the sweep rows report zero cached prompt tokens. These are full-prompt
prefill rates. TTFT and the refill probe are separate fields.

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](throughput.png)

| Metric | Median of three pass means |
|---|---:|
| Full prompt prefill | 1,689.68 tok/s |
| Decode, MTP draft 2 | 49.79 tok/s |
| TTFT, mean across 32 frontiers | 21.26 s |
| TTFT, 64K frontier | 43.50 s |
| Refill, exact resend at 8K | 8,256 cached · 0.07 s TTFT |
| Refill, 10K extension | 8,247 cached · 1.14 s TTFT · 1,804.8 tok/s prefill |

The [tables](tables.md) retain every sample, the actual input counts, TTFT and
the refill probe. The image uses per-frontier medians; the shading is the
observed minimum–maximum of the three passes, not a confidence interval. The
summary takes each pass's arithmetic mean across the 32 frontiers and then the
median of those three means, following the
[DeepSeek V4.1 64K record](../ds41-spark-64k-2026-10-13/README.md).

## Conditions

- One NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB, driver 610.43.03, CUDA
  13.3.73, `sm_89`. The SM clock is not pinned; `clocks.csv` samples it every
  two seconds during the campaign. Observed SM clock median 2,775 MHz
  (2,505–2,790), memory 10,251 MHz, temperature max 63 °C, power max 196.6 W.
- Server binary `ds4-server` SHA256
  `178508d8701b10d5d0c382f190a55d68dd0ca653d90f91a42813bec4f1e6987a`,
  built from source `60968a99` plus commit `ee19d241` (the drafter device
  promotion). No profiler, logits dump or competing GPU job.
- Release `/app/hvq/work/release-hvq`, recipe `gemma-4-26b-a4b-hvq`, format 1:
  trunk 5,730,270,592 bytes (SHA256 `5249442a…`), embedding 1,476,395,648
  (`57154d19…`), drafter 621,995,136 (`2a06ea6d…`), 12,225 tensors, 7.291 GiB.
- Serial lane (`--cont-width 0`), context 65,536, prefill chunk 512, 5,856 MiB
  expert pool (3,840/3,840 slots, 4.35 GiB), FP8 full-layer KV (E4M3 rows; the
  sliding rings stay BF16), packed FP8 compressed-KV primary, MTP on with
  draft 2, top-k 64, temperature 0, at most 128 generated tokens.
- Corpus `speed-bench/promessi_sposi.txt`, SHA256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
  A 32,768-byte probe measured 3.44 bytes per Gemma-4 token; the sweep records
  the actual input count for every request. The 64K point uses a 64,000-token
  prompt so 128 generated tokens still fit the 65,536 context.
- One server process, three passes; the model and pool are warm, and the OS
  page cache is shared. The referenced DeepSeek V4.1 record uses three fresh
  server processes and cache clearing, so the two records do not establish a
  matched cross-model or cross-process comparison.
- Refill probe at 8K: the base prompt is prefilled cold (4.47 s TTFT); the
  same prompt is resent and served 8,256 cached tokens in 0.07 s; a 10K
  extension reuses 8,247 tokens and prefills its 1,967 new tokens at
  1,804.8 tok/s in 1.14 s.

## Validation and limits

All 96 sweep requests completed 128 generated tokens with zero cached prompt
tokens outside the sweep's own reporting. The image retains the per-pass
minimum and maximum. This is one serial text workload with MTP on; it does not
establish concurrent banks, partial prefix reuse with the drafter, disk KV,
snapshots, other sidecars, long-context answer quality or a 64K context with a
full 65,536-token prompt. MTP execution is present but not qualified by the
family. The 64K point is a 64,000-token prompt, not the nominal 65,536.

## Reproduce

```sh
CTX=65536 /app/hvq/work/release-hvq/start-gemma4-hvq.sh start
cd /data/ds4-dfm-rs/docs/benchmarks/gemma4-hvq-4070-64k-2026-11-29
python3 sweep.py
python3 plot-gemma4-64k.py
/app/hvq/work/release-hvq/start-gemma4-hvq.sh stop
```

Published data: [run 1](run-1.csv), [run 2](run-2.csv), [run 3](run-3.csv),
[refill](refill.csv), [summary](summary.json), [tables](tables.md). The server
log and the clock samples stay beside the release and this record.
