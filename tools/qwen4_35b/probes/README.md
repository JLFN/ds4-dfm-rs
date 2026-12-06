# Qwen4-35B probes

Measurement harness for the Qwen4-35B-A3B lane. Every script starts and stops
its own server unless it says `--attach`; one GPU job per host at a time.

## Scripts

| Script | What it answers |
|---|---|
| `sweep_frontiers.py` | Incremental prefill and greedy decode from 2K to 64K in one growing session, per frontier CSV |
| `spark_campaign.sh` | The GB10 campaign: BF16 and FP8 PLE frontier sweeps x3, MTP-off, 8K and 256K probes |
| `chunk_ab.sh` | Prefill chunk ladder at one context, one start per rung |
| `expert_cache_ab.sh` | Whether a prefill width touches the expert slot pool, and the shutdown hit/miss counters |
| `route_lru_sim.py` | Offline slot-policy replay over `DS4_QWEN4_ROUTE_DUMP` (LRU and fill-only) |
| `summarize_campaign.py` | Per-frontier medians over campaign runs |
| `probe_prefill.py` | One cold prefill at a target size, one token |
| `probe_reuse.py` | Cold prefill, exact-prefix extension, identical resend |
| `probe_turns.py` | Agent-shaped second turn: content only, plus reasoning, exact repeat |
| `bench_lane.sh` | Three greedy requests against a running or launchable lane |
| `bench_serve.sh` | One fresh server per pool arm, three greedy requests |
| `bench_prefill_width.sh` | One fresh server per chunk width, three greedy requests |
| `probe_h2d_copy.cu` | Expert-slice upload rate from each mmap source shape |

## Engine diagnostics

Environment variables read by the Qwen4 lane, all off by default:

| Variable | Effect |
|---|---|
| `DS4_QWEN4_MOE_CACHE_MIB` | Expert slot pool size; 0 disables the cache, which the admission quote refuses because the cache is what makes the routed experts streamable |
| `DS4_QWEN4_ROUTE_DUMP` | Append each MoE layer's `(layer, rows, used, ids)` routing map to a file for `route_lru_sim.py` |
| `DS4_QWEN4_CACHE_PROBE=1` | Per-token readback and fill milliseconds in the decode cache route |
| `DS4_QWEN4_MOE_ASYNC=0` | Blocking expert fill instead of the async default |
| `DS4_QWEN4_NO_RESIDENT_DENSE` | Keep the dense spans in the map instead of promoting them |
| `DS4_QWEN_PREFILL_CHUNK` | `auto`, or 1-16384 rows; auto is 2048 below 32K context and 1024 above |

## Evidence rules

- The first request after a start is cold for the PLE cache; report it as the
  cold row and use the second request for the steady rate.
- `sweep_frontiers.py` counts `prompt - cached` rows over TTFT. A frontier
  with `cached 0` is a full prefill, not an incremental one.
- Keep the raw CSV. `summarize_campaign.py` only aggregates it.
