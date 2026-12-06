# Qwen4-35B expert-cache baseline, 2026-12-06

Host: RTX 4070 SUPER (12,282 MiB, sm_89), lane
release/qwen4-35b/deploy-linux-x86_64-sm89 at 546583c5 plus the
DS4_QWEN4_ROUTE_DUMP diagnostic.

## The prefill never touches the slot pool

Two 8,013-token requests ran against the 8K shape (pool 4,608 MiB, chunk
auto = 2,048, reuse off, MTP on). The shutdown line was

    Qwen4 expert cache: 2730 slots, hits 20844 misses 4116 evictions 1386
    (83.5% hit), uploaded 6946 MiB

hits + misses = 24,960 = 78 x 40 layers x 8 used. All 78 routed rows are the
47+31 decode rows of the two requests (draft and verify rows included); a
prefill routed through the pool would have added about 650,000 lookups.
Uploaded 6,946 MiB = 4,116 misses x 1.6875 MiB, so every fill also belongs
to that decode tail. This is the code path at ds4.c:27056: the slot branch
requires `n_tokens <= cache->max_rows` (2).

Rates in expert-cache-ab/results.csv:

| arm | prompt | prefill tok/s | TTFT s |
|---|---|---|---|
| ctx 8192, pool 4608, run a | 8,013 | 1,437.8 | 5.58 |
| ctx 8192, pool 4608, run b | 8,013 | 1,438.5 | 5.58 |

A pool of 0 is refused by the admission quote (`quote_overflow`): the cache
is what makes the routed experts streamable, so the quote counts them as
resident without it. The two rows named `8k-pool512` were taken after the
restore step had already brought up the 128K lane (chunk 1,024); they are a
128K-context chunk-1,024 reference, not a pool-512 arm.

## Routing map replay

route-8k/sim.txt replays the dump. The boot prewarm contributes two 256-row
layers, then the request arrives as 2,048 x 3 + 1,869. Distinct
(layer, expert) pairs read per real chunk: 5,932, 4,288, 4,338, 4,701, and
each chunk repeats 97, 91, 80 percent of the previous chunk's pairs. The
prompt is repeated filler, so this is an upper bound on real-text overlap;
mark it unverified for diverse prompts.

Policy replay over those reads:

| slots (pool) | evict-on-miss LRU, cross-chunk | fill-only, never evict |
|---|---|---|
| 2,730 (4,608 MiB, 128K shape) | 0% | 17.6%, 17.0%, 23.5% |
| 3,370 (5,632 MiB, 8K cap) | 0%, 0%, 892 once | 28.7%, 27.8%, 33.3% |
| 10,240 (17,280 MiB, Spark) | 97-100% after one chunk | 95-100% after one chunk |

Capacity below one chunk's working set makes LRU useless across chunks: the
resident slots are the tail of the previous chunk's first-touch order and the
next chunk starts at the head. A fill-only pinned set keeps the head and does
better, but still serves less than a third of the reads at the 4070's largest
admitted pool.

Consequence for Phase B: a prefill slot path is worth building first for the
GB10 lane, where the 17,280 MiB pool covers the whole working set; the 4070
needs the pinned fill-only policy and should expect a prefill gain of at most
the share of expert reads it moves to the device.
