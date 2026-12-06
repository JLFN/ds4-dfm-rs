# Per-layer embedding (PLE) reads from SSD

## Applicability and state

Qwen3.8 gathers sparse embedding rows from a sidecar into a bounded page cache. Identify physical row width, page size, format and source scale. Its BF16 and FP8 sidecars have 320- and 160-byte rows respectively. Cache the stored representation. Both paths deliver BF16 rows downstream.

The row width is data from the manifest or host descriptor, not a build constant: Qwen4-35B uses 128-value rows (256 B BF16, 128 B FP8). The 128-row widths divide 4 KiB, so those rows never straddle a page; the decoder still accepts a two-segment view. Keep the 3.8 aggregate checks exact at width 160 and validate other artifacts structurally until their release totals are pinned.

## Prefill and decode

During prefill the next chunk's tokens are already known. Prefetch its pages while the current chunk's decoder layers run. Choose cache capacity and associativity for all active streams. During generation the next token depends on sampling, so separately measure miss latency, demand reads and the smaller FP8 working set.

## Validated and rejected techniques

With first-fit eviction, increasing Qwen's workers from 16 to 64 cut 32K prefill from 597 to 339 tok/s. A true LRU victim and next-chunk lookahead protected prefetched pages. In the full September 4 round, 65K cold gather wait fell from 59.5 to 3.8 s. A separate base-Q5 incremental 2K–64K sweep on commit 84d183c measured BF16 → FP8 at 1,245.1 → 1,323.1 prefill and 28.59 → 28.93 decode tok/s.

## Numerical constraints and performance bound

Use the sidecar's BF16-rounded scaled E4M3 values and verify the gather against its source. Snapshot identity must include the effective format. For random I/O, measure distinct 4 KiB page misses per chunk and achieved IOPS on the actual corpus. Only the wait exposed after GPU overlap contributes to wall time.

## Implementation and evidence

[PLE cache](../../../ds4_ple.c) · [CUDA gather](../../../cuda/qwen38_ple.cu) · [Format fixture](../../../tests/test_ple_fp8.py) · [Cache and prefetch campaign](../../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md) · [Paired FP8 sweep](../../models/qwen38-ple-fp8.md) · [Qwen4 128-row decoder](../../../ds4_qwen4_ple.h) · [Qwen4 CUDA gather](../../../cuda/qwen4_ple.cu) · [Serving and cache record](../../evidence/campaigns/2026-12/qwen4-35b-optimization-2026-12-06.md)

Cold 2K gathering drops from 723 major faults to zero. [Xing mapped embedding row prefetch](../../evidence/campaigns/2026-12/xing41-optimization.md#mapped-embedding-row-prefetch)
