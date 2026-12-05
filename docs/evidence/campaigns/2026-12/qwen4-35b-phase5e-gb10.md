# Qwen4-35B Phase 5e: first GX10 contact

Host: gx10-e1d2 (DGX Spark, GB10, 121 GB unified, CUDA 13.0, sm_121a,
nvidia-clocks.service active, GPU otherwise idle). Artifact copied to
/home/leandro/qwen4-art/MQ-Q4K-SSD-PLE-BF16 on /dev/nvme0n1p2 (59 GiB,
GGUF sha256 OK, four 10,240,262,144-byte PLE shards), not /mnt/models.
Branch b8cd57ed plus the coherent-fallback fix below.

## Admission

`--check-config` with `DS4_QWEN4_MOE_CACHE_MIB=18432`,
`DS4_QWEN_PLE_CACHE_MB=2048`, 2048-row chunk:

| ctx | errors | total | available |
|---:|---:|---:|---:|
| 8192 | 0 | 27,802,128,672 | 126,307,033,088 |
| 131072 | 0 | (passes) | |
| 1048576 | 0 | (passes) | |

The 1,048,576-token contract is admitted and served on this host; 18,432
MiB is 256 slots/layer, so every routed expert is resident.

## Failure of the default weight policy

Every chat request at every chunk width (256, 512, 2048, 4096) returned
500 with `Qwen4Exp prefill failed at token range 0:N` and the server log:

    CUDA model range copy failed for routed_expert_weights at 0.00/144.00 MiB:
    invalid argument (serving mapped)
    Qwen4 forward failed at moe (layer 0 rows 2048 pos 0)

Root cause: the unified eager branch of `cuda_model_map_register`
(ds4_cuda.cu:5750) returns after "skipping full host registration"
without setting `g_model_coherent_direct_map`, while the map is coherent
and unpinned. A later range copy whose source intersects an earlier
registration fails with EINVAL (the straddle case documented at
cuda_model_range_ptr), and the fallback at ds4_cuda.cu:3734 returns NULL
because no direct-map flag is set. Prefill then dies at the first MoE
layer.

Workaround that serves today: `DS4_WEIGHT_RESIDENCY=mapped` takes the
register path ("CUDA registered 20.53 GiB model mapping for device
access") and every arm runs.

Fix, measured: set `g_model_coherent_direct_map = model_map` in the
unified eager skip branch, so the failed copy degrades to mapped-serve
instead of NULL. With the fix the default policy returns 200 for the
2.8K prompt at 2048 rows: prefill 253.0 tok/s (11.87 s TTFT), decode
19.9, answer hash matching the mapped arm. The fallback retries the
failed promotion per range, which is why it is slower than the register
path; the failure-path latch is future work. The same binary on the 4070
SUPER is unchanged: 651.1 tok/s prefill, 41.2 decode, hash fb8c.

Measured after the fix (workaround arm, 2.8K prompt, greedy, all experts
resident):

| ctx | chunk | prefill tok/s (cold) | decode cold | decode warm |
|---:|---:|---:|---:|---:|
| 8192 | 256 | 488.7 | 26.2 | 29.6 |
| 8192 | 2048 | 540.3 | 25.9 | 29.1 |
| 8192 | 4096 | 552.3 | 26.1 | 29.4 |
| 131072 | 2048 | 539.2 | 27.1 | 29.3 |
| 1048576 | 2048 | 543.9 | 26.1 | 29.5 |

Expert-cache hit 91.3-94.5% over each three-run arm, zero evictions,
4.8-5.8 GiB uploaded; blk.40 is outside the cache. Resend at 2048 rows
caches 2,048 of 2,973 tokens (the chunk-boundary reuse seen on the 4070);
the 4096-row arm caches none.

## Reading

- The 1M context contract is real on this host: admitted and served.
- This lane is slower than the 4070 SUPER on the same artifact (552 vs
  690 prefill, 29 vs 53 decode) even with every expert resident. Both
  hosts sit far above their bandwidth floors (GB10: 540 MiB/token of
  expert reads is about 2.0 ms, measured 34 ms/token), so the fixed
  per-token cost, not expert traffic, is the next target (5e.5) and MTP
  is the multiplier (5e.6).
- The default GB10 policy must not ship while it returns NULL from the
  range fallback; the coherent-map fix is the prerequisite for any GX10
  launcher.
