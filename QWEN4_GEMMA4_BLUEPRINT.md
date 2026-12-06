# Porting the Gemma-4 12 GiB Fast-Path Blueprint to Qwen4-35B-A3B (`MQ-Q4K`)

## 1. Engineering Verdict: Can Q4_K Qwen4 Match Gemma-4's ~2,700 tok/s Prefill and ~85-105 tok/s Decode?

**Yes — even without hVQ.** Qwen4-35B-A3B actually has **fewer active parameters per token (3.0B)** than Gemma-4-26B-A4B (**3.8B**), and Q4_K MMQ (`dp4a`/`mma`) is even cheaper to decode per weight than VQ codebook lookups.

Gemma-4 reaches **2,433-2,788 tok/s prefill** and **83-109 tok/s MTP decode** on the RTX 4070 SUPER (`docs/models/gemma4-vq.md:237-286`) because of **five architectural choices** that Qwen4 currently lacks:

| Mechanism | Gemma-4 (`ds4_gemma4_*`, `cuda/gemma4_*`) | Qwen4 Today (`ds4.c`, `ds4_qwen4_cache.inc`) | Result of Porting to Qwen4 |
|---|---|---|---|
| **Prefill chunk & MoE grouping** | `chunk = 1024..2048`; experts grouped once per chunk (`ds4_gemma4_graph.inc:927`); `gemma4_stream_warm` touches mmap at open (`1.4 -> 15+ GiB/s`) | `chunk = 256` (`serving_host.rs:51`); bypasses cache (`n_tokens == 1u`, `ds4.c:27017`); re-reads 18.1 GB zero-copy over PCIe **11x** for 2.8K tokens | **1 pass** over cold experts per 2048-4096 rows + 35.5% VRAM cache hit bypass -> **~2,300-2,800 tok/s prefill** (~1.0-1.2 s TTFT on 2.8K) |
| **Scratch vs chunk decoupling** | Sliding rings + shared scratch keep `chunk = 1024-2048` under 2.07 GiB (`ds4_gemma4_plan.h:162-182`) | `hc`, `ple`, `gdn_ws`, `qsa_ws` all scale with `capacity`, costing ~1.7 GiB at `cap = 2048` | Tile HC/PLE/GDN/QSA at **256 rows** inside each layer, run MoE at **2048 rows** -> 256-row VRAM footprint with 2048-row expert reuse |
| **KV & attention formats** | `BF16` default + `FP8 E4M3` (`DS4_GEMMA4_FULL_KV=fp8`, `cuda/gemma4_attn_fp8.cuh`) + Tensor-Core `m16n8k16` (`gemma4_attn_mma.cuh`, `gemma4_attn_split_mma.cuh`) | `F32` default or `q8_0` K/V (`F32`-only indexer = 0.84 GB); 16-head QSA misses 24-head `gqa12` fast path (`ds4_cuda.cu:28994`) -> scalar CUDA cores | **BF16** (<=32K) and **FP8 E4M3** (128K, **1.63 GB** total KV+indexer vs 6.61 GB F32) + Tensor-Core GQA-8 sparse MMA for prefill, decode, and MTP |
| **Expert upload & hit path** | Pinned ring + `ds4_gpu_upload` (`ds4_gemma4_stream.inc:645-675`) + device-resident fast path (`gemma4_moe_persist.cuh`) | Blocking D2H `selected` + pageable H2D `slot_ids` 40x/tok + 3x 576 KiB blocking `cudaMemcpy`/miss | Contiguous 1.69 MiB `[gate,up,down]` slot + pinned async DMA overlapped with `qwen4exp_moe_finish` shared expert + device hit table |
| **MTP & 12 GiB admission** | Device token chain (`ds4_gemma4_mtp.inc`), multi-row verify (`rows 2..7`), `384 MiB` fit margin (`ds4_gemma4_plan.h:81`), host ring uncharged in VRAM (`serving_host.rs:902`) | MTP off (`Present`); verify (`rows=2`) & `blk.40` (`il=40`) miss cache -> quench; `ple` (0.54 GB) + `floor` (1.07 GB) + `token_embd` (0.54 GB) eat VRAM | **6,144 MiB** pool fits at 128K + FP8 KV; cached 2-row verify + cached `blk.40` projects **~85-100 tok/s** decode |

Why the physics works for 2,700 tok/s prefill on Qwen4: in a 6,144 MiB pool, **91 of 256 experts/layer (6.44 GB = 35.5%)** already sit in 504 GB/s GDDR6X. For a 2,800-token (or 4,096-token) chunk, the remaining <=165 cold experts/layer total **11.68 GB** across all 40 layers. Streamed once from open-warmed host RAM via `ds4_gpu_upload` (~27.5 GB/s PCIe Gen4 x16 = **0.42 s**) while overlapping 3.0B-active MMQ/Tensor-Core compute (~0.35-0.45 s) in a 2-layer double buffer, a 2,800-token prompt completes in **~1.0-1.15 s (~2,450-2,800 tok/s)**.

---

## 2. Example Code 1: 2,700 tok/s Prefill — 256-Row Sub-Layer Tiling + 2048-Row Hybrid Cached/Streamed MoE

Keep `graph->sub_cap = 256` for HC/PLE/GDN/QSA workspaces (saving ~1.4 GiB VRAM at 128K) while raising `graph->moe_cap = 2048` (`hidden[0..1]` in BF16 or F32). Within each layer `il`, causal sub-layers step in 256-row tiles, then MoE executes **once** across all `rows` (`<= 2048`), reading VRAM-cached slots directly and double-buffering only missing experts on `upload->stream`:

```c
/* ds4_qwen4_prefill.inc -- Gemma-4 style wide MoE prefill with 256-row causal sub-tiles */
enum {
    QWEN4_SUB_TILE       = 256u,  /* bounds HC, PLE, GDN, QSA scratch at 128K */
    QWEN4_PREFILL_CHUNK  = 2048u, /* amortizes cold expert reads 8x vs 256 */
    QWEN4_STAGE_EXPERTS  = 176u,  /* max cold misses/layer when >=80 slots/layer are resident */
};

typedef struct {
    ds4_gpu_upload *upload;
    uint8_t        *pinned_ring;          /* 2 layers * QWEN4_STAGE_EXPERTS * 3 * stride */
    ds4_gpu_tensor *stage_vram[2];        /* double-buffered [QWEN4_STAGE_EXPERTS][3][stride] */
    int32_t        *merged_ids_pinned;    /* >=0: cache slot; <0: -(stage_idx + 1) */
} ds4_qwen4_prefill_streamer;

/* Touch all cold expert pages once at engine open (mirrors gemma4_stream_warm,
 * ds4_gemma4_stream.inc:501-531: raises mmap memcpy from 1.4 GiB/s to >15 GiB/s). */
static void qwen4_cache_warm_mmap(const ds4_qwen4_cache *c) {
    if (!c || !c->model || !c->model->map || getenv("DS4_QWEN4_MOE_WARM_OFF")) return;
    const uint8_t *map = (const uint8_t *)c->model->map;
    const uint64_t span = (uint64_t)c->n_expert * c->stride;
    volatile uint8_t sink = 0;
    for (uint32_t il = 0; il < c->n_layer; il++) {
        const uint64_t offs[3] = { c->gate_off[il], c->up_off[il], c->down_off[il] };
        for (uint32_t k = 0; k < 3u; k++)
            for (uint64_t o = 0; o < span; o += 4096u) sink ^= map[offs[k] + o];
    }
    (void)sink;
}

/* Layer loop sketch inside qwen4exp_graph_forward_chunk_impl (ds4.c:29258):
 * 1) Run PLE/HC/Attention-or-GDN in causal 256-row slices (exact state order, tiny scratch).
 * 2) Launch shared expert on compute stream, then run one grouped 2048-row MoE pass. */
static bool qwen4_layer_forward_wide(
        ds4_qwen_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
        ds4_ple_store *ple_store, const ds4_qwen_ple_cuda_handle *ple_cuda,
        uint32_t il, uint32_t pos0, uint32_t rows) {
    const ds4_layer_weights *layer = &w->layer[il];
    for (uint32_t off = 0; off < rows; off += QWEN4_SUB_TILE) {
        const uint32_t sub = (rows - off < QWEN4_SUB_TILE) ? (rows - off) : QWEN4_SUB_TILE;
        ds4_gpu_tensor cur_sub = ds4_gpu_tensor_slice_rows(g->hidden[0], off, sub);
        ds4_gpu_tensor nxt_sub = ds4_gpu_tensor_slice_rows(g->hidden[1], off, sub);
        if (il == 1u && !qwen4exp_ple_forward_slice(&g->ple, ple_cuda, m, &layer->qwen_ple,
                                                    &cur_sub, off, sub)) return false;
        if (!qwen4exp_hc_begin(&g->hc, m, &layer->qwen_attn_hc, &cur_sub, sub, false))
            return false;
        const bool attn_ok = ds4_qwen4exp_layer_is_full_attention(il)
            ? qwen4exp_qsa_forward(&g->qsa_ws, &g->qsa_state[il], m, &layer->qwen_qsa,
                                   g->hc.mixed, g->block, sub, pos0 + off, NULL)
            : qwen4exp_gdn_forward(&g->gdn_ws, &g->gdn_state[il], m, &layer->qwen_linear_attn,
                                   g->hc.mixed, g->block, sub);
        if (!attn_ok || !qwen4exp_hc_finish_begin(&g->hc, m, &layer->qwen_ffn_hc,
                                                  &cur_sub, g->block, &nxt_sub, sub, false))
            return false;
        /* Copy 256 mixed FFN input rows into wide ffn_in[off..off+sub] */
        if (!ds4_gpu_tensor_copy_rows(g->ffn_in, off, g->hc.mixed, 0, sub, DS4_N_EMBD))
            return false;
    }
    /* Single 2048-row MoE: hits read c->slots in GDDR6X; misses DMA once into stage_vram[il&1]
     * while shared-expert GEMMs (qwen4exp_moe_shared_launch) run concurrently on the GPU. */
    return qwen4_moe_forward_grouped_hybrid(&g->moe_ws, m, layer, g->ffn_in, g->hidden[0],
                                            g->hidden[1], rows, il);
}
```

---

## 3. Example Code 2: `BF16` and `FP8 E4M3` Context + Tensor-Core GQA-8 QSA Attention

Qwen4-35B QSA has `16` query heads and `2` KV heads (**GQA group = 8**, identical to Gemma-4 full attention in `cuda/gemma4_attn_mma.cuh` and `cuda/gemma4_attn_split_mma.cuh`) with `head_dim = 256` and `top_k = 2048` selected keys per row. Replace the F32-only indexer + scalar QSA fallback with a unified `DS4_QWEN4_KV={bf16,fp8,q8_0,f32}` contract covering **both** K/V and the 128-dim indexer cache:

- **BF16 (`DS4_QWEN4_KV=bf16`, default <=32K)**: K/V `2,048 B/row`, indexer `256 B/row` -> **0.80 GB** at 32K (lossless checkpoint dtype).
- **FP8 E4M3 (`DS4_QWEN4_KV=fp8`, default 128K on 12 GiB)**: Combined Solar/Gemma4 row layout (`cuda/gemma4_attn_fp8.cuh:9-10`):
  `E4M3 K [2][256] | E4M3 V [2][256] | fp16 k_scale[2] | fp16 v_scale[2]` = **1,032 B/row**, plus E4M3 `raw_index`/`pooled_index` (`128 B + fp16 scale` = **130 B/row**) -> **1.63 GB total across all 10 trunk QSA layers at 128K** (down from 6.61 GB F32 and 2.23 GB mixed `q8_0`+F32).

```cuda
/* cuda/qwen4_qsa_mma.cuh -- Gemma-4 m16n8k16 Tensor-Core QSA for GQA-8 (16Q / 2KV, D=256) */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

/* Combined FP8 QSA row: 512B K + 512B V + 4x fp16 per-KV-head scales = 1032B (16B-aligned: 1040B) */
enum {
    QWEN4_QSA_D         = 256u,
    QWEN4_QSA_KV_HEADS  = 2u,
    QWEN4_QSA_GROUP     = 8u,    /* 16 query heads / 2 KV heads -- matches Gemma-4 G4_SMMA_GROUP */
    QWEN4_QSA_TK        = 32u,   /* 32 sparse-selected keys per MMA tile */
    QWEN4_FP8_ROW_BYTES = 1040u, /* 512 K + 512 V + 8B scales + 8B pad for uint4 ld/st */
};

/* Reuse Gemma-4 hardware E4M3x8 -> half8 decode (cuda/gemma4_attn_mma.cuh:134-152) */
__device__ __forceinline__ uint4 qwen4_fp8_decode8(uint2 codes, __half scale) {
    const float s = __half2float(scale);
    const float2 f0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)(codes.x & 0xffffu), __NV_E4M3)));
    const float2 f1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)(codes.x >> 16u), __NV_E4M3)));
    const float2 f2 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)(codes.y & 0xffffu), __NV_E4M3)));
    const float2 f3 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)(codes.y >> 16u), __NV_E4M3)));
    const __half2 h0 = __floats2half2_rn(f0.x * s, f0.y * s);
    const __half2 h1 = __floats2half2_rn(f1.x * s, f1.y * s);
    const __half2 h2 = __floats2half2_rn(f2.x * s, f2.y * s);
    const __half2 h3 = __floats2half2_rn(f3.x * s, f3.y * s);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

/* Prefill QSA Tensor-Core kernel: 1 CTA per (kv_head, 2 query rows) -> M = 2 * 8 = 16 rows
 * fills m16n8k16 100%, gathering 32 sparse token indices per step with zero score_scratch.
 * For decode + MTP verify (rows = 1..4), launch split-K over selected_cap=2051 in 64-key spans
 * (exact port of g4_attn_split_mma_kernel<FP8> in cuda/gemma4_attn_split_mma.cuh:63). */
template <bool FP8>
__global__ void __launch_bounds__(256, 2) qwen4_qsa_sparse_mma_gqa8_kernel(
        float *out, const float *query, const float *gate,
        const void *kv_cache, const int32_t *selected, const uint32_t *counts,
        uint32_t rows, uint32_t selected_cap, uint32_t cache_cap) {
    /* M = 16 (2 tokens * 8 GQA heads), N = 32 gathered sparse keys, K = 256:
     * 1. Stage Q[16][256] once in shared memory (bf16 for BF16 KV, fp16 for FP8 KV).
     * 2. Loop base = 0 .. max(count0, count1) step 32:
     *    - Gather K[token_idx] for 32 selected indices (decoding E4M3 via qwen4_fp8_decode8).
     *    - Compute S[16][32] = Q * K^T with mma.sync.aligned.m16n8k16 (scale = 1/sqrt(256) = 0.0625f).
     *    - Mask invalid/unselected slots per token, update online F32 softmax (m, l), rescale O.
     *    - Gather V[token_idx] into the same 16 KiB shared buffer, compute O += P * V via m16n8k16.
     * 3. Normalize O / l, multiply by sigmoid(gate), write out[row, kv_head*8 + h, d]. */
}
```

---

## 4. Example Code 3: Gemma-4-Style Multi-Row Cached MTP (`blk.40.nextn`) + Async Pinned Slot Pool

To get Gemma-4's MTP speedup on 12 GiB without tripping the 12-cycle quench (`ds4.c:82330`):
1. Include `blk.40` in `ds4_qwen4_cache` (`n_layer = 41` when `mtp_mode != Off`) with contiguous `[gate, up, down]` slots (`3 * stride = 1.6875 MiB`, **one** async H2D copy per miss).
2. Generalize `qwen4_cache_route` to `rows = 1..4` with Gemma-4's **pin-before-evict** pass (`ds4_gemma4_stream.inc:834-837`), pinned `ids`/`slot_ids`, and shared-expert overlap.
3. Keep draft token selection on the device (`ds4_gemma4_mtp.inc:71-76`), and run `ds4_mmq_q4_K_moe_pair_raw_vec` per row during `rows = 2` verify (`ds4_cuda.cu:34756`) so row 0 stays bit-identical to plain decode.

```c
/* ds4_qwen4_cache.inc -- Contiguous 1-DMA slot + pin-first multi-row route (rows = 1..4) */
static bool qwen4_cache_route_rows(ds4_qwen4_cache *c, uint32_t il,
                                   const ds4_gpu_tensor *selected, uint32_t rows) {
    const uint32_t total = rows * c->n_used; /* 8 for decode, 16 for 2-row MTP verify */
    if (!c || il >= c->n_layer || rows == 0u || total > QWEN4_CACHE_MAX_IDS ||
        total > c->slots) return false;

    /* Caller already launched shared-expert GEMMs on compute stream to overlap this D2H + H2D */
    if (!ds4_gpu_read_pinned_sync(selected, c->pinned_ids, total * sizeof(int32_t)))
        return false;

    if (++c->epoch == 0u) {
        memset(c->pinned_epoch, 0, (size_t)c->n_layer * c->slots * sizeof(uint64_t));
        c->epoch = 1u;
    }
    /* Pass 1 (Gemma-4 pin-first, ds4_gemma4_stream.inc:834): pin every hit in the verify batch
     * so an early miss in row 0 can never evict an expert that row 1 already hits. */
    for (uint32_t i = 0; i < total; i++) {
        const uint32_t e = (uint32_t)c->pinned_ids[i];
        if (e >= c->n_expert) return false;
        const int32_t s = c->slot_of[(size_t)il * c->n_expert + e];
        if (s >= 0) c->pinned_epoch[(size_t)il * c->slots + (uint32_t)s] = c->epoch;
    }

    /* Pass 2: stage misses into pinned ring and enqueue ONE contiguous 1.69 MiB DMA per miss */
    const bool queued = c->upload && !ds4_gpu_capture_active();
    bool ordered = false;
    for (uint32_t i = 0; i < total; i++) {
        const uint32_t e = (uint32_t)c->pinned_ids[i];
        int32_t s = c->slot_of[(size_t)il * c->n_expert + e];
        if (s < 0) {
            const bool hazard = (c->free_slots[il] == 0u);
            s = hazard ? qwen4_cache_evict_unpinned(c, il, c->epoch)
                       : (int32_t)(--c->free_slots[il]);
            if (s < 0) return false;
            if (queued && hazard && !ordered) ordered = ds4_gpu_upload_begin(c->upload);
            uint8_t *stage = qwen4_ring_take(c, 3u * c->stride); /* contiguous [gate|up|down] */
            qwen4_stage_pack_expert(c, stage, il, e);
            const uint64_t dst = ((uint64_t)il * c->slots + (uint32_t)s) * (3u * c->stride);
            if (!(queued ? ds4_gpu_upload_enqueue(c->upload, c->pool, dst, stage, 3u * c->stride)
                         : ds4_gpu_tensor_write(c->pool, dst, stage, 3u * c->stride)))
                return false;
            c->slot_of[(size_t)il * c->n_expert + e] = s;
            c->key_of[(size_t)il * c->slots + (uint32_t)s] = (int32_t)(il * c->n_expert + e);
            c->stats.misses++;
        } else {
            c->stats.hits++;
        }
        c->used[(size_t)il * c->slots + (uint32_t)s] = ++c->clock;
        c->pinned_epoch[(size_t)il * c->slots + (uint32_t)s] = c->epoch;
        c->pinned_slots[i] = s;
    }
    if (queued && !qwen4_ring_publish_to_compute(c)) return false;
    return ds4_gpu_write_pinned_async(c->slot_ids, c->pinned_slots, total * sizeof(int32_t));
}
```

---

## 5. 12 GiB Memory Quote & Gemma-4-Style Serving Profiles (`crates/ds4-core/src/serving_host.rs`)

Adopt Gemma-4's exact two-tier 12 GiB serving policy (`docs/models/gemma4-vq.md:172-198, 273-277`):

```rust
// crates/ds4-core/src/serving_host.rs -- Gemma-4 12 GiB parity rules for ModelFamily::Qwen4
const QWEN4_FIT_MARGIN_BYTES: u64 = 384 * MIB; // matches G4_SESSION_FIT_MARGIN (ds4_gemma4_plan.h:81)

fn qwen4_discrete_quote_adjust(facts: &mut EngineFacts, shape: Shape, integrated: bool, mtp_on: bool) {
    // 1. PLE cache is posix_memalign + cudaHostRegister (host RAM), never discrete VRAM.
    if !integrated {
        facts.ple_bytes = Some(0); // enforce MemAvailable >= ple_cache + 2 GiB on host side instead
        facts.fit_headroom_bytes = Some(QWEN4_FIT_MARGIN_BYTES);
    }
    // 2. Keep token_embd.weight (540 MB) host-mapped; keep blk.40 dense (68 MB) cold when !mtp_on.
    if facts.qwen4_pool_bytes.is_some() {
        let cold = qwen4_cold_expert_bytes(shape)
            .saturating_add(qwen4_token_embd_bytes(shape))
            .saturating_add(if mtp_on { 0 } else { qwen4_nextn_dense_bytes(shape) });
        facts.shared_weights_bytes = facts.shared_weights_bytes.map(|w| w.saturating_sub(cold));
    }
}
```

### Resulting 12 GiB RTX 4070 SUPER Serving Profiles (11.50 GB Free VRAM)

1. **Daily Agent / Coding Profile (`ctx <= 32K`, `BF16` KV + `6,144 MiB` Pool + MTP On)**:
   - Dense VRAM `2.93 GB` + Pool `6.44 GB` (88 slots x 41 layers, ~92% hit) + 32K BF16 QSA+GDN+256-tiled scratch `1.38 GB` + PLE VRAM `0 GB` (2 GiB in host RAM) + Margin `0.40 GB` = **11.15 GB <= 11.50 GB**.
   - Expected throughput: **~2,400-2,800 tok/s prefill**, **~85-100 tok/s MTP decode**.
   ```bash
   DS4_QWEN4_KV=bf16 DS4_QWEN4_MOE_CACHE_MIB=6144 DS4_QWEN4_PREFILL_CHUNK=2048 \
     DS4_QWEN_PLE_CACHE_MB=2048 ./ds4-server --cuda -m "$QWEN4_GGUF" -c 32768 \
     --mtp-mode on --mtp-draft 2
   ```

2. **Long-Context 128K Profile (`ctx = 131072`, `FP8 E4M3` KV/Indexer + `5,888 MiB` Pool + MTP On)**:
   - Dense VRAM `2.93 GB` + Pool `6.17 GB` (85 slots x 41 layers, ~90.5% hit) + 128K FP8 QSA (10 trunk + 1 MTP = `1.79 GB`) + GDN/256-tiled scratch (`0.21 GB`) + Margin `0.40 GB` = **11.50 GB** (or `6,144 MiB` pool at `11.19 GB` if GDN recurrent state uses BF16 or `5,632 MiB` pool with extra margin).
   - Expected throughput: **~1,700-2,300 tok/s prefill**, **~75-90 tok/s MTP decode** (matching or beating Gemma-4's 1,668 prefill / 58.1 decode at 128K because Qwen4 QSA attends to top-2048 sparse tokens rather than dense 128K keys).
   ```bash
   DS4_QWEN4_KV=fp8 DS4_QWEN4_MOE_CACHE_MIB=5888 DS4_QWEN4_PREFILL_CHUNK=2048 \
     DS4_QWEN_PLE_CACHE_MB=2048 ./ds4-server --cuda -m "$QWEN4_GGUF" -c 131072 \
     --mtp-mode on --mtp-draft 2
   ```
