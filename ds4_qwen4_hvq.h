#ifndef DS4_QWEN4_HVQ_H
#define DS4_QWEN4_HVQ_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds4_gpu_tensor ds4_gpu_tensor;

/* One GVQ1 matrix or GVBC book of the Qwen4-35B hVQ artifact, described in
 * the model map. The header-relative spans are parsed from the GVQ1 header on
 * the host; the device builder resolves each tensor's map range once, at
 * bind time, and turns them into pointers.
 *
 * kind: 0 matrix, 1 the gate/up book, 2 the down book. `expert` and `proj`
 * (0 gate, 1 up, 2 down) index the layer plan's matrix table. */
typedef struct {
    uint64_t offset, bytes;
    uint64_t gain_rel, main_rel, plane_rel;
    uint32_t rows, cols, k;
    uint32_t layer, expert, proj;
    uint32_t kind;
} ds4_qwen4_hvq_source;

/* Resolve every source into one device plan of `layers` entries and take
 * ownership of the returned tensor. 0 on failure (nothing returned). */
int ds4_gpu_qwen4_hvq_plan(ds4_gpu_tensor **out, const void *model_map,
    uint64_t model_size, const ds4_qwen4_hvq_source *sources,
    uint32_t count, uint32_t layers, uint32_t n_used);

/* Q4K-style global LRU slot cache for GVQ1 experts
 * (DS4_QWEN4_MOE_CACHE_MIB). The cache is created by the plan builder with
 * every expert host-cold; a decode route fills the selected (layer, expert)
 * blobs into a slot and rewrites that plan entry to the slot. NULL when the
 * knob is unset. */
void *ds4_gpu_qwen4_hvq_cache(void);
uint32_t ds4_gpu_qwen4_hvq_cache_layers(const void *cache);
int ds4_gpu_qwen4_hvq_cache_route(void *cache, uint32_t layer,
    const ds4_gpu_tensor *selected, uint32_t n_rows,
    uint32_t *cpu, uint32_t *ncpu);
ds4_gpu_tensor *ds4_gpu_qwen4_hvq_cache_ids(void *cache);
void ds4_gpu_qwen4_hvq_cache_free(void *cache);

/* Whether the plan points at a device-resident copy of the expert blobs and
 * books (the Gemma hVQ placement), rather than the registered host map. */
int ds4_gpu_qwen4_hvq_experts_on_device(void);

/* Copy the dense skeleton spans to device memory and publish them over the
 * mapped experts, so decode does not read the every-token weights over PCIe.
 * `offsets`/`sizes` are the merged contiguous dense spans of the model map.
 * 0 on failure; any span that cannot be allocated stays mapped. */
int ds4_gpu_qwen4_hvq_promote_dense(const void *model_map, uint64_t model_size,
    const uint64_t *offsets, const uint64_t *sizes, uint32_t count);

/* Routed expert gate and up for one layer. ids is [tokens * n_used] in
 * token-major assignment order; gate and up are [assignments * out_dim].
 * Each row is the GVQ1 restore's arithmetic: bf16(gain * codeword) times
 * bf16(activation), accumulated in f32, matching the generic VQ path. */
int ds4_gpu_qwen4_hvq_gate_up_tensor(ds4_gpu_tensor *gate,
    ds4_gpu_tensor *up, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
    const ds4_gpu_tensor *plan, uint32_t layer, uint32_t in_dim,
    uint32_t out_dim, uint32_t n_tokens, uint32_t n_used);

/* Routed expert down for one layer: ids is [assignments] (one id each),
 * x is [assignments * in_dim], out is [assignments * out_dim]. */
int ds4_gpu_qwen4_hvq_down_tensor(ds4_gpu_tensor *out,
    const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
    const ds4_gpu_tensor *plan, uint32_t layer, uint32_t in_dim,
    uint32_t out_dim, uint32_t assignments);

/* Decode-only CPU cold-layer path (llama.cpp -ncmoe shape). The first N
 * layers keep their experts host-cold and run on the CPU AVX2; the device
 * cache serves the remaining layers. */
int ds4_gpu_qwen4_hvq_cpu_layers(void);
int ds4_gpu_qwen4_hvq_cpu_layer(ds4_gpu_tensor *down,
    const ds4_gpu_tensor *input, const ds4_gpu_tensor *ids,
    const ds4_gpu_tensor *weights, uint32_t layer, uint32_t hidden,
    uint32_t ff, uint32_t n_tokens, uint32_t n_used);

/* Gemma-4 MOE_MISS=cpu policy: compute only the listed assignments on the
 * host pool and overwrite their routed_down rows (the GPU skipped them). */
int ds4_gpu_qwen4_hvq_cpu_miss(ds4_gpu_tensor *down,
    const ds4_gpu_tensor *input, const ds4_gpu_tensor *ids,
    const ds4_gpu_tensor *weights, uint32_t layer, uint32_t hidden,
    uint32_t ff, uint32_t n_tokens, uint32_t n_used,
    const uint32_t *assign, uint32_t count);

#ifdef __cplusplus
}
#endif

#endif
