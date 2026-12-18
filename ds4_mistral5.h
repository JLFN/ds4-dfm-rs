#ifndef DS4_MISTRAL5_H
#define DS4_MISTRAL5_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Mistral 5 (Nano 95B-A7B, Flash 422B-A24B, synthetic Mini) contract and
 * reference state. Ported from pr-1421 (0454c459) ds4.c:1141-1194 and
 * ds4.h:326-327,555-556. Every shape-specific value comes from the GGUF
 * metadata validated in ds4_mistral5_bind.inc. */

#define DS4_M5_MAX_LAYER 64

typedef struct {
    char mixer; /* 0, 'M' (Gated DeltaProduct), '*' (NoPE MQA with DSA) */
    char ffn;   /* 0, '-' (dense MLP), 'E' (Latent Shortcut MoE) */
} ds4_mistral5_block;

typedef struct {
    uint32_t n_blocks;
    ds4_mistral5_block block[DS4_M5_MAX_LAYER];
    uint32_t wide_residual_count;
    float    wide_residual_max_forget;
    uint32_t gdp_qk_head;
    uint32_t gdp_v_head;
    uint32_t gdp_qk_head_dim;
    uint32_t gdp_v_head_dim;
    uint32_t gdp_conv_kernel;
    uint32_t gdp_num_householder;
    float    gdp_decay_lower_bound;
    uint32_t expert_latent_dim;
    float    routed_scale;
    bool     router_bias_logit;
    float    sqrelu_clamp;
    uint32_t dsa_n_head;
    uint32_t dsa_head_dim;
    uint32_t dsa_top_k;
} ds4_mistral5_cfg;

extern ds4_mistral5_cfg g_ds4_m5;

/* Family and per-block predicates (pr-1421 ds4.c:1172-1194). Defined in
 * ds4_mistral5_bind.inc, where ds4.c's shape macros are visible. */
static bool ds4_model_is_mistral5(void);
static bool ds4_m5_has_mixer(uint32_t il);
static bool ds4_m5_is_gdp(uint32_t il);
static bool ds4_m5_is_attn(uint32_t il);
static bool ds4_m5_is_dense_ffn(uint32_t il);
static bool ds4_m5_is_moe(uint32_t il);

/* Phase 2 CPU reference: per-token logits over the mapped GGUF weights.
 * Implemented in ds4_mistral5_ref.inc. */
typedef struct ds4_m5_ref_state ds4_m5_ref_state;

ds4_m5_ref_state *ds4_m5_ref_state_new(const void *model, const void *weights,
                                       uint32_t ctx_cap);
void ds4_m5_ref_state_free(ds4_m5_ref_state *st);
void ds4_m5_ref_state_reset(ds4_m5_ref_state *st);
int ds4_m5_ref_forward_token(ds4_m5_ref_state *st, const void *model,
                             const void *weights, int token, uint32_t pos,
                             float *logits, uint32_t logits_cap);

#ifdef __cplusplus
}
#endif

#endif /* DS4_MISTRAL5_H */
