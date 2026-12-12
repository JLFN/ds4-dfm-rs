/* Phase E parity: the Qwen4-35B (16 query / 2 KV head, D = 256) P times V
 * tensor-core tile against the scalar value reduction it replaces.
 *
 * The tile (cuda/qwen4_qsa_pv.cuh) is reachable only under
 * DS4_QWEN4_QSA_PV=1 and on sm_89 / sm_121, so this test runs the same
 * attention call twice: DS4_QWEN4_QSA_PV unset (the scalar reduce) and set
 * (the tile). Both launches share the score kernel, so the only difference
 * is the value reduction. Cases cover a full 2,051-slot selection, a
 * partial 16-slot tail, a sub-chunk count, an empty count and a single
 * dominant (needle) key. F32 and q8_0 V caches are both checked.
 *
 * The tile rounds P and V to f16 (11 significand bits) while the scalar
 * reduce keeps f32, so the accepted gap is that product rounding, not a
 * change of the sum:
 *
 *   F32 V: max abs 8e-3, relative RMS 3e-3
 *   q8  V: max abs 1.2e-2, relative RMS 5e-3
 *
 * Nothing here is run by the author; the parent builds and gates it. */
#include "ds4_gpu.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    /* A prefill width: the tile serves rows >= 16 and narrower calls keep the
     * scalar reduce, so a smaller ROWS would compare scalar against scalar. */
    ROWS = 16,
    CACHE_CAP = 4096,
    SELECTED_CAP = 2051,
    HEADS = 16,
    KV_HEADS = 2,
    HEAD_DIM = 256,
    KV_DIM = KV_HEADS * HEAD_DIM,
    Q_DIM = HEADS * HEAD_DIM,
    NEEDLE_TOKEN = 3000,
};

#define PV_F32_MAX_ABS 8.0e-3f
#define PV_F32_REL_RMS 3.0e-3
#define PV_Q8_MAX_ABS 1.2e-2f
#define PV_Q8_REL_RMS 5.0e-3

#define REQUIRE(condition, message) do {                                      \
    if (!(condition)) {                                                       \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (message), __FILE__, __LINE__); \
        exit(1);                                                              \
    }                                                                         \
} while (0)

/* Same q8_0 block the cache store uses (ds4_cuda.cu:129-132). */
typedef struct {
    uint16_t d;
    int8_t qs[32];
} test_q8_block;

static uint16_t f32_to_half_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const uint32_t mant = x & 0x7fffffu;
    int exp = (int)((x >> 23) & 0xffu) - 127;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        const uint32_t shift = (uint32_t)(-14 - exp) + 13u;
        uint32_t m = (mant | 0x800000u) >> shift;
        const uint32_t rem = (mant | 0x800000u) & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) {
            m = 0u;
            exp++;
            if (exp > 15) return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)m);
}

static void q8_quantize(const float *src, uint32_t rows, uint32_t dim,
                        test_q8_block *dst) {
    const uint32_t blocks = dim / 32u;
    for (uint32_t row = 0; row < rows; row++) {
        for (uint32_t b = 0; b < blocks; b++) {
            const float *s = src + (uint64_t)row * dim + (uint64_t)b * 32u;
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; j++)
                amax = fmaxf(amax, fabsf(s[j]));
            const float scale = amax / 127.0f;
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            test_q8_block *block = dst + (uint64_t)row * blocks + b;
            block->d = f32_to_half_bits(scale);
            for (uint32_t j = 0; j < 32u; j++)
                block->qs[j] = (int8_t)lrintf(
                    fminf(127.0f, fmaxf(-127.0f, s[j] * inv)));
        }
    }
}

static int device_is_pv_arch(void) {
    /* Compiled as C: the runtime's struct tag is not a typedef. */
    struct cudaDeviceProp prop;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return 0;
    }
    return (prop.major == 8 && prop.minor == 9) ||
           (prop.major == 12 && prop.minor == 1);
}

static void upload_f32(ds4_gpu_tensor *dst, const float *src,
                       uint64_t count, const char *what) {
    REQUIRE(ds4_gpu_tensor_write(dst, 0, src, count * sizeof(*src)), what);
}

static void compare_f32(const char *name, const float *got, const float *want,
                        uint64_t count, float max_abs_limit,
                        double rel_rms_limit, int cancelling) {
    double error2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f, max_ref = 0.0f;
    uint64_t worst = 0u;
    for (uint64_t i = 0; i < count; i++) {
        const float error = fabsf(got[i] - want[i]);
        if (error > max_abs) { max_abs = error; worst = i; }
        if (fabsf(want[i]) > max_ref) { max_ref = fabsf(want[i]); }
        error2 += (double)(got[i] - want[i]) * (got[i] - want[i]);
        ref2 += (double)want[i] * want[i];
    }
    const double rel_rms = sqrt(error2 / fmax(ref2, 1.0e-30));
    /* P and V round to f16, so a row whose f32 sum cancels below its terms
     * shows that product rounding as a large ratio at an absolute error of a
     * few ulp. Those rows gate on the absolute limit; the others gate on
     * both. */
    if (!isfinite(max_abs) || max_abs > max_abs_limit ||
        (!cancelling && rel_rms > rel_rms_limit)) {
        fprintf(stderr,
                "FAIL: %s max %.9g ref %.9g @%llu got %.9g want %.9g rel_rms %.9g\n",
                name, max_abs, max_ref, (unsigned long long)worst,
                got[worst], want[worst], rel_rms);
        exit(1);
    }
    printf("%-52s pass (max %.3g, ref %.3g, rel RMS %.3g)\n",
           name, max_abs, max_ref, rel_rms);
}

/* Selects every token below count, except the needle row replaces one slot
 * with NEEDLE_TOKEN and the masked row leaves the last partial 16-slot
 * chunk's tail beyond count (the store writes -1 there, never read). */
static void build_selection(int32_t *selected, uint32_t *counts) {
    static const uint32_t row_counts[ROWS] = {
        SELECTED_CAP,   /* full 2,051-slot selection */
        2048u,          /* exact 128-chunk multiple */
        2037u,          /* 5-slot tail in the last chunk */
        13u,            /* a single partial chunk */
        0u,             /* empty selection */
        2048u,          /* needle row */
        2047u,          /* 15-slot tail */
        1024u, 2040u, 1u, 2049u, 64u, 512u, 1536u, 2046u, 2050u,
    };
    for (uint32_t row = 0; row < ROWS; row++) {
        int32_t *out = selected + (uint64_t)row * SELECTED_CAP;
        const uint32_t count = row_counts[row];
        for (uint32_t slot = 0; slot < SELECTED_CAP; slot++)
            out[slot] = -1;
        for (uint32_t slot = 0; slot < count; slot++)
            out[slot] = (int32_t)slot;
        if (row == 5u && count > 100u)
            out[100] = (int32_t)NEEDLE_TOKEN;
        counts[row] = count;
    }
}

/* F32 K/V fixture. The needle key is far larger than every other row so
 * row 5's softmax is dominated by that one slot. */
static void build_kv(float *k_cache, float *v_cache) {
    for (uint64_t i = 0; i < (uint64_t)CACHE_CAP * KV_DIM; i++) {
        k_cache[i] = 0.02f * sinf((float)(i + 3u) * 0.0019f);
        v_cache[i] = 0.22f * cosf((float)(i + 19u) * 0.0023f);
    }
    for (uint32_t d = 0; d < KV_DIM; d++)
        k_cache[(uint64_t)NEEDLE_TOKEN * KV_DIM + d] = 20.0f;
}

static void run_case(const char *name, int kv_q8, float max_abs,
                     double rel_rms) {
    const uint64_t q_count = (uint64_t)ROWS * Q_DIM;
    const uint64_t score_count = (uint64_t)ROWS * HEADS * SELECTED_CAP;
    const uint64_t selected_count = (uint64_t)ROWS * SELECTED_CAP;
    const uint64_t kv_count = (uint64_t)CACHE_CAP * KV_DIM;

    float *query = malloc(q_count * sizeof(float));
    float *gate = malloc(q_count * sizeof(float));
    float *k_f32 = malloc(kv_count * sizeof(float));
    float *v_f32 = malloc(kv_count * sizeof(float));
    int32_t *selected = malloc(selected_count * sizeof(int32_t));
    uint32_t *counts = malloc(ROWS * sizeof(uint32_t));
    float *want = malloc(q_count * sizeof(float));
    float *got = malloc(q_count * sizeof(float));
    REQUIRE(query && gate && k_f32 && v_f32 && selected && counts &&
                want && got, "PV parity host allocation");

    for (uint64_t i = 0; i < q_count; i++) {
        query[i] = 0.25f + 0.10f * sinf((float)(i + 7u) * 0.0041f);
        gate[i] = 0.7f * cosf((float)(i + 11u) * 0.0039f);
    }
    build_kv(k_f32, v_f32);
    build_selection(selected, counts);

    ds4_gpu_tensor *dquery = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *dgate = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *dselected =
        ds4_gpu_tensor_alloc(selected_count * sizeof(int32_t));
    ds4_gpu_tensor *dcounts = ds4_gpu_tensor_alloc(ROWS * sizeof(uint32_t));
    ds4_gpu_tensor *dscores =
        ds4_gpu_tensor_alloc(score_count * sizeof(float));
    ds4_gpu_tensor *dout = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *dkcache = NULL;
    ds4_gpu_tensor *dvcache = NULL;
    REQUIRE(dquery && dgate && dselected && dcounts && dscores && dout,
            "PV parity device allocation");

    if (kv_q8) {
        const uint64_t blocks = (uint64_t)CACHE_CAP * (KV_DIM / 32u);
        test_q8_block *qk = calloc((size_t)blocks, sizeof(*qk));
        test_q8_block *qv = calloc((size_t)blocks, sizeof(*qv));
        REQUIRE(qk && qv, "PV parity q8 host allocation");
        q8_quantize(k_f32, CACHE_CAP, KV_DIM, qk);
        q8_quantize(v_f32, CACHE_CAP, KV_DIM, qv);
        const uint64_t bytes = blocks * sizeof(test_q8_block);
        dkcache = ds4_gpu_tensor_alloc(bytes);
        dvcache = ds4_gpu_tensor_alloc(bytes);
        REQUIRE(dkcache && dvcache, "PV parity q8 cache allocation");
        REQUIRE(ds4_gpu_tensor_write(dkcache, 0, qk, bytes) &&
                    ds4_gpu_tensor_write(dvcache, 0, qv, bytes),
                "PV parity q8 cache upload");
        free(qv);
        free(qk);
    } else {
        dkcache = ds4_gpu_tensor_alloc(kv_count * sizeof(float));
        dvcache = ds4_gpu_tensor_alloc(kv_count * sizeof(float));
        REQUIRE(dkcache && dvcache, "PV parity F32 cache allocation");
        upload_f32(dkcache, k_f32, kv_count, "PV parity K cache upload");
        upload_f32(dvcache, v_f32, kv_count, "PV parity V cache upload");
    }
    upload_f32(dquery, query, q_count, "PV parity query upload");
    upload_f32(dgate, gate, q_count, "PV parity gate upload");
    REQUIRE(ds4_gpu_tensor_write(dselected, 0, selected,
                                 selected_count * sizeof(int32_t)) &&
                ds4_gpu_tensor_write(dcounts, 0, counts,
                                     ROWS * sizeof(uint32_t)),
            "PV parity selection upload");

    /* Scalar value reduction: the rollback, and the path a decode step takes
     * on a device that does not qualify for the tile. */
    REQUIRE(setenv("DS4_QWEN4_QSA_PV", "0", 1) == 0, "PV parity scalar switch");
    REQUIRE(ds4_gpu_qwen4exp_qsa_attention_tensor(
                dout, dscores, dquery, dgate, dkcache, dvcache,
                dselected, dcounts, ROWS, HEADS, KV_HEADS, HEAD_DIM,
                SELECTED_CAP, CACHE_CAP, (uint32_t)kv_q8),
            "PV parity scalar reduce launch");
    REQUIRE(ds4_gpu_tensor_read(dout, 0, want, q_count * sizeof(float)),
            "PV parity scalar reduce readback");

    /* Tensor-core P times V tile: the default at a prefill width on a
     * qualified device, same inputs and the same score kernel. */
    REQUIRE(unsetenv("DS4_QWEN4_QSA_PV") == 0, "PV parity tile switch");
    REQUIRE(ds4_gpu_qwen4exp_qsa_attention_tensor(
                dout, dscores, dquery, dgate, dkcache, dvcache,
                dselected, dcounts, ROWS, HEADS, KV_HEADS, HEAD_DIM,
                SELECTED_CAP, CACHE_CAP, (uint32_t)kv_q8),
            "PV parity tile launch");
    unsetenv("DS4_QWEN4_QSA_PV");
    REQUIRE(ds4_gpu_tensor_read(dout, 0, got, q_count * sizeof(float)),
            "PV parity tile readback");

    char label[96];
    for (uint32_t row = 0; row < ROWS; row++) {
        snprintf(label, sizeof(label), "QSA PV tile %s row %u (count %u)",
                 name, row, counts[row]);
        /* Row 5 is the needle selection; the rest sum many signed terms. */
        compare_f32(label, got + (uint64_t)row * Q_DIM,
                    want + (uint64_t)row * Q_DIM, Q_DIM, max_abs, rel_rms,
                    row != 5u);
    }

    ds4_gpu_tensor_free(dvcache);
    ds4_gpu_tensor_free(dkcache);
    ds4_gpu_tensor_free(dout);
    ds4_gpu_tensor_free(dscores);
    ds4_gpu_tensor_free(dcounts);
    ds4_gpu_tensor_free(dselected);
    ds4_gpu_tensor_free(dgate);
    ds4_gpu_tensor_free(dquery);
    free(got);
    free(want);
    free(counts);
    free(selected);
    free(v_f32);
    free(k_f32);
    free(gate);
    free(query);
}

int main(void) {
    REQUIRE(ds4_gpu_init(), "CUDA init");
    if (!device_is_pv_arch()) {
        puts("Qwen4 QSA PV tile: skipped (device is not sm_89 or sm_121)");
        ds4_gpu_cleanup();
        return 0;
    }
    run_case("f32", 0, PV_F32_MAX_ABS, PV_F32_REL_RMS);
    run_case("q8", 1, PV_Q8_MAX_ABS, PV_Q8_REL_RMS);
    ds4_gpu_cleanup();
    puts("all Qwen4 QSA PV tile checks passed");
    return 0;
}
