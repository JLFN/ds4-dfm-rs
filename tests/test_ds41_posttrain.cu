/* test_ds41_posttrain.cu — ③ post-train device pieces (cuda/ds41_posttrain.cuh):
 * the low-rank MoE amplifier y += x·(B·A) + bf16 round (fodelf/YoungAi
 * d38d965 core_v41_amp.c:453-465) and the head_fp4.bin residual output head
 * logits += alpha·(x·W_fp4^T) (core_v41_exit.c:57-101, 298-311).  Both are
 * checked against a host double reference within a relative tolerance; the
 * fp4x32 blocks use the engine's nibble/E8M0 table (ds4_quantfmt.c:28-40).
 *
 * Build and run: make test-ds41-posttrain */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_gpu.h"

static float fp4_nibble(uint8_t n) {
    static const float t[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    return t[n & 15];
}
static float e8m0(uint8_t e) {
    uint32_t bits = e == 0 ? 0x00400000u : (uint32_t)e << 23;
    float f; memcpy(&f, &bits, 4); return f;
}
static float bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &u, 4); return v;
}

static int check_vec(const char *name, const float *got, const float *want, size_t n) {
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)got[i] - (double)want[i]);
        if (d > max_abs) max_abs = d;
        const double r = fabs((double)want[i]);
        if (r > max_ref) max_ref = r;
    }
    const double tol = 2e-4 * (max_ref > 1.0 ? max_ref : 1.0);
    const int pass = max_abs <= tol;
    printf("%-24s %s (max abs %.3e, scale %.3e)\n", name, pass ? "PASS" : "FAIL", max_abs, max_ref);
    return pass ? 0 : 1;
}

static int test_amp(void) {
    const uint32_t D = 64u, K = 2u, N = 3u;
    float a[K * D], b[K * D], x[N * D], y[N * D], logits[N * 4];
    (void)logits;
    for (uint32_t i = 0; i < K * D; i++) {
        a[i] = 0.01f * (float)((int)(i % 17u) - 8);
        b[i] = 0.02f * (float)((int)((i * 7u) % 13u) - 6);
    }
    for (uint32_t i = 0; i < N * D; i++) {
        x[i] = bf16(0.1f * (float)((int)((i * 5u) % 19u) - 9));
        y[i] = bf16(0.3f * (float)((int)((i * 3u) % 11u) - 5));
    }
    ds4_gpu_tensor *yt = ds4_gpu_tensor_alloc((uint64_t)N * D * 4u);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)N * D * 4u);
    float got[(uint32_t)N * D], got_r[(uint32_t)N * D];
    float want[3u * 64u], want_r[3u * 64u];
    const int ok = yt && xt && ds4_gpu_v41_set_amp_override(0u, a, b, K, D) &&
                   ds4_gpu_tensor_write(yt, 0, y, sizeof y) &&
                   ds4_gpu_tensor_write(xt, 0, x, sizeof x) &&
                   ds4_gpu_v41_amp_layer_apply(0u, yt, xt, N, D, 0) && ds4_gpu_synchronize() &&
                   ds4_gpu_tensor_read(yt, 0, got, sizeof got);
    if (!ok) { printf("amp setup FAIL\n"); return 1; }
    for (uint32_t t = 0; t < N; t++) {
        double T[2] = {0.0, 0.0};
        for (uint32_t d = 0; d < D; d++) {
            for (uint32_t k = 0; k < K; k++) T[k] += (double)x[t * D + d] * (double)b[k * D + d];
        }
        for (uint32_t d = 0; d < D; d++) {
            double v = (double)y[t * D + d];
            for (uint32_t k = 0; k < K; k++) v += T[k] * (double)a[k * D + d];
            want[t * D + d] = (float)v;
        }
    }
    int fail = check_vec("amp y += xBA", got, want, N * D);
    if (!(ds4_gpu_v41_set_amp_override(0u, a, b, K, D) &&
          ds4_gpu_tensor_write(yt, 0, y, sizeof y) &&
          ds4_gpu_v41_amp_layer_apply(0u, yt, xt, N, D, 1) && ds4_gpu_synchronize() &&
          ds4_gpu_tensor_read(yt, 0, got_r, sizeof got_r))) {
        printf("amp round setup FAIL\n"); return 1;
    }
    for (size_t i = 0; i < N * D; i++) want_r[i] = bf16(want[i]);
    fail += check_vec("amp bf16 round", got_r, want_r, N * D);
    /* A layer with no amp is a no-op (core_v41_amp.c:454). */
    if (!(ds4_gpu_v41_set_amp_override(0u, NULL, NULL, 0u, 0u) &&
          ds4_gpu_tensor_write(yt, 0, y, sizeof y) &&
          ds4_gpu_v41_amp_layer_apply(0u, yt, xt, N, D, 1) && ds4_gpu_synchronize() &&
          ds4_gpu_tensor_read(yt, 0, got, sizeof got))) {
        printf("amp clear setup FAIL\n"); return 1;
    }
    fail += check_vec("amp cleared no-op", got, y, N * D);
    ds4_gpu_tensor_free(yt);
    ds4_gpu_tensor_free(xt);
    return fail;
}

/* Realistic-shape and edge-shape parity (D=5120 K=64, non-32-aligned D=20,
 * multi-tile K=65, n_tok across decode 1..8 and prefill 9) plus 40-layer
 * captured decode-graph execution with PDL edge rewrite. */
static int test_amp_shapes_and_graph(void) {
    int fail = 0;
    struct { uint32_t D, K, N; int round_out; const char *name; } cases[] = {
        { 5120u, 64u, 1u, 1, "amp 5120x64 n=1 r=1" },
        { 5120u, 64u, 2u, 1, "amp 5120x64 n=2 r=1" },
        { 5120u, 64u, 4u, 0, "amp 5120x64 n=4 r=0" },
        { 5120u, 64u, 6u, 1, "amp 5120x64 n=6 r=1" },
        { 5120u, 64u, 8u, 1, "amp 5120x64 n=8 r=1" },
        { 5120u, 64u, 9u, 1, "amp 5120x64 n=9 r=1" },
        {   20u, 65u, 3u, 1, "amp 20x65 n=3 r=1"   },
        {  128u, 65u, 5u, 0, "amp 128x65 n=5 r=0"  },
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        const uint32_t D = cases[ci].D, K = cases[ci].K, N = cases[ci].N;
        const int r = cases[ci].round_out;
        float *a = (float *)malloc((size_t)K * D * sizeof(float));
        float *b = (float *)malloc((size_t)K * D * sizeof(float));
        float *x = (float *)malloc((size_t)N * D * sizeof(float));
        float *y = (float *)malloc((size_t)N * D * sizeof(float));
        float *got = (float *)malloc((size_t)N * D * sizeof(float));
        float *want = (float *)malloc((size_t)N * D * sizeof(float));
        double *T = (double *)malloc((size_t)K * sizeof(double));
        if (!a || !b || !x || !y || !got || !want || !T) { printf("%s OOM\n", cases[ci].name); fail++; continue; }
        for (uint32_t i = 0; i < K * D; i++) {
            a[i] = 0.002f * (float)((int)((i * 3u + 1u) % 17u) - 8);
            b[i] = 0.003f * (float)((int)((i * 7u + 5u) % 13u) - 6);
        }
        for (uint32_t i = 0; i < N * D; i++) {
            x[i] = bf16(0.05f * (float)((int)((i * 5u + 3u) % 19u) - 9));
            y[i] = bf16(0.25f * (float)((int)((i * 11u + 2u) % 11u) - 5));
        }
        for (uint32_t t = 0; t < N; t++) {
            for (uint32_t k = 0; k < K; k++) {
                double s = 0.0;
                for (uint32_t d = 0; d < D; d++) s += (double)x[t * D + d] * (double)b[k * D + d];
                T[k] = s;
            }
            for (uint32_t d = 0; d < D; d++) {
                double v = (double)y[t * D + d];
                for (uint32_t k = 0; k < K; k++) v += T[k] * (double)a[k * D + d];
                want[t * D + d] = r ? bf16((float)v) : (float)v;
            }
        }
        ds4_gpu_tensor *yt = ds4_gpu_tensor_alloc((uint64_t)N * D * 4u);
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)N * D * 4u);
        const int ok = yt && xt && ds4_gpu_v41_set_amp_override(0u, a, b, K, D) &&
                       ds4_gpu_tensor_write(yt, 0, y, (uint64_t)N * D * 4u) &&
                       ds4_gpu_tensor_write(xt, 0, x, (uint64_t)N * D * 4u) &&
                       ds4_gpu_v41_amp_layer_apply(0u, yt, xt, N, D, r) && ds4_gpu_synchronize() &&
                       ds4_gpu_tensor_read(yt, 0, got, (uint64_t)N * D * 4u);
        if (!ok) { printf("%s launch FAIL\n", cases[ci].name); fail++; }
        else fail += check_vec(cases[ci].name, got, want, (size_t)N * D);
        (void)ds4_gpu_v41_set_amp_override(0u, NULL, NULL, 0u, 0u);
        if (yt) ds4_gpu_tensor_free(yt);
        if (xt) ds4_gpu_tensor_free(xt);
        free(a); free(b); free(x); free(y); free(got); free(want); free(T);
    }

    /* 40-layer captured decode graph test (K=64, D=5120, n=6): scratch must
     * not grow inside capture and captured replay must match host double ref. */
    const uint32_t D = 5120u, K = 64u, N = 6u, NL = 40u;
    float *a = (float *)malloc((size_t)K * D * sizeof(float));
    float *b = (float *)malloc((size_t)K * D * sizeof(float));
    float *x = (float *)malloc((size_t)N * D * sizeof(float));
    float *y0 = (float *)malloc((size_t)N * D * sizeof(float));
    float *got = (float *)malloc((size_t)N * D * sizeof(float));
    float *want = (float *)malloc((size_t)N * D * sizeof(float));
    if (!a || !b || !x || !y0 || !got || !want) { printf("amp graph OOM\n"); return fail + 1; }
    for (uint32_t i = 0; i < K * D; i++) {
        a[i] = 0.0005f * (float)((int)((i * 3u) % 17u) - 8);
        b[i] = 0.0005f * (float)((int)((i * 7u) % 13u) - 6);
    }
    for (uint32_t i = 0; i < N * D; i++) {
        x[i] = bf16(0.05f * (float)((int)((i * 5u) % 19u) - 9));
        y0[i] = bf16(0.20f * (float)((int)((i * 3u) % 11u) - 5));
        want[i] = y0[i];
    }
    double Tref[6][64];
    for (uint32_t t = 0; t < N; t++) {
        for (uint32_t k = 0; k < K; k++) {
            double s = 0.0;
            for (uint32_t d = 0; d < D; d++) s += (double)x[t * D + d] * (double)b[k * D + d];
            Tref[t][k] = s;
        }
    }
    for (uint32_t L = 0; L < NL; L++) {
        for (uint32_t t = 0; t < N; t++) {
            for (uint32_t d = 0; d < D; d++) {
                double v = (double)want[t * D + d];
                for (uint32_t k = 0; k < K; k++) v += Tref[t][k] * (double)a[k * D + d];
                want[t * D + d] = bf16((float)v);
            }
        }
    }
    int mounted = 1;
    for (uint32_t L = 0; L < NL && mounted; L++) mounted = ds4_gpu_v41_set_amp_override(L, a, b, K, D);
    ds4_gpu_tensor *yt = ds4_gpu_tensor_alloc((uint64_t)N * D * 4u);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)N * D * 4u);
    if (!mounted || !yt || !xt ||
        !ds4_gpu_tensor_write(xt, 0, x, (uint64_t)N * D * 4u) ||
        !ds4_gpu_v41_posttrain_scratch_prepare(N, D, 129280u)) {
        printf("amp 40L graph setup FAIL\n"); fail++;
    } else {
        /* Warmup one direct step, then capture 40 layers. */
        const int w_ok = ds4_gpu_tensor_write(yt, 0, y0, (uint64_t)N * D * 4u) &&
                         ds4_gpu_v41_amp_layer_apply(0u, yt, xt, N, D, 1) && ds4_gpu_synchronize();
        const uint64_t gen0 = ds4_gpu_v41_scratch_generation();
        int cap_ok = w_ok && ds4_gpu_decode_graph_capture_begin();
        for (uint32_t L = 0; L < NL && cap_ok; L++) cap_ok = ds4_gpu_v41_amp_layer_apply(L, yt, xt, N, D, 1);
        void *exec = cap_ok ? ds4_gpu_decode_graph_capture_end() : NULL;
        const uint64_t gen1 = ds4_gpu_v41_scratch_generation();
        if (!exec || gen0 != gen1) {
            printf("amp 40L graph capture FAIL (exec=%p gen %llu->%llu)\n", exec,
                   (unsigned long long)gen0, (unsigned long long)gen1);
            fail++;
        } else {
            const int run_ok = ds4_gpu_tensor_write(yt, 0, y0, (uint64_t)N * D * 4u) &&
                               ds4_gpu_decode_graph_launch(exec) && ds4_gpu_synchronize() &&
                               ds4_gpu_tensor_read(yt, 0, got, (uint64_t)N * D * 4u);
            if (!run_ok) { printf("amp 40L graph launch FAIL\n"); fail++; }
            else fail += check_vec("amp 40L graph n=6", got, want, (size_t)N * D);
        }
        if (exec) ds4_gpu_decode_graph_free(exec);
    }
    for (uint32_t L = 0; L < NL; L++) (void)ds4_gpu_v41_set_amp_override(L, NULL, NULL, 0u, 0u);
    if (yt) ds4_gpu_tensor_free(yt);
    if (xt) ds4_gpu_tensor_free(xt);
    free(a); free(b); free(x); free(y0); free(got); free(want);
    return fail;
}

static void put_u32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void put_u64(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }

static int test_head(void) {
    const uint32_t R = 8u, C = 64u, NB = C / 32u;
    const uint32_t payload = R * NB * 17u, total = 64u + payload;
    uint8_t *file = (uint8_t *)calloc(1, total);
    if (!file) return 1;
    const float alpha = 0.5f;
    put_u32(file + 0, 0x34323148u);
    put_u32(file + 4, 1u);
    put_u32(file + 8, R);
    put_u32(file + 12, C);
    memcpy(file + 16, &alpha, 4);
    put_u64(file + 32, total);
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t b = 0; b < NB; b++) {
            uint8_t *blk = file + 64u + (r * NB + b) * 17u;
            for (uint32_t j = 0; j < 16; j++) blk[j] = (uint8_t)(((r + j) & 15u) | (((b * 3u + j) & 15u) << 4));
            blk[16] = (uint8_t)(126u + (int)((r + b) % 3u));
        }
    }
    char path[128];
    snprintf(path, sizeof path, "/tmp/test_ds41_head_%ld.bin", (long)getpid());
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(file, 1, total, f) != total || fclose(f) != 0) {
        printf("head fixture write FAIL\n"); free(file); return 1;
    }
    if (!ds4_gpu_v41_head_fp4_load(path, R, C)) { printf("head load FAIL\n"); free(file); return 1; }

    int fail = 0;
    const uint32_t NMAX = 9u;
    float x[NMAX * C], base[NMAX * R];
    for (uint32_t t = 0; t < NMAX; t++) {
        for (uint32_t c = 0; c < C; c++) x[t * C + c] = bf16(0.05f * (float)((int)((t * 11u + c * 3u) % 21u) - 10));
        for (uint32_t r = 0; r < R; r++) base[t * R + r] = 0.1f * (float)((int)((t + r * 5u) % 9u) - 4);
    }
    /* Host reference: W[r][c] decoded from the fixture's fp4x32 blocks. */
    double ref[NMAX][8];
    for (uint32_t t = 0; t < NMAX; t++) {
        for (uint32_t r = 0; r < R; r++) {
            double s = 0.0;
            for (uint32_t b = 0; b < NB; b++) {
                const uint8_t *blk = file + 64u + (r * NB + b) * 17u;
                const double sc = (double)e8m0(blk[16]);
                for (uint32_t j = 0; j < 16; j++) {
                    const uint32_t byte = blk[j];
                    const uint32_t c0 = b * 32u + 2u * j;
                    s += (double)fp4_nibble(byte & 15u) * sc * (double)x[t * C + c0];
                    s += (double)fp4_nibble(byte >> 4) * sc * (double)x[t * C + c0 + 1u];
                }
            }
            ref[t][r] = (double)base[t * R + r] + (double)alpha * s;
        }
    }
    ds4_gpu_tensor *logits = ds4_gpu_tensor_alloc((uint64_t)NMAX * R * 4u);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)NMAX * C * 4u);
    if (!logits || !xt || !ds4_gpu_tensor_write(xt, 0, x, sizeof x)) {
        printf("head tensor setup FAIL\n"); fail++;
    } else {
        const uint32_t counts[] = {1u, 3u, 8u, 9u};
        for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
            const uint32_t n = counts[ci];
            if (!ds4_gpu_tensor_write(logits, 0, base, (uint64_t)n * R * 4u) ||
                !ds4_gpu_v41_head_fp4_apply(logits, xt, n, C, R) || !ds4_gpu_synchronize()) {
                printf("head apply n=%u FAIL\n", n); fail++; continue;
            }
            float got[9 * 8], want[9 * 8];
            if (!ds4_gpu_tensor_read(logits, 0, got, (uint64_t)n * R * 4u)) { printf("head read FAIL\n"); fail++; continue; }
            for (uint32_t t = 0; t < n; t++) for (uint32_t r = 0; r < R; r++) want[t * R + r] = (float)ref[t][r];
            char name[32]; snprintf(name, sizeof name, "head fp4 n=%u", n);
            fail += check_vec(name, got, want, (size_t)n * R);
        }
        if (!ds4_gpu_v41_posttrain_scratch_prepare(9u, C, R)) { printf("scratch prepare FAIL\n"); fail++; }
    }
    ds4_gpu_v41_head_fp4_clear();
    if (ds4_gpu_v41_head_fp4_active()) { printf("head clear FAIL\n"); fail++; }
    /* Missing file is a successful no-head mount; a bad header refuses. */
    if (!ds4_gpu_v41_head_fp4_load("/tmp/no_such_head_fp4.bin", R, C) || ds4_gpu_v41_head_fp4_active()) {
        printf("head missing FAIL\n"); fail++;
    }
    if (ds4_gpu_v41_head_fp4_load(path, R + 1u, C) || ds4_gpu_v41_head_fp4_active()) {
        printf("head header refusal FAIL\n"); fail++;
    }
    ds4_gpu_tensor_free(logits);
    ds4_gpu_tensor_free(xt);
    (void)unlink(path);
    free(file);
    return fail;
}

int main(void) {
    if (!ds4_gpu_init()) { fprintf(stderr, "test_ds41_posttrain: ds4_gpu_init failed\n"); return 2; }
    int fail = 0;
    fail += test_amp();
    fail += test_amp_shapes_and_graph();
    fail += test_head();
    printf("DS41 posttrain (amp + head_fp4): %s (%d failures)\n", fail ? "FAIL" : "PASS", fail);
    return fail ? 1 : 0;
}
