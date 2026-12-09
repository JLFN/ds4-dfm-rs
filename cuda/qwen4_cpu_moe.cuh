#ifndef DS4_QWEN4_CPU_MOE_CUH
#define DS4_QWEN4_CPU_MOE_CUH

/* Qwen4-35B-A3B hVQ cold-expert path, the llama.cpp -ncmoe / CPU-miss shape.
 *
 * The first DS4_QWEN4_HVQ_CPU_LAYERS layers keep their routed experts in the
 * host map.  Decode (one row, or the two-row MTP verify) runs those layers'
 * GVQ1 gate/up/down on the CPU with the same arithmetic as the CUDA row
 * kernels (cuda/qwen4_hvq.cuh:95-125):
 *
 *   w   = bf16(gain * e4m3(word))
 *   xv  = bf16(x)
 *   acc = fmaf(w, xv, acc)
 *   mid = (g / (1 + expf(-g))) * u * router_weight
 *
 * The E4M3 books are expanded to FP16 once per layer (every finite E4M3
 * value is exact in FP16), matching cuda/gemma4_cpu_moe.cuh's book cache.
 * Rows are swept by a persistent pool in 32-row chunks stolen atomically,
 * the same shape as gemma4_cpu_moe.cuh's g4_cpu_pool/g4_cpu_sweep: gate and
 * up are one sweep, the SwiGLU is the second, down is the third.
 * Prefill keeps the GPU path; the CPU branch is decode-only, the same
 * small-batch rule llama.cpp applies (docs/moe-cache.md).
 * DS4_QWEN4_HVQ_CPU_THREADS sets the pool width, 20 by default. */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#define Q4CPU_AVX2 1
#include <immintrin.h>
#else
#define Q4CPU_AVX2 0
#endif

#define Q4CPU_BOOK_WORDS 8192u
#define Q4CPU_CHUNK 32u
#define Q4CPU_MID_CHUNK 64u
#define Q4CPU_MAX_ASSIGN 64u

static float q4cpu_e4m3_tab[256];
static int q4cpu_e4m3_ready;

/* OCP E4M3, the format the GVQ1 books store. */
static void q4cpu_e4m3_init(void) {
    if (q4cpu_e4m3_ready) { return; }
    for (int i = 0; i < 256; i++) {
        const int sign = (i >> 7) & 1, exp = (i >> 3) & 15, man = i & 7;
        float v;
        if (exp == 0) {
            v = (man / 8.0f) * ldexpf(1.0f, -6);
        } else if (exp == 15 && man == 7) {
            v = NAN;
        } else {
            v = (1.0f + man / 8.0f) * ldexpf(1.0f, exp - 7);
        }
        q4cpu_e4m3_tab[i] = sign ? -v : v;
    }
    q4cpu_e4m3_ready = 1;
}

static inline float q4cpu_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&f, &u, sizeof(f));
    return f;
}

#if Q4CPU_AVX2
static inline __m256 q4cpu_bf16x8(__m256 w) {
    __m256i u = _mm256_castps_si256(w);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16),
        _mm256_set1_epi32(1));
    u = _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
    u = _mm256_and_si256(u, _mm256_set1_epi32((int)0xFFFF0000u));
    return _mm256_castsi256_ps(u);
}
#endif

/* GVQ1 v1 index: two 12-bit indices in three bytes plus the 13th plane bit
 * (cuda/qwen4_hvq.cuh:83-93). */
static inline uint32_t q4cpu_index(const q4hvq_mat *m, uint64_t vector) {
    const uint64_t pair = vector / 2u * 3u;
    uint32_t index = (vector & 1u)
        ? (uint32_t)(m->main[pair + 1] >> 4) | ((uint32_t)m->main[pair + 2] << 4)
        : (uint32_t)m->main[pair] | ((uint32_t)(m->main[pair + 1] & 15u) << 8);
    if (m->plane) {
        index |= ((uint32_t)(m->plane[vector / 8u] >> (vector % 8u)) & 1u) << 12;
    }
    return index;
}

/* Four consecutive 13-bit indices from six bytes plus one plane byte. */
#define Q4CPU_INDEX4(ix, pb, sh, i0, i1, i2, i3) do {                     \
    (i0) = (uint32_t)(ix)[0] | (((uint32_t)(ix)[1] & 15u) << 8);          \
    (i1) = ((uint32_t)(ix)[1] >> 4) | ((uint32_t)(ix)[2] << 4);           \
    (i2) = (uint32_t)(ix)[3] | (((uint32_t)(ix)[4] & 15u) << 8);          \
    (i3) = ((uint32_t)(ix)[4] >> 4) | ((uint32_t)(ix)[5] << 4);           \
    (i0) |= ((uint32_t)((pb) >> (sh)) & 1u) << 12;                        \
    (i1) |= ((uint32_t)((pb) >> ((sh) + 1u)) & 1u) << 12;                 \
    (i2) |= ((uint32_t)((pb) >> ((sh) + 2u)) & 1u) << 12;                 \
    (i3) |= ((uint32_t)((pb) >> ((sh) + 3u)) & 1u) << 12;                 \
} while (0)

/* One book of 8192 E4M3 codewords of 8 values, expanded to FP16 once. */
static __half *q4cpu_book_expand(const uint8_t *src) {
    if (!src) { return NULL; }
    q4cpu_e4m3_init();
    __half *dst = (__half *)malloc((size_t)Q4CPU_BOOK_WORDS * 8u *
                                   sizeof(__half));
    if (!dst) { return NULL; }
    for (uint32_t i = 0; i < Q4CPU_BOOK_WORDS * 8u; i++) {
        dst[i] = __float2half(q4cpu_e4m3_tab[src[i]]);
    }
    return dst;
}

/* One GVQ1 matrix row block: y[row] = sum_d bf16(gain * codeword) *
 * bf16(x), exactly the CUDA row dot's arithmetic and order. */
static void q4cpu_gemv_rows(const q4hvq_mat *m, const __half *book,
                            const float *x, float *y,
                            uint32_t row0, uint32_t row1) {
    if (!m || !book || !x || !y || m->cols == 0u || m->cols % 8u != 0u ||
        row0 >= row1 || row1 > m->rows) {
        return;
    }
    const uint32_t nvec = m->cols / 8u;
    for (uint32_t row = row0; row < row1; row++) {
        const float gain =
            __half2float(*(const __half *)(m->gain + 2u * row));
        const uint64_t base = (uint64_t)row * nvec;
        const uint8_t *ix = m->main + (base >> 1) * 3u;
        const uint8_t *pl = m->plane ? m->plane + (base >> 3) : NULL;
        float acc = 0.0f;
#if Q4CPU_AVX2
        const __m256 g8 = _mm256_set1_ps(gain);
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        uint32_t v = 0;
        for (; v + 4u <= nvec; v += 4u) {
            uint32_t i0, i1, i2, i3;
            Q4CPU_INDEX4(ix, pl ? pl[v >> 3] : 0, v & 7u, i0, i1, i2, i3);
            __m256 w0 = q4cpu_bf16x8(_mm256_mul_ps(g8,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    (const __m128i *)(book + (size_t)i0 * 8u)))));
            __m256 w1 = q4cpu_bf16x8(_mm256_mul_ps(g8,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    (const __m128i *)(book + (size_t)i1 * 8u)))));
            __m256 w2 = q4cpu_bf16x8(_mm256_mul_ps(g8,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    (const __m128i *)(book + (size_t)i2 * 8u)))));
            __m256 w3 = q4cpu_bf16x8(_mm256_mul_ps(g8,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    (const __m128i *)(book + (size_t)i3 * 8u)))));
            a0 = _mm256_fmadd_ps(w0,
                q4cpu_bf16x8(_mm256_loadu_ps(x + (size_t)v * 8u)), a0);
            a1 = _mm256_fmadd_ps(w1,
                q4cpu_bf16x8(_mm256_loadu_ps(x + (size_t)v * 8u + 8u)), a1);
            a2 = _mm256_fmadd_ps(w2,
                q4cpu_bf16x8(_mm256_loadu_ps(x + (size_t)v * 8u + 16u)), a2);
            a3 = _mm256_fmadd_ps(w3,
                q4cpu_bf16x8(_mm256_loadu_ps(x + (size_t)v * 8u + 24u)), a3);
            ix += 6u;
        }
        const __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1),
                                       _mm256_add_ps(a2, a3));
        const __m128 lo = _mm256_castps256_ps128(s);
        const __m128 hi = _mm256_extractf128_ps(s, 1);
        __m128 t = _mm_add_ps(lo, hi);
        t = _mm_hadd_ps(t, t);
        t = _mm_hadd_ps(t, t);
        acc = _mm_cvtss_f32(t);
#else
        uint32_t v = 0;
#endif
        for (; v < nvec; v++) {
            const uint32_t index = q4cpu_index(m, base + v);
            for (uint32_t d = 0; d < 8u; d++) {
                const float w = q4cpu_bf16(gain *
                    __half2float(book[(size_t)index * 8u + d]));
                const float xv = q4cpu_bf16(x[(size_t)v * 8u + d]);
                acc += w * xv;
            }
        }
        y[row] = acc;
    }
}

/* --------------------------------------------------------------- the pool */

struct q4cpu_job {
    const q4hvq_mat *m;
    const __half *book;
    const float *x;
    float *y;
};

struct q4cpu_pool {
    int threads, started;
    pthread_mutex_t mu;
    pthread_cond_t work, done;
    uint32_t gen, finished;
    int64_t next, total;
    uint32_t chunks;
    int phase;                      /* 0 gemv, 1 SwiGLU */
    const struct q4cpu_job *jobs;
    uint32_t njobs;
    uint32_t ff;
    const float *mid_w;
    float *gate, *up, *mid;
};

static struct q4cpu_pool q4cpu_pool;

static void q4cpu_work(struct q4cpu_pool *p) {
    int64_t c;
    while ((c = __atomic_fetch_add(&p->next, 1, __ATOMIC_RELAXED)) < p->total) {
        const uint32_t j = (uint32_t)(c / p->chunks);
        const uint32_t k = (uint32_t)(c % p->chunks);
        if (p->phase == 0) {
            const struct q4cpu_job *job = &p->jobs[j];
            uint32_t r0 = k * Q4CPU_CHUNK;
            uint32_t r1 = r0 + Q4CPU_CHUNK;
            if (r1 > job->m->rows) { r1 = job->m->rows; }
            q4cpu_gemv_rows(job->m, job->book, job->x, job->y, r0, r1);
        } else {
            uint32_t i0 = k * Q4CPU_MID_CHUNK;
            uint32_t i1 = i0 + Q4CPU_MID_CHUNK;
            if (i1 > p->ff) { i1 = p->ff; }
            const float w = p->mid_w[j];
            const size_t base = (size_t)j * p->ff;
            for (uint32_t i = i0; i < i1; i++) {
                float gv = p->gate[base + i];
                float uv = p->up[base + i];
                if (!isfinite(gv)) { gv = 0.0f; }
                if (!isfinite(uv)) { uv = 0.0f; }
                p->mid[base + i] = (gv / (1.0f + expf(-gv))) * uv * w;
            }
        }
    }
}

static void *q4cpu_thread(void *arg) {
    struct q4cpu_pool *p = (struct q4cpu_pool *)arg;
    uint32_t seen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (p->gen == seen) {
            pthread_cond_wait(&p->work, &p->mu);
        }
        seen = p->gen;
        pthread_mutex_unlock(&p->mu);
        q4cpu_work(p);
        pthread_mutex_lock(&p->mu);
        p->finished++;
        if (p->finished + 1u == (uint32_t)p->threads) {
            pthread_cond_signal(&p->done);
        }
    }
    return NULL;
}

/* Host expert pool width: 20 threads by default, never more than the online
 * CPUs, at most 64.  The caller is one of the threads. */
static int q4cpu_thread_count(void) {
    const char *v = getenv("DS4_QWEN4_HVQ_CPU_THREADS");
    long threads = v ? strtol(v, NULL, 10) : 0;
    if (threads <= 0) { threads = 20; }
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0 && threads > cpus) { threads = cpus; }
    if (threads > 64) { threads = 64; }
    return (int)threads;
}

static int q4cpu_pool_init(void) {
    if (q4cpu_pool.started) { return 1; }
    q4cpu_pool.threads = q4cpu_thread_count();
    q4cpu_pool.gen = 0;
    q4cpu_pool.finished = 0;
    if (pthread_mutex_init(&q4cpu_pool.mu, NULL) != 0 ||
        pthread_cond_init(&q4cpu_pool.work, NULL) != 0 ||
        pthread_cond_init(&q4cpu_pool.done, NULL) != 0) {
        return 0;
    }
    int started = 1;
    for (int i = 0; i < q4cpu_pool.threads - 1; i++) {
        pthread_t tid;
        if (pthread_create(&tid, NULL, q4cpu_thread, &q4cpu_pool) != 0) {
            fprintf(stderr,
                    "ds4: Qwen4 CPU MoE pool started %d of %d threads\n",
                    started, q4cpu_pool.threads);
            break;
        }
        pthread_detach(tid);
        started++;
    }
    q4cpu_pool.threads = started;
    q4cpu_pool.started = 1;
    return 1;
}

static void q4cpu_sweep(int phase, const struct q4cpu_job *jobs,
                        uint32_t njobs, uint32_t chunks, uint32_t ff,
                        const float *mid_w, float *gate, float *up,
                        float *mid) {
    struct q4cpu_pool *p = &q4cpu_pool;
    pthread_mutex_lock(&p->mu);
    p->phase = phase;
    p->jobs = jobs;
    p->njobs = njobs;
    p->chunks = chunks;
    p->ff = ff;
    p->mid_w = mid_w;
    p->gate = gate;
    p->up = up;
    p->mid = mid;
    p->next = 0;
    p->total = (int64_t)njobs * chunks;
    p->finished = 0;
    p->gen++;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->mu);
    q4cpu_work(p);
    pthread_mutex_lock(&p->mu);
    while (p->finished + 1u < (uint32_t)p->threads) {
        pthread_cond_wait(&p->done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

/* ------------------------------------------------------------- the layer */

static float *q4cpu_xr, *q4cpu_g, *q4cpu_u, *q4cpu_mid;
static size_t q4cpu_cap_xr, q4cpu_cap_assign_ff;

static int q4cpu_scratch(uint32_t xr_count, uint32_t assign_ff) {
    if (xr_count > q4cpu_cap_xr) {
        free(q4cpu_xr);
        q4cpu_xr = (float *)malloc((size_t)xr_count * sizeof(float));
        q4cpu_cap_xr = q4cpu_xr ? xr_count : 0u;
    }
    if (assign_ff > q4cpu_cap_assign_ff) {
        free(q4cpu_g);
        free(q4cpu_u);
        free(q4cpu_mid);
        q4cpu_g = (float *)malloc((size_t)assign_ff * sizeof(float));
        q4cpu_u = (float *)malloc((size_t)assign_ff * sizeof(float));
        q4cpu_mid = (float *)malloc((size_t)assign_ff * sizeof(float));
        q4cpu_cap_assign_ff =
            (q4cpu_g && q4cpu_u && q4cpu_mid) ? assign_ff : 0u;
    }
    return q4cpu_xr && q4cpu_g && q4cpu_u && q4cpu_mid &&
        xr_count <= q4cpu_cap_xr && assign_ff <= q4cpu_cap_assign_ff;
}

/* One selected assignment list, in list order. `list == NULL` means every
 * assignment 0 .. n_tokens * n_used - 1 (the whole-layer path); otherwise the
 * entries are assignment indices (the Gemma-4 CPU-miss list). The down rows
 * are written at k * hidden for the k-th list entry. */
static int q4cpu_assignments(const q4hvq_layer *hl, __half *const books[2],
                             uint32_t hidden, uint32_t ff, uint32_t n_used,
                             const int32_t *ids, const float *weights,
                             const float *x, uint32_t n_tokens,
                             const uint32_t *list, uint32_t count,
                             float *down) {
    if (!hl || !books || !books[0] || !books[1] || !ids || !weights || !x ||
        !down || hidden == 0u || ff == 0u || n_used == 0u || n_tokens == 0u ||
        n_tokens > 2u || count == 0u || count > Q4CPU_MAX_ASSIGN ||
        count > n_tokens * n_used) {
        return 0;
    }
    const uint32_t total = n_tokens * n_used;
    for (uint32_t k = 0u; k < count; k++) {
        const uint32_t a = list ? list[k] : k;
        if (a >= total) { return 0; }
        const int32_t e = ids[a];
        if (e < 0 || (uint32_t)e >= Q4HVQ_EXPERTS) { return 0; }
        const q4hvq_mat *mg = &hl->matrix[(uint32_t)e * 3u + 0u];
        const q4hvq_mat *mu = &hl->matrix[(uint32_t)e * 3u + 1u];
        const q4hvq_mat *md = &hl->matrix[(uint32_t)e * 3u + 2u];
        if (mg->rows != ff || mg->cols != hidden ||
            mu->rows != ff || mu->cols != hidden ||
            md->rows != hidden || md->cols != ff) {
            return 0;
        }
    }
    if (!q4cpu_pool_init() ||
        !q4cpu_scratch(n_tokens * hidden, count * ff)) {
        return 0;
    }
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t i = 0; i < hidden; i++) {
            q4cpu_xr[(size_t)t * hidden + i] =
                q4cpu_bf16(x[(size_t)t * hidden + i]);
        }
    }
    struct q4cpu_job jobs[2u * Q4CPU_MAX_ASSIGN];
    float midw[Q4CPU_MAX_ASSIGN];
    for (uint32_t k = 0u; k < count; k++) {
        const uint32_t a = list ? list[k] : k;
        const uint32_t t = a / n_used;
        const int32_t e = ids[a];
        jobs[k] = (struct q4cpu_job){
            &hl->matrix[(uint32_t)e * 3u + 0u], books[0],
            q4cpu_xr + (size_t)t * hidden, q4cpu_g + (size_t)k * ff};
        jobs[count + k] = (struct q4cpu_job){
            &hl->matrix[(uint32_t)e * 3u + 1u], books[0],
            q4cpu_xr + (size_t)t * hidden, q4cpu_u + (size_t)k * ff};
        midw[k] = weights[a];
    }
    const uint32_t ff_chunks = (ff + Q4CPU_CHUNK - 1u) / Q4CPU_CHUNK;
    const uint32_t mid_chunks = (ff + Q4CPU_MID_CHUNK - 1u) / Q4CPU_MID_CHUNK;
    const uint32_t hidden_chunks =
        (hidden + Q4CPU_CHUNK - 1u) / Q4CPU_CHUNK;
    q4cpu_sweep(0, jobs, 2u * count, ff_chunks, ff, NULL, NULL, NULL, NULL);
    q4cpu_sweep(1, NULL, count, mid_chunks, ff, midw,
                q4cpu_g, q4cpu_u, q4cpu_mid);
    for (uint32_t k = 0u; k < count; k++) {
        const uint32_t a = list ? list[k] : k;
        const int32_t e = ids[a];
        jobs[k] = (struct q4cpu_job){
            &hl->matrix[(uint32_t)e * 3u + 2u], books[1],
            q4cpu_mid + (size_t)k * ff, down + (size_t)k * hidden};
    }
    q4cpu_sweep(0, jobs, count, hidden_chunks, ff, NULL, NULL, NULL, NULL);
    return 1;
}

/* Decode-only host layer: n_tokens <= 2, one routed branch per token. */
static int q4cpu_layer(const q4hvq_layer *hl, __half *const books[2],
                       uint32_t hidden, uint32_t ff, uint32_t n_used,
                       const int32_t *ids, const float *weights,
                       const float *x, uint32_t n_tokens, float *down) {
    if (!hl || !books || !books[0] || !books[1] || !ids || !weights || !x ||
        !down || hidden == 0u || ff == 0u || n_used == 0u || n_tokens == 0u ||
        n_tokens > 2u) {
        return 0;
    }
    const uint32_t count = n_tokens * n_used;
    if (count > Q4CPU_MAX_ASSIGN) { return 0; }
    return q4cpu_assignments(hl, books, hidden, ff, n_used, ids, weights, x,
                             n_tokens, NULL, count, down);
}

/* Gemma-4's missing-expert policy: only the listed assignments are computed;
 * the caller adds their down rows to the resident GPU result. */
static int q4cpu_miss(const q4hvq_layer *hl, __half *const books[2],
                      uint32_t hidden, uint32_t ff, uint32_t n_used,
                      const int32_t *ids, const float *weights,
                      const float *x, uint32_t n_tokens,
                      const uint32_t *list, uint32_t count, float *down) {
    if (!list || count == 0u) { return 1; }
    return q4cpu_assignments(hl, books, hidden, ff, n_used, ids, weights, x,
                             n_tokens, list, count, down);
}

#endif
