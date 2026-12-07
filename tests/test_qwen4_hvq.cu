/* Qwen4-35B hVQ GEMV against a CPU copy of the GVQ1 restore.
 *
 * The fixture is the artifact's own shape of data: a 12-bit stream with no
 * plane and a 13-bit stream with one, E4M3 codewords and f16 row gains. The
 * reference repeats cuda/glm_vq.cuh:112-129 and the kernel's bf16 boundary;
 * a mismatch means the kernel is not decoding the container the emitter
 * writes. */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define Q4HVQ_KERNEL_TEST
#include "../cuda/qwen4_hvq.cuh"

#define CHECK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(e_)); \
        exit(1); \
    } \
} while (0)

static uint32_t bits_of(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return b;
}

/* Round to nearest even bf16 and widen, the kernel's q4hvq_bf16. */
static float bf16(float v) {
    uint32_t b = bits_of(v);
    uint32_t rounded = b + 0x7fffu + ((b >> 16) & 1u);
    uint32_t out = rounded & 0xffff0000u;
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static float e4m3(uint8_t v) {
    /* The fixture uses a handful of exact values; decode the full table from
     * the exponent and mantissa so the reference does not share the kernel's
     * conversion arithmetic. */
    const uint32_t sign = (v >> 7) & 1u;
    const uint32_t exp = (v >> 3) & 0xfu;
    const uint32_t man = v & 7u;
    float f;
    if (exp == 0) {
        f = (float)man / 8.0f * powf(2.0f, -6.0f);
    } else {
        f = (1.0f + (float)man / 8.0f) * powf(2.0f, (float)exp - 7.0f);
    }
    return sign ? -f : f;
}

struct fixture {
    uint32_t rows, cols, k, bits;
    uint8_t *payload;
    uint64_t gain_rel, main_rel, plane_rel, bytes;
    float *gains;
    uint32_t *indices; /* rows * cols/8 */
    uint8_t *book;
};

static void build_fixture(struct fixture *f, uint32_t rows, uint32_t cols,
                          uint32_t k, uint32_t bits) {
    memset(f, 0, sizeof(*f));
    f->rows = rows;
    f->cols = cols;
    f->k = k;
    f->bits = bits;
    const uint32_t vectors = cols / 8u;
    f->gains = (float *)calloc(rows, sizeof(float));
    f->indices = (uint32_t *)calloc((size_t)rows * vectors, sizeof(uint32_t));
    f->book = (uint8_t *)calloc((size_t)k * 8u, 1u);
    const uint32_t main_bytes = rows * vectors * 3u / 2u;
    const uint32_t plane_bytes = bits == 13u ? rows * vectors / 8u : 0u;
    f->gain_rel = 128u;
    f->main_rel = 128u + (uint64_t)rows * 2u;
    f->main_rel = (f->main_rel + 127u) & ~127ull;
    f->plane_rel = bits == 13u ? (f->main_rel + main_bytes + 127u) & ~127ull : 0u;
    f->bytes = f->main_rel + main_bytes;
    if (f->plane_rel) { f->bytes = f->plane_rel + plane_bytes; }
    f->payload = (uint8_t *)calloc(f->bytes, 1u);

    uint8_t *gain = f->payload + f->gain_rel;
    for (uint32_t r = 0; r < rows; r++) {
        f->gains[r] = 0.5f + 0.25f * (float)r;
        __half h = __float2half_rn(f->gains[r]);
        memcpy(gain + r * 2u, &h, 2);
    }
    uint8_t *main = f->payload + f->main_rel;
    uint8_t *plane = f->plane_rel ? f->payload + f->plane_rel : NULL;
    /* Every E4M3 codeword cycles through exact quarter steps. */
    for (uint32_t i = 0; i < k * 8u; i++) {
        static const uint8_t steps[4] = {0x28, 0x30, 0x38, 0x40};
        f->book[i] = steps[(i / 8u) & 3u];
    }
    for (uint32_t v = 0; v < rows * vectors; v++) {
        const uint32_t index = (v * 37u + 11u) % k;
        f->indices[v] = index;
        const uint64_t pair = (uint64_t)v / 2u * 3u;
        if ((v & 1u) == 0u) {
            main[pair] = (uint8_t)(index & 0xffu);
            main[pair + 1] = (uint8_t)(main[pair + 1] & 0xf0u) |
                             (uint8_t)((index >> 8u) & 0x0fu);
        } else {
            main[pair + 1] = (uint8_t)(main[pair + 1] & 0x0fu) |
                             (uint8_t)((index & 0x0fu) << 4u);
            main[pair + 2] = (uint8_t)((index >> 4u) & 0xffu);
        }
        if (plane) {
            plane[v / 8u] |= (uint8_t)(((index >> 12u) & 1u) << (v % 8u));
        }
    }
}

static float reference_row(const struct fixture *f, uint32_t row,
                           const float *x) {
    const uint32_t vectors = f->cols / 8u;
    const float gain = f->gains[row];
    float acc = 0.0f;
    for (uint32_t v = 0; v < vectors; v++) {
        const uint32_t index = f->indices[(uint64_t)row * vectors + v];
        for (uint32_t d = 0; d < 8u; d++) {
            const float w = bf16(gain * e4m3(f->book[index * 8u + d]));
            const float xv = bf16(x[v * 8u + d]);
            acc = fmaf(w, xv, acc);
        }
    }
    return acc;
}

static void run_case(uint32_t bits) {
    enum { EXPERTS = 4, ROWS = 8, COLS = 64, USED = 3, TOKENS = 2 };
    const uint32_t k = bits == 13u ? 8192u : 4096u;
    struct fixture fix[EXPERTS];
    uint64_t total_bytes = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        build_fixture(&fix[e], ROWS, COLS, k, bits);
        total_bytes += fix[e].bytes;
    }

    uint8_t *device = NULL;
    CHECK(cudaMalloc((void **)&device, total_bytes));
    q4hvq_layer *host = (q4hvq_layer *)calloc(1, sizeof(*host));
    uint64_t at = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        CHECK(cudaMemcpy(device + at, fix[e].payload, fix[e].bytes,
                         cudaMemcpyHostToDevice));
        q4hvq_mat m;
        memset(&m, 0, sizeof(m));
        m.gain = device + at + fix[e].gain_rel;
        m.main = device + at + fix[e].main_rel;
        m.plane = fix[e].plane_rel ? device + at + fix[e].plane_rel : NULL;
        m.book = (const uint8_t *)fix[e].book;
        m.rows = ROWS;
        m.cols = COLS;
        m.k = k;
        for (uint32_t p = 0; p < 3u; p++) {
            host->matrix[e * 3u + p] = m;
        }
        at += fix[e].bytes;
    }
    /* The book is a pointer to host memory here; copy every book to the
     * device and repoint. Fixtures share one book per expert. */
    uint8_t *books = NULL;
    CHECK(cudaMalloc((void **)&books, (size_t)EXPERTS * k * 8u));
    for (uint32_t e = 0; e < EXPERTS; e++) {
        CHECK(cudaMemcpy(books + (size_t)e * k * 8u, fix[e].book,
                         (size_t)k * 8u, cudaMemcpyHostToDevice));
        for (uint32_t p = 0; p < 3u; p++) {
            host->matrix[e * 3u + p].book = books + (size_t)e * k * 8u;
        }
    }
    q4hvq_layer *plan = NULL;
    CHECK(cudaMalloc((void **)&plan, sizeof(*plan)));
    CHECK(cudaMemcpy(plan, host, sizeof(*host), cudaMemcpyHostToDevice));

    const uint64_t assignments = (uint64_t)TOKENS * USED;
    const int32_t ids_host[TOKENS * USED] = {0, 1, -1, 2, 3, 0};
    float *x = (float *)calloc((size_t)TOKENS * COLS, sizeof(float));
    for (uint32_t i = 0; i < TOKENS * COLS; i++) {
        x[i] = sinf((float)i * 0.37f);
    }
    float *gate = (float *)calloc(assignments * ROWS, sizeof(float));
    float *up = (float *)calloc(assignments * ROWS, sizeof(float));
    float *down = (float *)calloc(assignments * ROWS, sizeof(float));
    int32_t *ids = NULL;
    float *dx = NULL;
    float *dgate = NULL;
    float *dup = NULL;
    float *ddown = NULL;
    CHECK(cudaMalloc((void **)&ids, sizeof(ids_host)));
    CHECK(cudaMalloc((void **)&dx, (size_t)TOKENS * COLS * sizeof(float)));
    CHECK(cudaMalloc((void **)&dgate, assignments * ROWS * sizeof(float)));
    CHECK(cudaMalloc((void **)&dup, assignments * ROWS * sizeof(float)));
    CHECK(cudaMalloc((void **)&ddown, assignments * ROWS * sizeof(float)));
    CHECK(cudaMemcpy(ids, ids_host, sizeof(ids_host), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x, (size_t)TOKENS * COLS * sizeof(float),
                     cudaMemcpyHostToDevice));

    const uint64_t gate_rows = assignments * ROWS * 2u;
    const uint32_t blocks = (uint32_t)((gate_rows + Q4HVQ_ROWS - 1u) /
                                       Q4HVQ_ROWS);
    q4hvq_gate_up_kernel<<<blocks, Q4HVQ_THREADS>>>(
        dgate, dup, dx, ids, plan, 0u, ROWS, USED, gate_rows);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(gate, dgate, assignments * ROWS * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(up, dup, assignments * ROWS * sizeof(float),
                     cudaMemcpyDeviceToHost));

    /* Down reads the weighted SwiGLU rows; feed any values, the reference
     * only checks the matrix arithmetic. */
    float *mid = (float *)calloc(assignments * COLS, sizeof(float));
    for (uint32_t i = 0; i < assignments * COLS; i++) {
        mid[i] = cosf((float)i * 0.11f);
    }
    float *dmid = NULL;
    CHECK(cudaMalloc((void **)&dmid, assignments * COLS * sizeof(float)));
    CHECK(cudaMemcpy(dmid, mid, assignments * COLS * sizeof(float),
                     cudaMemcpyHostToDevice));
    const uint64_t down_rows = assignments * ROWS;
    const uint32_t down_blocks =
        (uint32_t)((down_rows + Q4HVQ_ROWS - 1u) / Q4HVQ_ROWS);
    q4hvq_down_kernel<<<down_blocks, Q4HVQ_THREADS>>>(
        ddown, dmid, ids, plan, 0u, ROWS, down_rows);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(down, ddown, assignments * ROWS * sizeof(float),
                     cudaMemcpyDeviceToHost));

    int failures = 0;
    for (uint32_t a = 0; a < assignments; a++) {
        const int32_t e = ids_host[a];
        if (e < 0) { continue; }
        const float *xt = x + (size_t)(a / USED) * COLS;
        for (uint32_t row = 0; row < ROWS; row++) {
            const float want = reference_row(&fix[e], row, xt);
            const float got_gate = gate[a * ROWS + row];
            const float got_up = up[a * ROWS + row];
            if (fabsf(got_gate - want) > 1e-5f ||
                fabsf(got_up - want) > 1e-5f) {
                fprintf(stderr,
                        "bits %u gate/up assignment %u row %u: want %.7f "
                        "gate %.7f up %.7f\n",
                        bits, a, row, want, got_gate, got_up);
                failures++;
            }
        }
        const float *xm = mid + (size_t)a * COLS;
        for (uint32_t row = 0; row < ROWS; row++) {
            const float want = reference_row(&fix[e], row, xm);
            if (fabsf(down[a * ROWS + row] - want) > 1e-5f) {
                fprintf(stderr,
                        "bits %u down assignment %u row %u: want %.7f got %.7f\n",
                        bits, a, row, want, down[a * ROWS + row]);
                failures++;
            }
        }
    }
    printf("hVQ GEMV %u-bit: %s (%d failures)\n", bits,
           failures ? "FAIL" : "ok", failures);

    for (uint32_t e = 0; e < EXPERTS; e++) {
        free(fix[e].payload);
        free(fix[e].gains);
        free(fix[e].indices);
        free(fix[e].book);
    }
    free(host);
    free(x);
    free(gate);
    free(up);
    free(down);
    free(mid);
    cudaFree(books);
    cudaFree(plan);
    cudaFree(device);
    cudaFree(ids);
    cudaFree(dx);
    cudaFree(dgate);
    cudaFree(dup);
    cudaFree(ddown);
    cudaFree(dmid);
    if (failures) { exit(1); }
}

int main(void) {
    run_case(12u);
    run_case(13u);
    return 0;
}
