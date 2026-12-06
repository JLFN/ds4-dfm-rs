/* Model-free probe: cuBLASLt tensor-core GEMM at the Qwen4-35B expert shapes,
 * for both operand types we could use — E4M3 (FP8) and BF16.
 *
 *   out[M][N] = A[M][K] * B[K][N]
 *   gate/up at 4K assignments: M=4096, N=512,  K=2048
 *   down      at 4K assignments: M=4096, N=2048, K=512
 *   gate/up at 16K assignments:  M=16384, N=512, K=2048
 *
 * Both run CUBLAS_COMPUTE_32F with F32 output, so the pair isolates the
 * tensor-core operand type. It prints achieved TFLOP/s and the roofline
 * fraction; the roofline is Ada's 2048 FP8 / 1024 BF16 FLOP per SM per clock.
 */
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond, what) do {                                                \
    if (!(cond)) {                                                            \
        fprintf(stderr, "FAIL %s (%s:%d)\n", what, __FILE__, __LINE__);        \
        exit(1);                                                              \
    }                                                                         \
} while (0)

__global__ void fill_u8(uint8_t *p, uint64_t n, uint32_t seed) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { p[i] = (uint8_t)((i * 29u + seed) & 0x7fu); }
}

__global__ void fill_bf16(__nv_bfloat16 *p, uint64_t n, uint32_t seed) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        p[i] = __float2bfloat16((float)((i * 13u + seed) & 0xffu) * 0.0039f);
    }
}

static int run_shape(cublasLtHandle_t lt, cudaStream_t stream, uint32_t M,
                     uint32_t N, uint32_t K, int fp8, double peak, int iters) {
    const uint64_t an = (uint64_t)M * K, bn = (uint64_t)N * K;
    const uint64_t cbytes = (uint64_t)M * N * sizeof(float);
    void *A = NULL, *B = NULL;
    float *C = NULL;
    const uint64_t abytes = fp8 ? an : an * 2u;
    const uint64_t bbytes = fp8 ? bn : bn * 2u;
    CHECK(cudaMalloc(&A, abytes) == cudaSuccess, "A");
    CHECK(cudaMalloc(&B, bbytes) == cudaSuccess, "B");
    CHECK(cudaMalloc((void **)&C, cbytes) == cudaSuccess, "C");
    const uint32_t th = 256;
    if (fp8) {
        fill_u8<<<(uint32_t)((an + th - 1) / th), th, 0, stream>>>((uint8_t *)A, an, 7u);
        fill_u8<<<(uint32_t)((bn + th - 1) / th), th, 0, stream>>>((uint8_t *)B, bn, 11u);
    } else {
        fill_bf16<<<(uint32_t)((an + th - 1) / th), th, 0, stream>>>((__nv_bfloat16 *)A, an, 7u);
        fill_bf16<<<(uint32_t)((bn + th - 1) / th), th, 0, stream>>>((__nv_bfloat16 *)B, bn, 11u);
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fill");

    cublasLtMatmulDesc_t desc;
    CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
          CUBLAS_STATUS_SUCCESS, "desc");
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    const cudaDataType dt = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatrixLayoutCreate(&la, dt, K, M, K);
    cublasLtMatrixLayoutCreate(&lb, dt, K, N, K);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, M, N, M);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    const size_t ws = 64u << 20;
    void *workspace = NULL;
    CHECK(cudaMalloc(&workspace, ws) == cudaSuccess, "ws");

    cublasLtMatmulHeuristicResult_t heur;
    int found = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        lt, desc, la, lb, lc, lc, pref, 1, &heur, &found);
    int rc = 0;
    if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
        printf("  M=%5u N=%4u K=%4u  %-4s  no algorithm (status %d, found %d)\n",
               M, N, K, fp8 ? "fp8" : "bf16", (int)hs, found);
        rc = 1;
    } else {
        const float alpha = 1.0f, beta = 0.0f;
        cublasLtMatmul(lt, desc, &alpha, A, la, B, lb, &beta, C, lc, C, lc,
                       &heur.algo, workspace, ws, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "warm");

        const double flops = 2.0 * (double)M * (double)N * (double)K;
        cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    for (int i = 0; i < iters; i++) {
        cublasLtMatmul(lt, desc, &alpha, A, la, B, lb, &beta, C, lc, C, lc,
                       &heur.algo, workspace, ws, stream);
    }
    cudaEventRecord(t1, stream);
    CHECK(cudaEventSynchronize(t1) == cudaSuccess, "sync");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    const double per = (double)ms / (double)iters;
    printf("  M=%5u N=%4u K=%4u  %-4s  %8.3f ms  %7.1f TFLOP/s  %5.1f%% roofline\n",
           M, N, K, fp8 ? "fp8" : "bf16", per, flops / per / 1.0e9,
           100.0 * flops / per / 1.0e9 / peak);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    cudaFree(workspace);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(desc);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return rc;
}

int main(int argc, char **argv) {
    int dev = 0;
    CHECK(cudaGetDevice(&dev) == cudaSuccess, "device");
    struct cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dev) == cudaSuccess, "props");
    int khz = 0;
    cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev);
    const double sms = (double)prop.multiProcessorCount;
    const double fp8_peak = sms * 2048.0 * (double)khz * 1.0e3 / 1.0e12;
    const double bf16_peak = sms * 1024.0 * (double)khz * 1.0e3 / 1.0e12;
    printf("device %s sm_%d%d, SMs %d, clock %d kHz\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount, khz);
    printf("roofline: fp8 %.1f, bf16 %.1f TFLOP/s\n", fp8_peak, bf16_peak);

    cublasLtHandle_t lt;
    CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "lt");
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "stream");
    const int iters = argc > 1 ? atoi(argv[1]) : 50;

    const uint32_t shapes[][3] = {
        /* decode: one token x 8 experts, a couple of rows per GEMM call */
        {8u, 512u, 2048u},
        {16u, 512u, 2048u},
        {32u, 512u, 2048u},
        {128u, 512u, 2048u},
        {1024u, 512u, 2048u},
        {4096u, 512u, 2048u},
        {16384u, 512u, 2048u},
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        run_shape(lt, stream, shapes[s][0], shapes[s][1], shapes[s][2], 1, fp8_peak, iters);
        run_shape(lt, stream, shapes[s][0], shapes[s][1], shapes[s][2], 0, bf16_peak, iters);
    }
    cublasLtDestroy(lt);
    cudaStreamDestroy(stream);
    return 0;
}
