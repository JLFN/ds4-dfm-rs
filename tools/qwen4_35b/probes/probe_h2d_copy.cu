// Qwen4-35B H2D copy probe: the expert-cache fill rate from each source
// shape the model map can offer. The cache uploads one 576 KiB gate/up/down
// slice per missed expert; this probe measures what that costs.
//
//   nvcc -O2 -arch=sm_89 -o /tmp/probe_h2d_copy probe_h2d_copy.cu
//   /tmp/probe_h2d_copy <artifact.gguf>
//
// Measured on the RTX 4070 SUPER (2026-12-05, one 64 MiB warm file window):
// pageable mmap 10.0 GB/s, cudaHostAlloc'd copy of the same bytes 20.9 GB/s,
// 4.5 MiB pinned copies 24.0 GB/s. A registered window of a MAP_PRIVATE
// file mapping is refused with cudaErrorInvalidValue, so the cache cannot
// make its mmap source pinned by registering the map.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void report(const char *tag, int reps, size_t slice, double ms) {
    printf("%-24s %5.1f GB/s  (%.2f ms for %d x %zu KiB)\n", tag,
           reps * (double)slice / (ms * 1e6), ms, reps, slice >> 10);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <artifact.gguf>\n", argv[0]);
        return 2;
    }
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    (void)fstat(fd, &st);
    const size_t window = 64ull << 20;
    const off_t base = (off_t)(st.st_size / 3) & ~(off_t)((2u << 20) - 1u);
    void *map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    volatile unsigned char sink = 0;
    for (size_t i = 0; i < window; i += 4096) {
        sink ^= ((unsigned char *)map)[base + i];
    }
    (void)sink;

    const size_t slice = 576ull << 10;   // one Qwen4 expert slice
    const int reps = 200;
    void *dev = nullptr;
    cudaMalloc(&dev, 8 * slice);
    void *pin = nullptr;
    cudaHostAlloc(&pin, window, cudaHostAllocDefault);
    memcpy(pin, (char *)map + base, window);

    auto run = [&](const char *tag, void *src) {
        cudaDeviceSynchronize();
        const double t0 = now_ms();
        for (int i = 0; i < reps; i++) {
            cudaMemcpy(dev, (char *)src + (i % 64) * (window / 64), slice,
                       cudaMemcpyHostToDevice);
        }
        cudaDeviceSynchronize();
        report(tag, reps, slice, now_ms() - t0);
    };

    run("mmap pageable", (char *)map + base);
    /* The cache would like to copy from the map itself; test every
     * registration flavour before concluding it cannot be pinned. */
    const unsigned flags[] = {cudaHostRegisterDefault, cudaHostRegisterPortable,
                              cudaHostRegisterMapped, cudaHostRegisterReadOnly,
                              cudaHostRegisterMapped | cudaHostRegisterReadOnly};
    const char *names[] = {"default", "portable", "mapped", "read-only",
                           "mapped+read-only"};
    for (int i = 0; i < 5; i++) {
        cudaError_t e = cudaHostRegister((char *)map + base, window, flags[i]);
        printf("register mmap window (%s): %s\n", names[i],
               cudaGetErrorString(e));
        if (e == cudaSuccess) {
            run("mmap registered", (char *)map + base);
            cudaHostUnregister((char *)map + base);
        }
        (void)cudaGetLastError();
    }
    /* mlock first: the driver may refuse to pin a mapping it cannot lock. */
    if (mlock((char *)map + base, window) == 0) {
        cudaError_t e = cudaHostRegister((char *)map + base, window,
                                         cudaHostRegisterDefault);
        printf("register mlocked window: %s\n", cudaGetErrorString(e));
        if (e == cudaSuccess) {
            run("mlocked registered", (char *)map + base);
            cudaHostUnregister((char *)map + base);
        }
        (void)cudaGetLastError();
        munlock((char *)map + base, window);
    } else {
        perror("mlock");
    }
    run("pinned copy of window", pin);

    const size_t big = 8 * slice;
    cudaDeviceSynchronize();
    double t0 = now_ms();
    for (int i = 0; i < reps / 8; i++) {
        cudaMemcpy(dev, (char *)pin + (i % 8) * big, big,
                   cudaMemcpyHostToDevice);
    }
    cudaDeviceSynchronize();
    report("pinned 4.5 MiB", reps / 8, big, now_ms() - t0);
    return 0;
}
