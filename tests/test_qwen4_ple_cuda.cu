/* Qwen4-35B PLE row width 128: CUDA gather against the CPU reader.
 *
 * Builds a synthetic 128-row BF16 sidecar (one row per logical part, four
 * physical files), opens it through ds4_ple_store_open_host, gathers every
 * row with cuda/qwen4_ple.cu and compares the device output with the store's
 * CPU read_row.  A 128-row table is 256 B per row, so the CPU side is the
 * reference; the CUDA path must be bit-identical. */

#include "cuda/qwen4_ple.h"

#include "ds4_ple.h"
#include "native/bridge/ds4_host_load.h"

#include <cuda_runtime.h>

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PARTS 128u
#define FILES 4u
#define PARTS_PER_FILE (PARTS / FILES)
#define FILE_BYTES (PARTS_PER_FILE * 4096u)

static int failures;

#define REQUIRE(cond, what)                                                  \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, what);   \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static uint16_t row_value(uint32_t row, uint32_t column) {
    return (uint16_t)(0x3C00u + ((row * 257u + column * 17u) & 0x3FFu));
}

static bool write_files(const char *root, char names[FILES][32]) {
    for (uint32_t file = 0; file < FILES; file++) {
        snprintf(names[file], 32, "part-%u.bin", file);
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", root, names[file]);
        uint8_t page[4096];
        FILE *f = fopen(path, "wb");
        if (!f) return false;
        for (uint32_t part = 0; part < PARTS_PER_FILE; part++) {
            const uint32_t row = file * PARTS_PER_FILE + part;
            memset(page, 0, sizeof(page));
            for (uint32_t column = 0; column < 128u; column++) {
                const uint16_t value = row_value(row, column);
                memcpy(page + column * sizeof(uint16_t), &value, sizeof(value));
            }
            if (fwrite(page, 1, sizeof(page), f) != sizeof(page)) {
                fclose(f);
                return false;
            }
        }
        if (fclose(f) != 0) return false;
    }
    return true;
}

int main(void) {
    char root[] = "/tmp/ds4-qwen4-ple-XXXXXX";
    if (!mkdtemp(root)) {
        fprintf(stderr, "mkdtemp: %s\n", strerror(errno));
        return 1;
    }
    char names[FILES][32];
    if (!write_files(root, names)) {
        fprintf(stderr, "cannot write synthetic PLE files\n");
        return 1;
    }

    ds4_host_ple host;
    memset(&host, 0, sizeof(host));
    host.root = root;
    host.version = 1u;
    host.row_stride = 256u;
    host.usable_rows = PARTS;
    host.padded_rows = PARTS;
    host.vocab = 128u;
    host.eos = 1u;
    host.multipliers[0] = 3u;
    host.multipliers[1] = 5u;
    host.multipliers[2] = 7u;
    for (uint32_t head = 0; head < DS4_HOST_PLE_HEADS; head++) {
        host.head_vocab[head] = PARTS / DS4_HOST_PLE_HEADS;
        host.head_offset[head] = (uint64_t)head * (PARTS / DS4_HOST_PLE_HEADS);
    }
    host.workers = 2u;
    host.cache_bytes = 1024u * 1024u;
    for (uint32_t file = 0; file < FILES; file++) {
        host.files[file].name = names[file];
        host.files[file].bytes = FILE_BYTES;
    }
    for (uint32_t part = 0; part < PARTS; part++) {
        host.parts[part].row_start = part;
        host.parts[part].rows = 1u;
        host.parts[part].offset = (uint64_t)(part % PARTS_PER_FILE) * 4096u;
        host.parts[part].file = part / PARTS_PER_FILE;
    }

    char error[256] = {0};
    ds4_ple_store *store = ds4_ple_store_open_host(&host, false, error, sizeof(error));
    if (!store) {
        fprintf(stderr, "open store: %s\n", error);
        return 1;
    }
    const ds4_ple_layout *layout = ds4_ple_store_layout(store);
    REQUIRE(layout && layout->embedding_row_dimension == 128u,
            "host store carries the 128-value row width");

    ds4_qwen4_ple_cuda *cuda = ds4_qwen4_ple_cuda_create(store, error, sizeof(error));
    if (!cuda) {
        fprintf(stderr, "create PLE CUDA context: %s\n", error);
        ds4_ple_store_close(store);
        return 1;
    }

    uint64_t row_ids[PARTS];
    for (uint32_t row = 0; row < PARTS; row++) row_ids[row] = row;
    const size_t values = (size_t)PARTS * 128u;
    void *device = NULL;
    REQUIRE(cudaMalloc(&device, values * sizeof(uint16_t)) == cudaSuccess,
            "device output allocation");
    cudaStream_t stream = NULL;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
            "stream creation");
    REQUIRE(ds4_qwen4_ple_cuda_gather(
                cuda, row_ids, PARTS / DS4_PLE_N_HEADS, device, stream,
                error, sizeof(error)),
            "128-row CUDA gather");
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess,
            "gather stream completes");

    uint16_t *host_output = (uint16_t *)malloc(values * sizeof(uint16_t));
    REQUIRE(host_output != NULL, "host output allocation");
    if (host_output)
        REQUIRE(cudaMemcpy(host_output, device, values * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost) == cudaSuccess,
                "download gathered rows");

    uint16_t expected[128];
    for (uint32_t row = 0; row < PARTS; row++) {
        REQUIRE(ds4_ple_store_read_row(store, row, expected, sizeof(expected),
                                       error, sizeof(error)),
                "CPU row read");
        if (host_output)
            for (uint32_t column = 0; column < 128u; column++)
                REQUIRE(host_output[(size_t)row * 128u + column] == expected[column],
                        "CUDA row matches the CPU reader");
    }

    ds4_qwen4_ple_cuda_stats stats;
    ds4_qwen4_ple_cuda_get_stats(cuda, &stats);
    REQUIRE(stats.gather_calls == 1u, "one gather call recorded");
    REQUIRE(stats.gathered_rows == PARTS, "128 rows gathered");
    REQUIRE(stats.output_bytes == values * sizeof(uint16_t),
            "output byte count follows the row width");

    free(host_output);
    if (device) cudaFree(device);
    if (stream) cudaStreamDestroy(stream);
    ds4_qwen4_ple_cuda_destroy(cuda);
    ds4_ple_store_close(store);
    for (uint32_t file = 0; file < FILES; file++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", root, names[file]);
        unlink(path);
    }
    rmdir(root);

    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen4_ple_cuda: all checks passed\n");
    return 0;
}
