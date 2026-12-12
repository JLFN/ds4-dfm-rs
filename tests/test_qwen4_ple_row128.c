/* Qwen4-35B PLE row width 128: CPU decode and page-boundary straddle.
 *
 * The row is data, not a build constant: the 35B table stores 128 BF16
 * values (256 B) or 128 FP8 codes (128 B).  This test pins the decoder that
 * ds4_ple_store_read_row uses, including a row split across a 4 KiB page. */

#include "ds4_qwen4_ple.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void test_bf16_contiguous(void) {
    uint8_t row[DS4_QWEN4_PLE_ROW_BYTES];
    for (uint32_t column = 0; column < DS4_QWEN4_PLE_ROW_DIM; column++) {
        const uint16_t value = row_value(7u, column);
        memcpy(row + column * sizeof(uint16_t), &value, sizeof(value));
    }
    const ds4_ple_row_view view = {
        .segments = {row, NULL},
        .segment_bytes = {DS4_QWEN4_PLE_ROW_BYTES, 0},
        .slots = {0, 0},
        .segment_count = 1,
    };
    uint16_t output[DS4_QWEN4_PLE_ROW_DIM];
    REQUIRE(ds4_qwen4_ple_decode_row(&view, DS4_QWEN4_PLE_ROW_DIM, NULL, output),
            "BF16 contiguous decode succeeds");
    for (uint32_t column = 0; column < DS4_QWEN4_PLE_ROW_DIM; column++)
        REQUIRE(output[column] == row_value(7u, column),
                "BF16 contiguous value matches");
}

/* A row that starts 192 B before a page boundary keeps 192 B in the first
 * segment and 64 B in the second.  The 3.8 320 B row straddles pages
 * routinely; the 128-row widths divide 4 KiB, so this is the synthetic
 * form of the same two-segment view. */
static void test_bf16_page_straddle(void) {
    uint8_t first[192];
    uint8_t second[DS4_QWEN4_PLE_ROW_BYTES - sizeof(first)];
    for (uint32_t column = 0; column < DS4_QWEN4_PLE_ROW_DIM; column++) {
        const uint16_t value = row_value(11u, column);
        const uint32_t byte = column * sizeof(uint16_t);
        uint8_t *segment = byte < sizeof(first) ? first : second;
        const uint32_t local = byte < sizeof(first) ? byte : byte - sizeof(first);
        memcpy(segment + local, &value, sizeof(value));
    }
    const ds4_ple_row_view view = {
        .segments = {first, second},
        .segment_bytes = {sizeof(first), sizeof(second)},
        .slots = {0, 0},
        .segment_count = 2,
    };
    uint16_t output[DS4_QWEN4_PLE_ROW_DIM];
    REQUIRE(ds4_qwen4_ple_decode_row(&view, DS4_QWEN4_PLE_ROW_DIM, NULL, output),
            "BF16 straddled decode succeeds");
    for (uint32_t column = 0; column < DS4_QWEN4_PLE_ROW_DIM; column++)
        REQUIRE(output[column] == row_value(11u, column),
                "BF16 straddled value matches");
}

static void test_fp8_decode(void) {
    uint16_t table[DS4_PLE_FP8_CODES];
    for (uint32_t code = 0; code < DS4_PLE_FP8_CODES; code++)
        table[code] = (uint16_t)(code * 37u + 5u);
    uint8_t first[77];
    uint8_t second[DS4_QWEN4_PLE_FP8_ROW_BYTES - sizeof(first)];
    for (uint32_t column = 0; column < DS4_QWEN4_PLE_ROW_DIM; column++) {
        const uint8_t code = (uint8_t)(column * 3u + 1u);
        if (column < sizeof(first))
            first[column] = code;
        else
            second[column - sizeof(first)] = code;
    }
    const ds4_ple_row_view view = {
        .segments = {first, second},
        .segment_bytes = {sizeof(first), sizeof(second)},
        .slots = {0, 0},
        .segment_count = 2,
    };
    uint16_t output[DS4_QWEN4_PLE_ROW_DIM];
    REQUIRE(ds4_qwen4_ple_decode_row(&view, DS4_QWEN4_PLE_ROW_DIM, table, output),
            "FP8 straddled decode succeeds");
    for (uint32_t column = 0; column < DS4_QWEN4_PLE_ROW_DIM; column++)
        REQUIRE(output[column] == table[(uint8_t)(column * 3u + 1u)],
                "FP8 decoded value matches");
}

static void test_rejects_wrong_sizes(void) {
    uint8_t row[DS4_QWEN4_PLE_ROW_BYTES] = {0};
    uint16_t output[DS4_QWEN4_PLE_ROW_DIM];
    const ds4_ple_row_view short_view = {
        .segments = {row, NULL},
        .segment_bytes = {DS4_QWEN4_PLE_ROW_BYTES - 2u, 0},
        .slots = {0, 0},
        .segment_count = 1,
    };
    REQUIRE(!ds4_qwen4_ple_decode_row(&short_view, DS4_QWEN4_PLE_ROW_DIM, NULL, output),
            "BF16 short row is rejected");
    const ds4_ple_row_view fp8_view = {
        .segments = {row, NULL},
        .segment_bytes = {DS4_QWEN4_PLE_FP8_ROW_BYTES, 0},
        .slots = {0, 0},
        .segment_count = 1,
    };
    REQUIRE(!ds4_qwen4_ple_decode_row(&fp8_view, DS4_QWEN4_PLE_ROW_DIM, NULL, output),
            "FP8 byte count is rejected for BF16");
}

static void test_layout_width(void) {
    ds4_ple_layout layout = {0};
    uint32_t dim = 0;
    layout.format_version = 1;
    layout.row_stride_bytes = DS4_QWEN4_PLE_ROW_BYTES;
    REQUIRE(ds4_qwen4_ple_layout_row_dim(&layout, &dim) && dim == 128u,
            "BF16 256 B stride is a 128-value row");
    layout.format_version = 2;
    layout.row_stride_bytes = DS4_QWEN4_PLE_FP8_ROW_BYTES;
    REQUIRE(ds4_qwen4_ple_layout_row_dim(&layout, &dim) && dim == 128u,
            "FP8 128 B stride is a 128-value row");
    layout.format_version = 1;
    layout.row_stride_bytes = 161;
    REQUIRE(!ds4_qwen4_ple_layout_row_dim(&layout, &dim),
            "odd BF16 stride is rejected");
    layout.format_version = 3;
    layout.row_stride_bytes = 256;
    REQUIRE(!ds4_qwen4_ple_layout_row_dim(&layout, &dim),
            "unknown format is rejected");
}

int main(void) {
    test_bf16_contiguous();
    test_bf16_page_straddle();
    test_fp8_decode();
    test_rejects_wrong_sizes();
    test_layout_width();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen4_ple_row128: all checks passed\n");
    return 0;
}
