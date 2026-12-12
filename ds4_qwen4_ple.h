#ifndef DS4_QWEN4_PLE_H
#define DS4_QWEN4_PLE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ds4_ple.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen4-35B-A3B PLE row.  The 35B table is 128 BF16 values per row (256 B),
 * the FP8 form one byte per value (128 B).  The 3.8 artifact keeps its own
 * 160/320 defaults in ds4_ple.h. */
#define DS4_QWEN4_PLE_ROW_DIM 128u
#define DS4_QWEN4_PLE_ROW_BYTES 256u
#define DS4_QWEN4_PLE_FP8_ROW_BYTES 128u

/* Row width encoded by a store layout: BF16 keeps two bytes per value, FP8
 * one code per value.  The manifest and the host descriptor both carry the
 * byte stride, so the width is data, not a compile-time constant. */
static inline bool ds4_qwen4_ple_layout_row_dim(
        const ds4_ple_layout *layout,
        uint32_t *row_dim) {
    if (!layout || !row_dim) return false;
    uint32_t dim = 0;
    if (layout->format_version == 2u) {
        dim = layout->row_stride_bytes;
    } else if (layout->format_version == 3u &&
               layout->row_stride_bytes % 66u == 0u) {
        /* YoungAi DSE4 v3: one 66-byte IQ4_NL block per 128 values
         * (`src/common/ds4_engram4.h:40,166-170`). */
        dim = (layout->row_stride_bytes / 66u) * 128u;
    } else if (layout->format_version == 1u &&
               (layout->row_stride_bytes & 1u) == 0u) {
        dim = layout->row_stride_bytes / 2u;
    }
    if (dim == 0u) return false;
    *row_dim = dim;
    return true;
}

/* Decode one row from the store's up-to-two segments into row_dim BF16
 * values.  FP8 passes its 256-entry BF16 decode table; BF16 passes NULL and
 * the bytes are copied unchanged.  A row may straddle a page boundary, so
 * the two-segment form is handled for both widths. */
static inline bool ds4_qwen4_ple_decode_row(
        const ds4_ple_row_view *view,
        uint32_t row_dim,
        const uint16_t *decode_table,
        uint16_t *output) {
    if (!view || !output || row_dim == 0u ||
        view->segment_count < 1u || view->segment_count > 2u)
        return false;
    const uint32_t first = view->segment_bytes[0];
    const uint32_t total = first +
        (view->segment_count == 2u ? view->segment_bytes[1] : 0u);
    if (decode_table) {
        if (total != row_dim) return false;
        for (uint32_t column = 0; column < row_dim; column++) {
            const uint8_t code = column < first
                ? view->segments[0][column]
                : view->segments[1][column - first];
            output[column] = decode_table[code];
        }
        return true;
    }
    if (total != row_dim * 2u) return false;
    for (uint32_t column = 0; column < row_dim; column++) {
        const uint32_t byte = column * 2u;
        const uint8_t *source = byte < first
            ? view->segments[0] + byte
            : view->segments[1] + (byte - first);
        memcpy(&output[column], source, sizeof(uint16_t));
    }
    return true;
}

#ifdef __cplusplus
}
#endif

#endif
