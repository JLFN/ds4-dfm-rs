/* ds4_tensor_ids.h — GGUF tensor type ids that cross the host/native
 * boundary as plain integers.
 *
 * ds4.c's `ds4_tensor_type` enum owns the full table; the CUDA translation
 * unit does not include ds4.c and the Metal/API headers keep their own
 * declarations, so the few ids passed through the GPU API live here once. */
#ifndef DS4_TENSOR_IDS_H
#define DS4_TENSOR_IDS_H

#define DS4_GPU_WEIGHT_F32  0u
#define DS4_GPU_WEIGHT_BF16 30u

#endif
