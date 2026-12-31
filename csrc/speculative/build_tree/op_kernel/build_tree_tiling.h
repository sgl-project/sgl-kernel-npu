// SPDX-License-Identifier: MIT

// Provenance: sgl-project/sglang sgl-kernel/csrc/speculative/eagle_utils.cu
// -> sgl-kernel-npu csrc/build_tree/ -> this independent CANN implementation.
// The original import revision is unknown. Computation is preserved; the native
// CANN interface and tiling transport are adapted here.

#ifndef SGL_CANN_BUILD_TREE_TILING_H
#define SGL_CANN_BUILD_TREE_TILING_H

#include <cstdint>
namespace sglang {
namespace npu_kernel {

typedef enum { FULL_MASK = 0, QLEN_ONLY = 1, QLEN_ONLY_BITPACKING = 2 } TreeMaskMode;

struct BuildTreeTilingData {
    int64_t topk;
    int64_t depth;
    int64_t draft_token_num;
    int64_t tree_mask_mode;

    int32_t batch_size;
    int32_t mask_size;

    int32_t big_core_num;
    int32_t big_core_tile_num;
    int32_t small_core_tile_num;
};

}  // namespace npu_kernel
}  // namespace sglang

#endif  // SGL_CANN_BUILD_TREE_TILING_H
