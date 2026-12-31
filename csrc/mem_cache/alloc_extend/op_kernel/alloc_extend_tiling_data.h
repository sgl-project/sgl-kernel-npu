// SPDX-License-Identifier: MIT

#ifndef ALLOC_EXTENT_TILING_H
#define ALLOC_EXTENT_TILING_H

#include <cstdint>
#include <cstddef>
namespace optiling {

struct AllocExtendTilingData {
    int32_t batch_size;
    int32_t page_size;
    int32_t used_core_num;
    int64_t total_extend_tokens;
};
static_assert(sizeof(AllocExtendTilingData) == 24, "Host and Kernel must share the tiling layout");
static_assert(offsetof(AllocExtendTilingData, total_extend_tokens) == 16, "Tiling int64 alignment mismatch");

}  // namespace optiling

#endif  // ALLOC_EXTENT_TILING_H
