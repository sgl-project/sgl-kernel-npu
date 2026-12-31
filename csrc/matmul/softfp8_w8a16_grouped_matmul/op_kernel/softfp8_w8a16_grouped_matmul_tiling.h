// SPDX-License-Identifier: MIT

#ifndef SGL_CANN_SOFTFP8_W8A16_GROUPED_MATMUL_TILING_H
#define SGL_CANN_SOFTFP8_W8A16_GROUPED_MATMUL_TILING_H

#include <cstdint>

namespace optiling {

enum Softfp8GroupedMatmulDispatchMode : uint32_t {
    SOFTFP8_GMM_STRIP2_128X128 = 0,
    SOFTFP8_GMM_STRIP2_128X256 = 1,
    SOFTFP8_GMM_STRIP1_128X256 = 2,
    SOFTFP8_GMM_STANDARD_128X256 = 3,
};

struct SglSoftfp8W8a16GroupedMatmulTilingData {
    uint32_t g{0};
    uint32_t m{0};
    uint32_t n{0};
    uint32_t k{0};
    uint32_t dispatchMode{0};
};
static_assert(sizeof(SglSoftfp8W8a16GroupedMatmulTilingData) == 5 * sizeof(uint32_t),
              "Host and Kernel must share the same tiling layout");

}  // namespace optiling

#endif  // SGL_CANN_SOFTFP8_W8A16_GROUPED_MATMUL_TILING_H
