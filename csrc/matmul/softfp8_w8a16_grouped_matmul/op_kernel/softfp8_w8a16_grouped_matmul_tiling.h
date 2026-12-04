// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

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
