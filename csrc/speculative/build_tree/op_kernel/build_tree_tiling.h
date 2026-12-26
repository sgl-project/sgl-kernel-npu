// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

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
    int64_t mask_size;

    int32_t batch_size;
    int32_t big_core_num;
    int32_t big_core_tile_num;
    int32_t small_core_tile_num;
};

static_assert(sizeof(BuildTreeTilingData) == 56, "BuildTreeTilingData must be 56 bytes with no padding");

}  // namespace npu_kernel
}  // namespace sglang

#endif  // SGL_CANN_BUILD_TREE_TILING_H
