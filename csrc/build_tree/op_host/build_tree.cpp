// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "defines.h"
#include "build_tree_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "aclrtlaunch_build_tree_efficient.h"
#include "torch_helper.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace sglang {
namespace npu_kernel {
constexpr uint32_t PADDING_BYTE = 32U;

at::Tensor get_tiling(int32_t &block_dim, int32_t &workspace_size, int32_t batch_size, int64_t mask_size, int64_t topk,
                      int64_t depth, int64_t draft_token_num, int64_t tree_mask_mode)
{
    auto ascendc_platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!ascendc_platform) {
        throw std::runtime_error("Invalid AscendC platform instance");
    }
    uint64_t ub_size = 0;
    ascendc_platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    const uint64_t draft_u = static_cast<uint64_t>(draft_token_num);
    constexpr uint64_t kAlign32B = 32;
    constexpr uint64_t kReservedUbBytes = 16384;
    if (ub_size <= kReservedUbBytes || draft_u > (std::numeric_limits<uint64_t>::max() - kAlign32B) / sizeof(int64_t)) {
        throw std::invalid_argument("draft_token_num exceeds UB capacity");
    }
    const uint64_t usable_ub = ub_size - kReservedUbBytes;
    const uint64_t mask_buf_bytes = ((draft_u * sizeof(bool) + kAlign32B - 1) / kAlign32B) * kAlign32B;
    const uint64_t i64_buf_bytes = ((draft_u * sizeof(int64_t) + kAlign32B - 1) / kAlign32B) * kAlign32B;
    if (i64_buf_bytes > std::numeric_limits<uint32_t>::max() || i64_buf_bytes > usable_ub / 4 ||
        mask_buf_bytes > usable_ub - 4 * i64_buf_bytes) {
        throw std::invalid_argument("draft_token_num exceeds UB capacity");
    }

    int32_t max_aiv_core = static_cast<int32_t>(ascendc_platform->GetCoreNumAiv());
    if (max_aiv_core <= 0) {
        throw std::runtime_error("Invalid AIV core count");
    }
    block_dim = std::min(max_aiv_core, batch_size);
    workspace_size = static_cast<int32_t>(ascendc_platform->GetLibApiWorkSpaceSize());

    // align to 32 bytes
    int32_t tiling_size = (sizeof(BuildTreeTilingData) + PADDING_BYTE - 1) / PADDING_BYTE * PADDING_BYTE;
    auto tiling_buffer = at::empty({tiling_size}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));

    BuildTreeTilingData *tiling_data = reinterpret_cast<BuildTreeTilingData *>(tiling_buffer.data_ptr());
    tiling_data->topk = topk;
    tiling_data->depth = depth;
    tiling_data->draft_token_num = draft_token_num;
    tiling_data->tree_mask_mode = tree_mask_mode;
    tiling_data->mask_size = mask_size;
    tiling_data->batch_size = batch_size;

    const int32_t num_big_core = batch_size % block_dim;
    tiling_data->big_core_num = num_big_core == 0 ? block_dim : num_big_core;
    tiling_data->big_core_tile_num =
        static_cast<int32_t>((static_cast<int64_t>(batch_size) + static_cast<int64_t>(block_dim) - 1) / block_dim);
    tiling_data->small_core_tile_num = batch_size / block_dim;

    auto tiling_tensor = TorchNpuHelper::CopyTensorHostToDevice(tiling_buffer);
    return tiling_tensor;
}

HOST_API void build_tree_efficient(const at::Tensor &parent_list, const at::Tensor &selected_index,
                                   const at::Tensor &verified_seq_len, const at::Tensor &tree_mask,
                                   const at::Tensor &positions, const at::Tensor &retrive_index,
                                   const at::Tensor &retrive_next_token, const at::Tensor &retrive_next_sibling,
                                   int64_t topk, int64_t depth, int64_t draft_token_num, int64_t tree_mask_mode)
{
    if (QLEN_ONLY_BITPACKING == tree_mask_mode) {
        throw std::runtime_error("Not implemented");
    }
    if (tree_mask_mode != FULL_MASK && tree_mask_mode != QLEN_ONLY) {
        throw std::invalid_argument("Unsupported tree_mask_mode");
    }
    if (topk <= 0 || depth <= 0 || draft_token_num <= 0) {
        throw std::invalid_argument("topk, depth, and draft_token_num must be positive");
    }
    if (depth > 1 && topk > (std::numeric_limits<int64_t>::max() - 1) / (depth - 1)) {
        throw std::invalid_argument("parent_list stride overflow");
    }

    if (parent_list.options().dtype() != at::kLong || selected_index.options().dtype() != at::kLong ||
        verified_seq_len.options().dtype() != at::kLong || tree_mask.options().dtype() != at::kBool ||
        positions.options().dtype() != at::kLong || retrive_index.options().dtype() != at::kLong ||
        retrive_next_token.options().dtype() != at::kLong || retrive_next_sibling.options().dtype() != at::kLong) {
        throw std::invalid_argument(
            "Invalid input datetype. "
            "Support combo: int64, int64, int64, bool, int64, int64, int64, int64");
    }
    if (parent_list.dim() == 0 || tree_mask.dim() == 0) {
        throw std::invalid_argument("parent_list and tree_mask must be non-scalar tensors");
    }
    const int64_t batch_size_64 = parent_list.size(0);
    const int64_t mask_size = tree_mask.numel();
    if (batch_size_64 <= 0 || batch_size_64 > std::numeric_limits<int32_t>::max() || mask_size <= 0) {
        throw std::invalid_argument("Invalid batch_size or mask_size");
    }
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t batch_u = static_cast<uint64_t>(batch_size_64);
    const uint64_t draft_u = static_cast<uint64_t>(draft_token_num);
    const int64_t parent_stride = topk * (depth - 1) + 1;
    if (depth > 1 && (static_cast<uint64_t>(parent_stride) > kMaxI64 / batch_u ||
                      parent_list.numel() < batch_size_64 * parent_stride)) {
        throw std::invalid_argument("parent_list buffer is smaller than required");
    }
    if (draft_u > kMaxI64 / batch_u) {
        throw std::invalid_argument("batch_size * draft_token_num overflow");
    }
    const int64_t total_draft_tokens = batch_size_64 * draft_token_num;
    if (selected_index.numel() < batch_size_64 * (draft_token_num - 1) || verified_seq_len.numel() < batch_size_64 ||
        positions.numel() < total_draft_tokens || retrive_index.numel() < total_draft_tokens ||
        retrive_next_token.numel() < total_draft_tokens || retrive_next_sibling.numel() < total_draft_tokens) {
        throw std::invalid_argument("Input or output tensor buffer is smaller than required");
    }
    if (draft_u > std::numeric_limits<uint64_t>::max() / draft_u ||
        batch_u > static_cast<uint64_t>(mask_size) / (draft_u * draft_u)) {
        throw std::invalid_argument("tree_mask buffer is smaller than required");
    }

    int32_t block_dim;
    int32_t workspace_size;
    const int32_t batch_size = static_cast<int32_t>(batch_size_64);

    at::Tensor tiling_tensor =
        get_tiling(block_dim, workspace_size, batch_size, mask_size, topk, depth, draft_token_num, tree_mask_mode);

    auto workspace_tensor =
        at::empty({workspace_size}, at::TensorOptions().dtype(at::kByte).device(parent_list.options().device()));
    /* launch the kernel function via torch */
    EXEC_KERNEL_CMD(build_tree_efficient, block_dim, parent_list, selected_index, verified_seq_len, tree_mask,
                    positions, retrive_index, retrive_next_token, retrive_next_sibling, workspace_tensor,
                    tiling_tensor);
}

}  // namespace npu_kernel
}  // namespace sglang
