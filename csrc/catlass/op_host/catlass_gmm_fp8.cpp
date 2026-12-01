// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <map>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <ATen/ATen.h>
#include <torch/library.h>

#include "tiling/platform/platform_ascendc.h"
#include "defines.h"
#include "torch_helper.h"
#include "catlass_op_utils.h"
#include "aclrtlaunch_catlass_fp8w8a16_gmm_bfloat16_t.h"

namespace sglang {
namespace npu_kernel {
HOST_API at::Tensor softfp8_w8a16_grouped_matmul(const at::Tensor &mat1, const at::Tensor &mat2,
                                                 const at::Tensor &scale, const at::Tensor &groupList,
                                                 const std::string &outDType)
{
    constexpr int64_t kBlockSize = 128;
    at::ScalarType scalar_type = mat1.scalar_type();

    TORCH_CHECK(scalar_type == at::kBFloat16, "only support bf16");
    TORCH_CHECK(mat1.dim() == 2, "x should be [M, K]");
    TORCH_CHECK(mat2.scalar_type() == at::kByte, "weight should be uint8 storing fp8 bits");
    TORCH_CHECK(mat2.dim() == 3, "weight should be [g, k, n]");
    TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale should be float32");
    TORCH_CHECK(scale.dim() == 3, "scale should be [g, ceil(k/128), ceil(n/128)]");
    TORCH_CHECK(groupList.scalar_type() == at::kLong, "groupList should be int64");
    TORCH_CHECK(groupList.dim() == 1, "groupList should be 1D");

    int64_t m64 = mat1.size(0);
    int64_t k64 = mat1.size(1);
    int64_t n64 = mat2.size(2);
    int64_t g64 = mat2.size(0);
    int64_t scale_rows = (k64 + kBlockSize - 1) / kBlockSize;
    int64_t scale_cols = (n64 + kBlockSize - 1) / kBlockSize;

    TORCH_CHECK(mat2.size(1) == k64, "weight shape mismatch: expect K dim to equal mat1.size(1)");
    TORCH_CHECK(scale.size(0) == g64 && scale.size(1) == scale_rows && scale.size(2) == scale_cols,
                "scale shape mismatch: expect [g, ceil(k/128), ceil(n/128)]");
    TORCH_CHECK(groupList.numel() == g64, "groupList length should equal group count g");

    uint32_t m = static_cast<uint32_t>(m64);
    uint32_t k = static_cast<uint32_t>(k64);
    uint32_t n = static_cast<uint32_t>(n64);
    uint32_t g = static_cast<uint32_t>(g64);

    void *x_ptr = mat1.data_ptr();
    void *w_ptr = mat2.data_ptr();
    void *scale_ptr = scale.data_ptr();
    void *group_list_ptr = groupList.data_ptr();

    at::ScalarType out_scalar_type = (outDType == "bf16" || outDType == "bfloat16")
                                         ? at::kBFloat16
                                         : AclDtypeToTorchDtype(TypeStrToAclDtype(outDType));
    at::Tensor output = GetOutputTensor({m, n}, out_scalar_type);
    void *y_ptr = output.data_ptr();

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    static const uint32_t cachedAicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t aicCoreNum = cachedAicCoreNum;
    // Exact L2-friendly workspace matching kernel dispatch (capped at <= 96 MB to stay L2-resident):
    // - K <= 4096, g <= 16 && m <= g * 16 (small-G decode): 2 ping-pong K x 128 strips/core (<= 48 MB).
    // - K <= 4096, other: 2 ping-pong K x 256 strips/core (<= 96 MB in L2).
    // - 4096 < K <= 8192, m <= g * 64 (decode / low-M skewed): 2 ping-pong K x 128 strips/core (<= 96 MB).
    // - 4096 < K <= 8192, m > g * 64 (prefill / heavy skewed): 1 K x 256 strip/core (<= 96 MB).
    // - K > 8192: standard K-tile ping-pong (6 MB).
    int64_t workspace_size = 0;
    if (k64 <= 4096) {
        if (g64 <= 16 && m64 <= g64 * 16LL) {
            workspace_size = 2LL * k64 * 128 * 2 * aicCoreNum;
        } else {
            workspace_size = 2LL * k64 * 256 * 2 * aicCoreNum;
        }
    } else if (k64 <= 8192) {
        if (m64 <= g64 * 64LL) {
            workspace_size = 2LL * k64 * 128 * 2 * aicCoreNum;
        } else {
            workspace_size = 1LL * k64 * 256 * 2 * aicCoreNum;
        }
    } else {
        workspace_size = 2LL * 256 * 256 * 2 * aicCoreNum;
    }
    auto workspace_tensor =
        at::empty({workspace_size}, at::TensorOptions().dtype(at::kByte).device(mat1.options().device()));
    void *workspace_ptr = workspace_tensor.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("catlass_fp8w8a16_gmm_bfloat16_t");
    cmd.SetCustomHandler(
        [aicCoreNum, stream, x_ptr, w_ptr, scale_ptr, group_list_ptr, y_ptr, workspace_ptr, g, m, n, k]() -> int {
            ACLRT_LAUNCH_KERNEL(catlass_fp8w8a16_gmm_bfloat16_t)
            (aicCoreNum, stream, x_ptr, w_ptr, scale_ptr, group_list_ptr, y_ptr, workspace_ptr, g, m, n, k);
            return 0;
        });
    cmd.Run();

    return output;
}

}  // namespace npu_kernel
}  // namespace sglang
