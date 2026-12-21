// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "aclnn_runtime.h"
#include "aclnn_sgl_softfp8_w8a16_grouped_matmul.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>

#include <limits>
#include <string>

namespace {

bool is_base_format(const at::Tensor &tensor)
{
    const auto format = static_cast<aclFormat>(at_npu::native::get_npu_format(tensor));
    return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCL || format == ACL_FORMAT_NCHW ||
           format == ACL_FORMAT_NHWC || format == ACL_FORMAT_NCDHW || format == ACL_FORMAT_NDHWC;
}

at::Tensor softfp8_w8a16_grouped_matmul(const at::Tensor &mat1, const at::Tensor &mat2, const at::Tensor &scale,
                                        const at::Tensor &groupList, const std::string &outDType)
{
    constexpr int64_t kBlockSize = 128;

    TORCH_CHECK(outDType == "bf16" || outDType == "bfloat16",
                "softfp8_w8a16_grouped_matmul only supports bf16 output dtype, got ", outDType);
    TORCH_CHECK(mat1.device().type() == c10::DeviceType::PrivateUse1, "mat1 must be on an NPU");
    TORCH_CHECK(
        mat2.device() == mat1.device() && scale.device() == mat1.device() && groupList.device() == mat1.device(),
        "all input tensors must be on the same NPU");
    TORCH_CHECK(mat1.scalar_type() == at::kBFloat16, "mat1 must be bfloat16, got ", mat1.scalar_type());
    TORCH_CHECK(mat2.scalar_type() == at::kByte, "mat2 must be uint8 storing fp8 e4m3fn bits, got ",
                mat2.scalar_type());
    TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale must be float32, got ", scale.scalar_type());
    TORCH_CHECK(groupList.scalar_type() == at::kLong, "groupList must be int64, got ", groupList.scalar_type());
    TORCH_CHECK(mat1.dim() == 2, "mat1 must be 2D [M, K], got ", mat1.dim(), "D");
    TORCH_CHECK(mat2.dim() == 3, "mat2 must be 3D [G, K, N], got ", mat2.dim(), "D");
    TORCH_CHECK(scale.dim() == 3, "scale must be 3D [G, ceil(K/128), ceil(N/128)], got ", scale.dim(), "D");
    TORCH_CHECK(groupList.dim() == 1, "groupList must be 1D [G], got ", groupList.dim(), "D");
    TORCH_CHECK(mat1.is_contiguous() && mat2.is_contiguous() && scale.is_contiguous() && groupList.is_contiguous(),
                "mat1, mat2, scale and groupList must be contiguous");
    TORCH_CHECK(is_base_format(mat1) && is_base_format(mat2) && is_base_format(scale) && is_base_format(groupList),
                "mat1, mat2, scale and groupList must use a base (non-fractal) storage format");

    const int64_t m = mat1.size(0);
    const int64_t k = mat1.size(1);
    const int64_t g = mat2.size(0);
    const int64_t n = mat2.size(2);
    TORCH_CHECK(g > 0 && k > 0 && n > 0, "G, K and N must be positive, got G=", g, ", K=", k, ", N=", n);
    TORCH_CHECK(mat2.size(1) == k, "weight shape mismatch: expect mat2.size(1) == ", k, ", got ", mat2.size(1));
    const int64_t scaleRows = (k + kBlockSize - 1) / kBlockSize;
    const int64_t scaleCols = (n + kBlockSize - 1) / kBlockSize;
    TORCH_CHECK(scale.size(0) == g && scale.size(1) == scaleRows && scale.size(2) == scaleCols,
                "scale shape mismatch: expect [", g, ", ", scaleRows, ", ", scaleCols, "], got [", scale.size(0), ", ",
                scale.size(1), ", ", scale.size(2), "]");
    TORCH_CHECK(groupList.size(0) == g, "groupList length mismatch: expect ", g, ", got ", groupList.size(0));

    constexpr uint64_t kMaxUint32 = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(static_cast<uint64_t>(g) <= kMaxUint32 && static_cast<uint64_t>(m) <= kMaxUint32 &&
                    static_cast<uint64_t>(k) <= kMaxUint32 && static_cast<uint64_t>(n) <= kMaxUint32,
                "G, M, K and N must fit uint32_t");

    const c10::DeviceGuard guard(mat1.device());
    if (c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None) {
        auto groupListCpu = groupList.to(at::kCPU).contiguous();
        const int64_t *ends = groupListCpu.data_ptr<int64_t>();
        int64_t prev = 0;
        for (int64_t i = 0; i < g; ++i) {
            const int64_t cur = ends[i];
            TORCH_CHECK(cur >= prev && cur <= m, "groupList must be non-decreasing cumulative ends within [0, ", m,
                        "], got groupList[", i, "]=", cur, " after ", prev);
            prev = cur;
        }
        TORCH_CHECK(prev == m, "groupList final prefix sum must equal M=", m, ", got ", prev);
    }
    auto output = at::empty({m, n}, mat1.options());
    if (m == 0) {
        return output;
    }

    static auto query = reinterpret_cast<decltype(&aclnnSglSoftfp8W8a16GroupedMatmulGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglSoftfp8W8a16GroupedMatmulGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglSoftfp8W8a16GroupedMatmul)>(
        sgl_cann::op_api_symbol("aclnnSglSoftfp8W8a16GroupedMatmul"));

    auto xDesc = sgl_cann::tensor_descriptor(mat1, ACL_BF16);
    auto wDesc = sgl_cann::tensor_descriptor(mat2, ACL_UINT8);
    auto scaleDesc = sgl_cann::tensor_descriptor(scale, ACL_FLOAT);
    auto groupListDesc = sgl_cann::tensor_descriptor(groupList, ACL_INT64);
    auto outDesc = sgl_cann::tensor_descriptor(output, ACL_BF16);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        query(xDesc.get(), wDesc.get(), scaleDesc.get(), groupListDesc.get(), outDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "softfp8_w8a16_grouped_matmul workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, mat1.options().dtype(at::kByte));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);

    auto launch = [mat1, mat2, scale, groupList, output, workspace, xDesc, wDesc, scaleDesc, groupListDesc, outDesc,
                   workspaceSize, executor, aclStream]() -> int {
        const auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "softfp8_w8a16_grouped_matmul execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglSoftfp8W8a16GroupedMatmul", launch);
    return output;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "softfp8_w8a16_grouped_matmul(Tensor mat1, Tensor mat2, Tensor scale, Tensor groupList, str c=\"bf16\") -> "
        "Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("softfp8_w8a16_grouped_matmul", &softfp8_w8a16_grouped_matmul);
}
