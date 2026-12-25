// SPDX-License-Identifier: Apache-2.0
#include "sgl_log.h"
#include "sgl_tensor_desc.h"
#include "aclnn_runtime.h"
#include "aclnn_sgl_grouped_matmul_swiglu_quant.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <array>
#include <limits>
#include <optional>

namespace {
aclDataType weight_scale_dtype(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kFloat: return ACL_FLOAT;
        case at::kHalf: return ACL_FLOAT16;
        case at::kBFloat16: return ACL_BF16;
        default: TORCH_CHECK(false, "W8A8 weight scales must be FP32, FP16 or BF16");
    }
}

std::shared_ptr<aclTensor> nz_weight_descriptor(const at::Tensor &weight, bool w4a8, int64_t n)
{
    const std::array<int64_t, 3> logical{weight.size(0), weight.size(1), n};
    const std::array<int64_t, 3> strides{logical[1] * n, n, 1};
    auto storage = at_npu::native::get_npu_storage_sizes(weight);
    TORCH_CHECK(storage.size() == 5, "GMM requires five-dimensional NZ weight storage");
    if (w4a8) {
        // torch_npu's NZ storage was created from packed INT8 bytes.
        // ACLNN describes the same storage in INT4 elements.
        storage.back() *= 2;
    }
    TORCH_CHECK(storage[1] * storage[4] == n, "GMM NZ weight storage must match the output width");
    auto *desc = aclCreateTensor(logical.data(), logical.size(), w4a8 ? ACL_INT4 : ACL_INT8, strides.data(), 0,
                                 ACL_FORMAT_FRACTAL_NZ, storage.data(), storage.size(), weight.data_ptr());
    TORCH_CHECK(desc, "GMM NZ weight descriptor creation failed: ", aclGetRecentErrMsg());
    return {desc, [](aclTensor *value) { aclDestroyTensor(value); }};
}

std::tuple<at::Tensor, at::Tensor> grouped_matmul_swiglu_quant(
    const at::Tensor &x, const at::Tensor &weight, const at::Tensor &weightScale, const at::Tensor &xScale,
    const at::Tensor &groupList, double limit, const std::optional<at::Tensor> &assistance)
{
    SGL_LOG_DEBUG("op[grouped_matmul_swiglu_quant] entry: x=%s weight=%s weightScale=%s xScale=%s groupList=%s",
                  sglang::npu_kernel::DescribeTensor(x).c_str(),
                  sglang::npu_kernel::DescribeTensor(weight).c_str(),
                  sglang::npu_kernel::DescribeTensor(weightScale).c_str(),
                  sglang::npu_kernel::DescribeTensor(xScale).c_str(),
                  sglang::npu_kernel::DescribeTensor(groupList).c_str());
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "GMM inputs must be on NPU");
    for (const auto &tensor : {weight, weightScale, xScale, groupList}) {
        TORCH_CHECK(tensor.device() == x.device(), "GMM inputs must share a device");
    }
    const bool w4a8 = weight.scalar_type() == at::kInt;
    TORCH_CHECK(x.scalar_type() == at::kChar && (w4a8 || weight.scalar_type() == at::kChar),
                "GMM requires INT8 activations and INT8 or packed INT4 weights");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 3 &&
                    at_npu::native::get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ,
                "GMM requires [R, K] activations and rank-three NZ weights");
    const auto rows = x.size(0);
    const auto k = x.size(1);
    const auto experts = weight.size(0);
    const auto n = weight.size(2) * (w4a8 ? 8 : 1);
    const auto n_alignment = w4a8 ? 64 : 32;
    TORCH_CHECK(k > 0 && k < (w4a8 ? 20000 : 65536) && k == weight.size(1) && n > 0 && n <= 10240 &&
                    n % n_alignment == 0, "Unsupported GMM dimensions: N must be a multiple of ", n_alignment);
    TORCH_CHECK(xScale.scalar_type() == at::kFloat && xScale.dim() == 1 && xScale.size(0) == rows,
                "GMM activation scales must be FP32 [R]");
    TORCH_CHECK(groupList.scalar_type() == at::kLong && groupList.dim() == 1 && groupList.size(0) <= experts,
                "GMM group_list must contain one INT64 cumulative end per participating expert");
    TORCH_CHECK(weightScale.dim() == 2 || (w4a8 && weightScale.dim() == 3),
                "GMM weight scales must be per channel or, for W4A8, per group");
    TORCH_CHECK(weightScale.size(0) == experts && weightScale.size(-1) == n,
                "GMM weight scales must match the expert count and output width");
    if (w4a8) {
        TORCH_CHECK(assistance && assistance->device() == x.device() && assistance->scalar_type() == at::kFloat &&
                        assistance->dim() == 2 && assistance->size(0) == experts && assistance->size(1) == n,
                    "W4A8 requires an FP32 [E, N] assistance matrix on the input device");
        TORCH_CHECK(weightScale.scalar_type() == at::kLong, "W4A8 requires UINT64 scale bits in an INT64 tensor");
        if (weightScale.dim() == 3) {
            const auto groups = weightScale.size(1);
            TORCH_CHECK(groups > 0 && k % groups == 0, "W4A8 scale groups must divide K");
        }
    } else {
        TORCH_CHECK(!assistance, "W8A8 does not use an assistance matrix");
    }

    const c10::DeviceGuard guard(x.device());
    auto output = at::empty({rows, n / 2}, x.options());
    auto scale = at::empty({rows}, x.options().dtype(at::kFloat));
    if (rows == 0 || groupList.numel() == 0) {
        return {output, scale};
    }
    const auto inputs = std::array{ x.contiguous(), weight, weightScale.contiguous(), xScale.contiguous(),
                                   assistance ? assistance->contiguous() : at::Tensor{}, groupList.contiguous(),
                                   output, scale };
    const auto descriptors = std::array{
        sgl_cann::tensor_descriptor(inputs[0], ACL_INT8),
        nz_weight_descriptor(inputs[1], w4a8, n),
        sgl_cann::tensor_descriptor(inputs[2], w4a8 ? ACL_UINT64 : weight_scale_dtype(weightScale.scalar_type())),
        sgl_cann::tensor_descriptor(inputs[3], ACL_FLOAT),
        assistance ? sgl_cann::tensor_descriptor(inputs[4], ACL_FLOAT) : std::shared_ptr<aclTensor>{},
        sgl_cann::tensor_descriptor(inputs[5], ACL_INT64),
        sgl_cann::tensor_descriptor(inputs[6], ACL_INT8),
        sgl_cann::tensor_descriptor(inputs[7], ACL_FLOAT),
    };

    static const auto query = reinterpret_cast<decltype(&aclnnSglGroupedMatmulSwigluQuantGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglGroupedMatmulSwigluQuantGetWorkspaceSize"));
    static const auto execute = reinterpret_cast<decltype(&aclnnSglGroupedMatmulSwigluQuant)>(
        sgl_cann::op_api_symbol("aclnnSglGroupedMatmulSwigluQuant"));
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = query(descriptors[0].get(), descriptors[1].get(), descriptors[2].get(), descriptors[3].get(),
                              descriptors[4].get(), descriptors[5].get(), limit, descriptors[6].get(),
                              descriptors[7].get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "GMM workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "GMM workspace exceeds the Tensor allocation limit");
    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, x.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [inputs, descriptors, workspace, workspaceSize, executor, stream]() -> int {
        const auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, stream);
        TORCH_CHECK(result == ACL_SUCCESS, "GMM execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglGroupedMatmulSwigluQuant", launch);
    return {output, scale};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("grouped_matmul_swiglu_quant(Tensor x, Tensor weight, Tensor weight_scale, Tensor x_scale, "
          "Tensor group_list, float swiglu_limit, Tensor? weight_assist_matrix=None) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("grouped_matmul_swiglu_quant", &grouped_matmul_swiglu_quant);
}
