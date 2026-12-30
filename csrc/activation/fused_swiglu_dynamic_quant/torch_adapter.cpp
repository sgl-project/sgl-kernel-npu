// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_fused_swiglu_dynamic_quant.h"
#include "op_kernel/fused_swiglu_dynamic_quant_tiling.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

namespace {

aclDataType ToAclHalfOrBf16(at::ScalarType dtype)
{
    if (dtype == at::kBFloat16) {
        return ACL_BF16;
    }
    if (dtype == at::kHalf) {
        return ACL_FLOAT16;
    }
    TORCH_CHECK(false, "x must have dtype bfloat16 or float16, got ", dtype);
}

std::tuple<at::Tensor, at::Tensor> fused_swiglu_dynamic_quant(const at::Tensor &x)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on an NPU");
    TORCH_CHECK(!x.requires_grad(), "x must not require gradients");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dimensions [..., 2 * C], got ", x.dim(), "D");

    const aclDataType xAclDtype = ToAclHalfOrBf16(x.scalar_type());
    const int64_t fullWidth = x.size(-1);
    TORCH_CHECK(fullWidth > 0 && (fullWidth & 1) == 0, "last dimension of x must be positive and even, got ",
                fullWidth);
    const int64_t halfWidth = fullWidth / 2;
    TORCH_CHECK(halfWidth >= static_cast<int64_t>(optiling::SWIGLU_QUANT_MIN_ALIGN) &&
                    halfWidth <= static_cast<int64_t>(optiling::SWIGLU_QUANT_MAX_HALF_WIDTH) &&
                    (halfWidth % static_cast<int64_t>(optiling::SWIGLU_QUANT_MIN_ALIGN)) == 0,
                "output hidden width C = x.size(-1) / 2 must be a multiple of ", optiling::SWIGLU_QUANT_MIN_ALIGN,
                " in [", optiling::SWIGLU_QUANT_MIN_ALIGN, ", ", optiling::SWIGLU_QUANT_MAX_HALF_WIDTH, "], got ",
                halfWidth);

    int64_t rows = 1;
    std::vector<int64_t> qOutSizes;
    std::vector<int64_t> scaleOutSizes;
    qOutSizes.reserve(static_cast<size_t>(x.dim()));
    scaleOutSizes.reserve(static_cast<size_t>(x.dim() - 1));
    for (int64_t d = 0; d < x.dim() - 1; ++d) {
        const int64_t dimSize = x.size(d);
        TORCH_CHECK(dimSize >= 0, "invalid dimension size: ", dimSize);
        if (dimSize == 0) {
            rows = 0;
        } else if (rows > 0) {
            TORCH_CHECK(rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / dimSize,
                        "flattened leading rows exceed supported uint32 range");
            rows *= dimSize;
        }
        qOutSizes.push_back(dimSize);
        scaleOutSizes.push_back(dimSize);
    }
    qOutSizes.push_back(halfWidth);

    const c10::DeviceGuard deviceGuard(x.device());
    at::Tensor yQ = at::empty(qOutSizes, x.options().dtype(at::kChar));
    at::Tensor yScale = at::empty(scaleOutSizes, x.options().dtype(at::kFloat));
    if (rows == 0) {
        return {yQ, yScale};
    }

    at::Tensor x2D = x.view({rows, fullWidth});
    at::Tensor q2D = yQ.view({rows, halfWidth});
    at::Tensor s1D = yScale.view({rows});

    auto xDesc = sgl_cann::tensor_descriptor(x2D, xAclDtype);
    auto qDesc = sgl_cann::tensor_descriptor(q2D, ACL_INT8);
    auto sDesc = sgl_cann::tensor_descriptor(s1D, ACL_FLOAT);

    static auto query = reinterpret_cast<decltype(&aclnnSglFusedSwigluDynamicQuantGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglFusedSwigluDynamicQuantGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglFusedSwigluDynamicQuant)>(
        sgl_cann::op_api_symbol("aclnnSglFusedSwigluDynamicQuant"));

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(xDesc.get(), qDesc.get(), sDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "fused_swiglu_dynamic_quant workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto stream = c10_npu::getCurrentNPUStream();
    x.record_stream(stream);
    at::Tensor workspace;
    if (workspaceSize > 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, x.options().dtype(at::kByte));
    }
    auto aclStream = stream.stream(false);
    auto launch = [x2D, q2D, s1D, workspace, xDesc, qDesc, sDesc, workspaceSize, executor, aclStream]() -> int {
        auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "fused_swiglu_dynamic_quant ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglFusedSwigluDynamicQuant", launch);
    return {yQ, yScale};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("fused_swiglu_dynamic_quant(Tensor x) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("fused_swiglu_dynamic_quant", &fused_swiglu_dynamic_quant);
}
