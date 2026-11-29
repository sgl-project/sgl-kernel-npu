// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_fused_gdn_rmsnorm_gated_quant.h"
#include "op_kernel/fused_gdn_rmsnorm_gated_quant_tiling.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

namespace {

aclDataType ToAclHalfOrBf16(at::ScalarType dtype, const char *name)
{
    if (dtype == at::kBFloat16) {
        return ACL_BF16;
    }
    if (dtype == at::kHalf) {
        return ACL_FLOAT16;
    }
    TORCH_CHECK(false, name, " must have dtype bfloat16 or float16, got ", dtype);
}

aclDataType ToAclWeightDtype(at::ScalarType dtype)
{
    if (dtype == at::kBFloat16) {
        return ACL_BF16;
    }
    if (dtype == at::kHalf) {
        return ACL_FLOAT16;
    }
    if (dtype == at::kFloat) {
        return ACL_FLOAT;
    }
    TORCH_CHECK(false, "weight must have dtype bfloat16, float16 or float32, got ", dtype);
}

std::shared_ptr<aclTensor> SpanDescriptor1D(const at::Tensor &tensor, int64_t span, aclDataType dtype)
{
    int64_t stride = 1;
    auto *descriptor = aclCreateTensor(&span, 1, dtype, &stride, 0, ACL_FORMAT_ND, &span, 1, tensor.data_ptr());
    TORCH_CHECK(descriptor, "aclCreateTensor failed: ", aclGetRecentErrMsg());
    return {descriptor, [](aclTensor *value) { aclDestroyTensor(value); }};
}

std::tuple<at::Tensor, at::Tensor> fused_gdn_rmsnorm_gated_quant(const at::Tensor &x, const at::Tensor &z,
                                                                 const at::Tensor &weight, double eps, bool is_sigmoid,
                                                                 double in_scale)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on an NPU");
    TORCH_CHECK(z.device() == x.device() && weight.device() == x.device(),
                "x, z and weight must be on the same NPU device");
    TORCH_CHECK(!x.requires_grad() && !z.requires_grad() && !weight.requires_grad(),
                "inputs must not require gradients");

    const aclDataType xAclDtype = ToAclHalfOrBf16(x.scalar_type(), "x");
    const aclDataType zAclDtype = ToAclHalfOrBf16(z.scalar_type(), "z");
    const aclDataType wAclDtype = ToAclWeightDtype(weight.scalar_type());

    TORCH_CHECK(x.dim() == 3 && z.dim() == 3, "x and z must be 3D [rows, num_heads, head_dim], got ", x.dim(), "D and ",
                z.dim(), "D");
    TORCH_CHECK(x.sizes() == z.sizes(), "x and z must have identical shapes, got ", x.sizes(), " vs ", z.sizes());

    const int64_t rows = x.size(0);
    const int64_t numHeads = x.size(1);
    const int64_t headDim = x.size(2);
    TORCH_CHECK(rows >= 0 && rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "rows out of supported uint32 range: ", rows);
    TORCH_CHECK(headDim == static_cast<int64_t>(optiling::GDN_NORM_HEAD_DIM), "head_dim must be ",
                optiling::GDN_NORM_HEAD_DIM, ", got ", headDim);
    TORCH_CHECK(numHeads >= 2 && numHeads <= static_cast<int64_t>(optiling::GDN_NORM_MAX_HEADS) && (numHeads & 1) == 0,
                "num_heads must be an even integer in [2, ", optiling::GDN_NORM_MAX_HEADS, "], got ", numHeads);

    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == headDim && weight.is_contiguous(),
                "weight must be a contiguous 1D tensor of shape [", headDim, "]");

    TORCH_CHECK(std::isfinite(eps) && eps >= 0.0, "eps must be finite and non-negative, got ", eps);
    TORCH_CHECK(std::isfinite(in_scale), "in_scale must be finite, got ", in_scale);

    const int64_t width = numHeads * headDim;
    TORCH_CHECK(x.stride(1) == headDim && x.stride(2) == 1,
                "x must be contiguous within each [num_heads, head_dim] row");
    TORCH_CHECK(z.stride(1) == headDim && z.stride(2) == 1,
                "z must be contiguous within each [num_heads, head_dim] row");

    const int64_t xRowStride = (rows <= 1) ? width : x.stride(0);
    const int64_t zRowStride = (rows <= 1) ? width : z.stride(0);
    TORCH_CHECK(xRowStride >= width && (xRowStride & 15) == 0 && xRowStride <= std::numeric_limits<uint32_t>::max(),
                "x.stride(0) must be >= ", width, " and divisible by 16, got ", x.stride(0));
    TORCH_CHECK(zRowStride >= width && (zRowStride & 15) == 0 && zRowStride <= std::numeric_limits<uint32_t>::max(),
                "z.stride(0) must be >= ", width, " and divisible by 16, got ", z.stride(0));

    const c10::DeviceGuard deviceGuard(x.device());
    at::Tensor yQ = at::empty({rows, width}, x.options().dtype(at::kChar));
    at::Tensor yScale = at::empty({rows}, x.options().dtype(at::kFloat));
    if (rows == 0) {
        return {yQ, yScale};
    }

    const int64_t xSpan = (rows - 1) * xRowStride + width;
    const int64_t zSpan = (rows - 1) * zRowStride + width;
    auto xDesc = SpanDescriptor1D(x, xSpan, xAclDtype);
    auto zDesc = SpanDescriptor1D(z, zSpan, zAclDtype);
    auto wDesc = sgl_cann::tensor_descriptor(weight, wAclDtype);
    auto qDesc = sgl_cann::tensor_descriptor(yQ, ACL_INT8);
    auto sDesc = sgl_cann::tensor_descriptor(yScale, ACL_FLOAT);

    static auto query = reinterpret_cast<decltype(&aclnnSglFusedGdnRmsnormGatedQuantGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglFusedGdnRmsnormGatedQuantGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglFusedGdnRmsnormGatedQuant)>(
        sgl_cann::op_api_symbol("aclnnSglFusedGdnRmsnormGatedQuant"));

    const float epsF32 = static_cast<float>(eps);
    const float inScaleF32 = static_cast<float>(in_scale);
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(xDesc.get(), zDesc.get(), wDesc.get(), rows, numHeads, xRowStride, zRowStride, is_sigmoid,
                        epsF32, inScaleF32, qDesc.get(), sDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "fused_gdn_rmsnorm_gated_quant workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto stream = c10_npu::getCurrentNPUStream();
    x.record_stream(stream);
    z.record_stream(stream);
    weight.record_stream(stream);
    at::Tensor workspace;
    if (workspaceSize > 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, x.options().dtype(at::kByte));
    }
    auto aclStream = stream.stream(false);
    auto launch = [x, z, weight, yQ, yScale, workspace, xDesc, zDesc, wDesc, qDesc, sDesc, workspaceSize, executor,
                   aclStream]() -> int {
        auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS,
                    "fused_gdn_rmsnorm_gated_quant ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglFusedGdnRmsnormGatedQuant", launch);
    return {yQ, yScale};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "fused_gdn_rmsnorm_gated_quant("
        "Tensor x, Tensor z, Tensor weight, "
        "float eps=1e-6, bool is_sigmoid=False, float in_scale=1.0) "
        "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("fused_gdn_rmsnorm_gated_quant", &fused_gdn_rmsnorm_gated_quant);
}
