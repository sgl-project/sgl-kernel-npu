// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_fused_attn_gate_dynamic_quant.h"
#include "op_kernel/fused_attn_gate_dynamic_quant_tiling.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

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

std::shared_ptr<aclTensor> SpanDescriptor1D(const at::Tensor &tensor, int64_t span, aclDataType dtype)
{
    int64_t stride = 1;
    auto *descriptor = aclCreateTensor(&span, 1, dtype, &stride, 0, ACL_FORMAT_ND, &span, 1, tensor.data_ptr());
    TORCH_CHECK(descriptor, "aclCreateTensor failed: ", aclGetRecentErrMsg());
    return {descriptor, [](aclTensor *value) { aclDestroyTensor(value); }};
}

std::tuple<at::Tensor, at::Tensor> fused_attn_gate_dynamic_quant(const at::Tensor &attn_out, const at::Tensor &gate)
{
    TORCH_CHECK(attn_out.device().type() == c10::DeviceType::PrivateUse1, "attn_out must be on an NPU");
    TORCH_CHECK(gate.device() == attn_out.device(), "attn_out and gate must be on the same NPU device");
    TORCH_CHECK(!attn_out.requires_grad() && !gate.requires_grad(), "inputs must not require gradients");
    TORCH_CHECK(attn_out.is_contiguous(), "attn_out must be contiguous");

    const aclDataType attnAclDtype = ToAclHalfOrBf16(attn_out.scalar_type(), "attn_out");
    const aclDataType gateAclDtype = ToAclHalfOrBf16(gate.scalar_type(), "gate");

    TORCH_CHECK(attn_out.dim() == 2 || attn_out.dim() == 3,
                "attn_out must be 2D [rows, width] or 3D [rows, num_heads, head_dim], got ", attn_out.dim(), "D");
    TORCH_CHECK(gate.dim() == 2 || gate.dim() == 3,
                "gate must be 2D [rows, width] or 3D [rows, num_heads, head_dim], got ", gate.dim(), "D");

    const int64_t rows = attn_out.size(0);
    TORCH_CHECK(rows >= 0 && rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "rows out of supported uint32 range: ", rows);
    TORCH_CHECK(gate.size(0) == rows, "attn_out and gate must share leading row count, got ", rows, " vs ",
                gate.size(0));

    const int64_t width = (attn_out.dim() == 2) ? attn_out.size(1) : (attn_out.size(1) * attn_out.size(2));
    TORCH_CHECK(width > 0 && width <= static_cast<int64_t>(optiling::ATTN_GATE_MAX_WIDTH) && (width & 31) == 0,
                "flattened row width must be a positive multiple of 32 up to ", optiling::ATTN_GATE_MAX_WIDTH, ", got ",
                width);

    int64_t numHeads = 1;
    int64_t headDim = width;
    int64_t gateRowStride = width;
    int64_t gateHeadStride = width;

    if (gate.dim() == 2) {
        TORCH_CHECK(gate.size(1) == width, "2D gate width ", gate.size(1), " must match attn_out width ", width);
        TORCH_CHECK(gate.stride(1) == 1, "2D gate must have unit stride on dim 1, got ", gate.stride(1));
        gateRowStride = (rows <= 1) ? width : gate.stride(0);
        TORCH_CHECK(gateRowStride >= width && (gateRowStride & 15) == 0 &&
                        gateRowStride <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                    "2D gate.stride(0) must be >= ", width, " and divisible by 16, got ", gate.stride(0));
    } else {
        numHeads = gate.size(1);
        headDim = gate.size(2);
        TORCH_CHECK(numHeads > 0 && numHeads <= static_cast<int64_t>(std::numeric_limits<uint16_t>::max()) &&
                        headDim > 0 && numHeads * headDim == width,
                    "3D gate shape ", gate.sizes(), " does not match flattened width ", width);
        if (attn_out.dim() == 3) {
            TORCH_CHECK(attn_out.size(1) == numHeads && attn_out.size(2) == headDim,
                        "3D attn_out and 3D gate shapes must match, got ", attn_out.sizes(), " vs ", gate.sizes());
        }
        TORCH_CHECK((headDim & 15) == 0, "3D gate head_dim must be divisible by 16, got ", headDim);
        TORCH_CHECK(gate.stride(2) == 1, "3D gate must have unit stride on dim 2, got ", gate.stride(2));
        gateHeadStride = (numHeads <= 1) ? headDim : gate.stride(1);
        TORCH_CHECK(gateHeadStride >= headDim && (gateHeadStride & 15) == 0 &&
                        ((gateHeadStride - headDim) >> 4) <= static_cast<int64_t>(std::numeric_limits<uint16_t>::max()),
                    "3D gate.stride(1) must be >= ", headDim, ", divisible by 16, and fit 16-bit DMA stride, got ",
                    gate.stride(1));
        const int64_t rowIntraSpan = (numHeads - 1) * gateHeadStride + headDim;
        gateRowStride = (rows <= 1) ? rowIntraSpan : gate.stride(0);
        TORCH_CHECK(gateRowStride >= rowIntraSpan && (gateRowStride & 15) == 0 &&
                        gateRowStride <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                    "3D gate.stride(0) must be >= ", rowIntraSpan, " and divisible by 16, got ", gate.stride(0));
    }

    const c10::DeviceGuard deviceGuard(attn_out.device());
    at::Tensor yQ = at::empty({rows, width}, attn_out.options().dtype(at::kChar));
    at::Tensor yScale = at::empty({rows}, attn_out.options().dtype(at::kFloat));
    if (rows == 0) {
        return {yQ, yScale};
    }

    at::Tensor attn2D = attn_out.view({rows, width});
    const int64_t gateSpan = (rows - 1) * gateRowStride + (numHeads - 1) * gateHeadStride + headDim;
    auto attnDesc = sgl_cann::tensor_descriptor(attn2D, attnAclDtype);
    auto gateDesc = SpanDescriptor1D(gate, gateSpan, gateAclDtype);
    auto qDesc = sgl_cann::tensor_descriptor(yQ, ACL_INT8);
    auto sDesc = sgl_cann::tensor_descriptor(yScale, ACL_FLOAT);

    static auto query = reinterpret_cast<decltype(&aclnnSglFusedAttnGateDynamicQuantGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglFusedAttnGateDynamicQuantGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglFusedAttnGateDynamicQuant)>(
        sgl_cann::op_api_symbol("aclnnSglFusedAttnGateDynamicQuant"));

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(attnDesc.get(), gateDesc.get(), rows, numHeads, headDim, gateRowStride, gateHeadStride,
                        qDesc.get(), sDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "fused_attn_gate_dynamic_quant workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto stream = c10_npu::getCurrentNPUStream();
    attn_out.record_stream(stream);
    gate.record_stream(stream);
    at::Tensor workspace;
    if (workspaceSize > 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, attn_out.options().dtype(at::kByte));
    }
    auto aclStream = stream.stream(false);
    auto launch = [attn2D, gate, yQ, yScale, workspace, attnDesc, gateDesc, qDesc, sDesc, workspaceSize, executor,
                   aclStream]() -> int {
        auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS,
                    "fused_attn_gate_dynamic_quant ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglFusedAttnGateDynamicQuant", launch);
    return {yQ, yScale};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("fused_attn_gate_dynamic_quant(Tensor attn_out, Tensor gate) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("fused_attn_gate_dynamic_quant", &fused_attn_gate_dynamic_quant);
}
