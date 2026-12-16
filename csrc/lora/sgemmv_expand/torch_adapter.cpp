// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

#include "sgl_log.h"
#include "sgl_tensor_desc.h"
#include "aclnn_runtime.h"
#include "aclnn_sgl_sgemmv_expand.h"
#include "../common/torch/lora_common_torch.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <limits>

namespace {

at::Tensor sgemmv_expand(at::Tensor x, at::Tensor weight, at::Tensor lora_indices, at::Tensor seq_len,
                         at::Tensor lora_ranks, at::Tensor slice_offsets, at::Tensor y)
{
    SGL_LOG_DEBUG("op[sgemmv_expand] entry: x=%s weight=%s lora_indices=%s seq_len=%s lora_ranks=%s",
                  sglang::npu_kernel::DescribeTensor(x).c_str(),
                  sglang::npu_kernel::DescribeTensor(weight).c_str(),
                  sglang::npu_kernel::DescribeTensor(lora_indices).c_str(),
                  sglang::npu_kernel::DescribeTensor(seq_len).c_str(),
                  sglang::npu_kernel::DescribeTensor(lora_ranks).c_str());
    // Every argument is consumed by the device Kernel through GlobalTensor.
    TORCH_CHECK(y.device().type() == c10::DeviceType::PrivateUse1, "y must be on an NPU");
    TORCH_CHECK(x.device() == y.device(), "x and y must be on the same NPU");
    TORCH_CHECK(weight.device() == y.device(), "weight and y must be on the same NPU");
    TORCH_CHECK(lora_indices.device() == y.device(), "lora_indices and y must be on the same NPU");
    TORCH_CHECK(seq_len.device() == y.device(), "seq_len and y must be on the same NPU");
    TORCH_CHECK(lora_ranks.device() == y.device(), "lora_ranks and y must be on the same NPU");
    TORCH_CHECK(slice_offsets.device() == y.device(), "slice_offsets and y must be on the same NPU");

    const c10::DeviceGuard deviceGuard(y.device());

    // Mirror the legacy HOST_API checks and their order where possible.
    TORCH_CHECK(sglang::npu_kernel::lora::IsLoraWeightDtype(y.scalar_type()), "only support half and bf16");
    TORCH_CHECK(x.dim() == 2, "x should be [batch_size, hidden_in]");
    TORCH_CHECK(weight.dim() == 3 || weight.dim() == 4,
                "weight should be [num_loras, hidden_out, hidden_in] or [num_loras, 1, hidden_out, hidden_in]");
    TORCH_CHECK(y.dim() == 2, "y should be [batch_size, hidden_out]");
    // The legacy handler failed through num_tokens_per_core == 0. Empty outputs can
    // bypass tiling in the ACLNN path, so keep the rejection visible here as well.
    TORCH_CHECK(x.size(0) > 0, "num_tokens_per_core should not be 0");

    // Contract checks required by the Kernel, kept explicit for direct aclnn calls.
    TORCH_CHECK(sglang::npu_kernel::lora::IsLoraActivationDtype(x.scalar_type()), "x must be float32");
    TORCH_CHECK(weight.scalar_type() == y.scalar_type(), "weight and y must have the same dtype");
    TORCH_CHECK(lora_indices.scalar_type() == at::kInt && seq_len.scalar_type() == at::kInt &&
                    lora_ranks.scalar_type() == at::kInt && slice_offsets.scalar_type() == at::kInt,
                "lora_indices, seq_len, lora_ranks and slice_offsets must be int32");
    TORCH_CHECK(lora_indices.dim() == 1 && seq_len.dim() == 1 && lora_ranks.dim() == 1 && slice_offsets.dim() == 1,
                "lora_indices, seq_len, lora_ranks and slice_offsets must be 1D");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && y.is_contiguous() && lora_indices.is_contiguous() &&
                    seq_len.is_contiguous() && lora_ranks.is_contiguous() && slice_offsets.is_contiguous(),
                "all inputs must be contiguous");

    const auto outputDtype = y.scalar_type() == at::kHalf ? ACL_FLOAT16 : ACL_BF16;
    auto xDesc = sgl_cann::tensor_descriptor(x, ACL_FLOAT);
    auto weightDesc = sgl_cann::tensor_descriptor(weight, outputDtype);
    auto loraIndicesDesc = sgl_cann::tensor_descriptor(lora_indices, ACL_INT32);
    auto seqLenDesc = sgl_cann::tensor_descriptor(seq_len, ACL_INT32);
    auto loraRanksDesc = sgl_cann::tensor_descriptor(lora_ranks, ACL_INT32);
    auto sliceOffsetsDesc = sgl_cann::tensor_descriptor(slice_offsets, ACL_INT32);
    // y is a Ref input/output, so the generated API takes it once.
    auto yDesc = sgl_cann::tensor_descriptor(y, outputDtype);

    static auto query = reinterpret_cast<decltype(&aclnnSglSgemmvExpandGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglSgemmvExpandGetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnSglSgemmvExpand)>(sgl_cann::op_api_symbol("aclnnSglSgemmvExpand"));
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(xDesc.get(), weightDesc.get(), loraIndicesDesc.get(), seqLenDesc.get(), loraRanksDesc.get(),
                        sliceOffsetsDesc.get(), yDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "sgemmv_expand workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, y.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    auto aclStream = stream.stream(false);

    auto launch = [x, weight, lora_indices, seq_len, lora_ranks, slice_offsets, y, workspace, xDesc, weightDesc,
                   loraIndicesDesc, seqLenDesc, loraRanksDesc, sliceOffsetsDesc, yDesc, workspaceSize, executor,
                   aclStream]() -> int {
        auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "sgemmv_expand ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglSgemmvExpand", launch);

    // The Ref output is the caller's tensor; no copy-back is needed.
    return y;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "sgemmv_expand(Tensor x, Tensor weight, Tensor lora_indices, Tensor seq_len, Tensor lora_ranks,"
        " Tensor slice_offsets, Tensor(a!) y) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgemmv_expand", &sgemmv_expand);
}
