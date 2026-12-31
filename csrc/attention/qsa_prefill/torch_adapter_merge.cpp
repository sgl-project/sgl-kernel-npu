// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#include "aclnn_runtime.h"
#include "aclnn_sgl_qsa_prefill_merge.h"
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <limits>
#include <vector>

namespace {

std::shared_ptr<aclTensor> flat_int32_descriptor(const at::Tensor &tensor, int64_t span)
{
    int64_t stride = 1;
    auto *descriptor = aclCreateTensor(&span, 1, ACL_INT32, &stride, 0, ACL_FORMAT_ND, &span, 1, tensor.data_ptr());
    TORCH_CHECK(descriptor, "aclCreateTensor failed: ", aclGetRecentErrMsg());
    return {descriptor, [](aclTensor *value) { aclDestroyTensor(value); }};
}

at::Tensor qsa_prefill_merge(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &table,
                             const at::Tensor &req, const at::Tensor &baseOut, const at::Tensor &lse, int64_t length,
                             int64_t base, double scale)
{
    const c10::DeviceGuard guard(q.device());
    for (const auto *t : {&q, &k, &v, &req, &baseOut, &lse}) {
        TORCH_CHECK(t->is_contiguous() && t->device() == q.device(), "expected contiguous tensors on one NPU");
    }
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                    v.scalar_type() == at::kBFloat16 && req.scalar_type() == at::kLong &&
                    baseOut.scalar_type() == at::kFloat && lse.scalar_type() == at::kFloat &&
                    table.scalar_type() == at::kInt && table.dim() == 2 && table.size(0) > 0 && table.stride(1) == 1 &&
                    table.device() == q.device() && length > 0 && length <= table.size(1),
                "invalid QSA merge inputs");
    auto out = at::empty_like(q);
    // Describe request_table as a flat contiguous span so ACLNN preserves its
    // padded row stride without inserting a ViewCopy.
    const int64_t tableStride = table.stride(0);
    const int64_t tableSpan = (table.size(0) - 1) * tableStride + table.size(1);
    static auto queryWorkspace = reinterpret_cast<decltype(&aclnnSglQsaPrefillMergeGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglQsaPrefillMergeGetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnSglQsaPrefillMerge)>(sgl_cann::op_api_symbol("aclnnSglQsaPrefillMerge"));

    auto qDesc = sgl_cann::tensor_descriptor(q, ACL_BF16);
    auto kDesc = sgl_cann::tensor_descriptor(k, ACL_BF16);
    auto vDesc = sgl_cann::tensor_descriptor(v, ACL_BF16);
    auto tableDesc = flat_int32_descriptor(table, tableSpan);
    auto reqDesc = sgl_cann::tensor_descriptor(req, ACL_INT64);
    auto baseDesc = sgl_cann::tensor_descriptor(baseOut, ACL_FLOAT);
    auto lseDesc = sgl_cann::tensor_descriptor(lse, ACL_FLOAT);
    auto outDesc = sgl_cann::tensor_descriptor(out, ACL_BF16);
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        queryWorkspace(qDesc.get(), kDesc.get(), vDesc.get(), tableDesc.get(), reqDesc.get(), baseDesc.get(),
                       lseDesc.get(), tableStride, length, base, scale, outDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "qsa_prefill_merge workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");
    auto workspace = at::empty({static_cast<int64_t>(workspaceSize)}, q.options().dtype(at::kByte));

    auto stream = c10_npu::getCurrentNPUStream();
    std::vector<at::Tensor> tensors{q, k, v, table, req, baseOut, lse, out, workspace};
    std::vector<std::shared_ptr<aclTensor>> descriptors{qDesc,   kDesc,    vDesc,   tableDesc,
                                                        reqDesc, baseDesc, lseDesc, outDesc};
    auto aclStream = stream.stream(false);
    auto launch = [tensors, descriptors, workspace, workspaceSize, executor, aclStream]() -> int {
        const auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "qsa_prefill_merge ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglQsaPrefillMerge", launch);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "qsa_prefill_merge(Tensor q, Tensor k, Tensor v, Tensor table, Tensor request_row, Tensor base_out, Tensor "
        "lse, int length, int base, float scale) -> Tensor");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("qsa_prefill_merge", &qsa_prefill_merge);
}
