// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_gather_strided_block_table.h"

#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <c10/core/DeviceGuard.h>
#include <cstdint>
#include <limits>
#include <torch/library.h>

namespace {

constexpr uint64_t kUint32Max = std::numeric_limits<uint32_t>::max();

void CheckNpuTensor(const at::Tensor &tensor, const char *name)
{
    TORCH_CHECK(tensor.device().type() == at::DeviceType::PrivateUse1, name, " must be on an NPU device");
}

void CheckSameDevice(const at::Tensor &tensor, const at::Tensor &reference, const char *name)
{
    TORCH_CHECK(tensor.device() == reference.device(), name, " must be on the same device as req_to_token");
}

void CheckFitsUint32(int64_t value, const char *name)
{
    TORCH_CHECK(value >= 0 && static_cast<uint64_t>(value) <= kUint32Max, name, " exceeds uint32 range: ", value);
}

int64_t ComputePageShift(int64_t page_size)
{
    TORCH_CHECK(page_size >= 8 && page_size <= 65536 && (page_size & (page_size - 1)) == 0,
                "page_size must be a power of two in [8, 65536], got ", page_size);
    int64_t shift = 0;
    while ((1LL << shift) < page_size) {
        ++shift;
    }
    return shift;
}

at::Tensor &gather_strided_block_table(const at::Tensor &req_to_token, const at::Tensor &req_pool_indices,
                                       at::Tensor &out_block_tables, int64_t bs, int64_t max_seq_pages,
                                       int64_t page_size, int64_t block_dim)
{
    CheckNpuTensor(req_to_token, "req_to_token");
    CheckNpuTensor(req_pool_indices, "req_pool_indices");
    CheckNpuTensor(out_block_tables, "out_block_tables");
    CheckSameDevice(req_pool_indices, req_to_token, "req_pool_indices");
    CheckSameDevice(out_block_tables, req_to_token, "out_block_tables");

    TORCH_CHECK(req_to_token.is_contiguous(), "req_to_token must be contiguous");
    TORCH_CHECK(req_pool_indices.is_contiguous(), "req_pool_indices must be contiguous");
    TORCH_CHECK(out_block_tables.is_contiguous(), "out_block_tables must be contiguous");

    TORCH_CHECK(req_to_token.dim() == 2, "req_to_token must be 2-D, got ", req_to_token.dim());
    TORCH_CHECK(req_pool_indices.dim() == 1, "req_pool_indices must be 1-D, got ", req_pool_indices.dim());
    TORCH_CHECK(out_block_tables.dim() == 2, "out_block_tables must be 2-D, got ", out_block_tables.dim());

    TORCH_CHECK(req_to_token.scalar_type() == at::kInt, "req_to_token must be int32, got ", req_to_token.scalar_type());
    TORCH_CHECK(req_pool_indices.scalar_type() == at::kInt || req_pool_indices.scalar_type() == at::kLong,
                "req_pool_indices must be int32 or int64, got ", req_pool_indices.scalar_type());
    TORCH_CHECK(out_block_tables.scalar_type() == at::kInt, "out_block_tables must be int32, got ",
                out_block_tables.scalar_type());

    const int64_t maxReqs = req_to_token.size(0);
    const int64_t reqStride = req_to_token.size(1);
    const int64_t numReqIdx = req_pool_indices.size(0);
    const int64_t totalOutRows = out_block_tables.size(0);
    const int64_t outCols = out_block_tables.size(1);

    CheckFitsUint32(maxReqs, "req_to_token.size(0)");
    CheckFitsUint32(reqStride, "req_to_token.size(1)");
    CheckFitsUint32(totalOutRows, "out_block_tables.size(0)");
    CheckFitsUint32(outCols, "out_block_tables.size(1)");
    CheckFitsUint32(bs, "bs");
    CheckFitsUint32(max_seq_pages, "max_seq_pages");
    TORCH_CHECK(block_dim >= 0, "block_dim must be non-negative, got ", block_dim);
    CheckFitsUint32(block_dim, "block_dim");

    const int64_t pageShift = ComputePageShift(page_size);
    TORCH_CHECK(maxReqs > 0 && reqStride > 0, "req_to_token dimensions must be positive, got [", maxReqs, ", ",
                reqStride, "]");
    TORCH_CHECK((reqStride & 7) == 0, "req_to_token.size(1) must be a multiple of 8, got ", reqStride);
    TORCH_CHECK(bs <= totalOutRows, "bs (", bs, ") must not exceed out_block_tables.size(0) (", totalOutRows, ")");
    TORCH_CHECK(bs <= numReqIdx, "bs (", bs, ") must not exceed req_pool_indices.size(0) (", numReqIdx, ")");
    if (bs > 0 && max_seq_pages > 0) {
        TORCH_CHECK(((max_seq_pages - 1) * page_size + 8) <= reqStride, "max_seq_pages=", max_seq_pages,
                    " with page_size=", page_size, " exceeds req_to_token row stride=", reqStride);
    }

    if (totalOutRows == 0 || outCols == 0) {
        return out_block_tables;
    }

    const c10::DeviceGuard deviceGuard(req_to_token.device());
    const auto deviceId = static_cast<uint32_t>(req_to_token.get_device());
    int64_t maxAivCoreNum = 0;
    auto coreStatus = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &maxAivCoreNum);
    if (coreStatus != ACL_SUCCESS || maxAivCoreNum <= 0) {
        coreStatus = aclGetDeviceCapability(deviceId, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &maxAivCoreNum);
    }
    TORCH_CHECK(coreStatus == ACL_SUCCESS && maxAivCoreNum > 0, "failed to get the available AIV core count");
    const int64_t effectiveBlockDim = (block_dim == 0) ? std::min<int64_t>(maxAivCoreNum, totalOutRows) : block_dim;
    TORCH_CHECK(effectiveBlockDim <= maxAivCoreNum, "block_dim must not exceed the available AIV core count ",
                maxAivCoreNum, ", got ", effectiveBlockDim);

    auto stream = c10_npu::getCurrentNPUStream();
    std::array<at::Tensor, 3> tensors = {req_to_token, req_pool_indices, out_block_tables};
    for (auto &t : tensors) {
        t.record_stream(stream);
    }

    const aclDataType idxAclType = (req_pool_indices.scalar_type() == at::kLong) ? ACL_INT64 : ACL_INT32;
    std::array<std::shared_ptr<aclTensor>, 3> descriptors = {
        sgl_cann::tensor_descriptor(req_to_token, ACL_INT32),
        sgl_cann::tensor_descriptor(req_pool_indices, idxAclType),
        sgl_cann::tensor_descriptor(out_block_tables, ACL_INT32),
    };

    static auto query = reinterpret_cast<decltype(&aclnnSglGatherStridedBlockTableGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglGatherStridedBlockTableGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglGatherStridedBlockTable)>(
        sgl_cann::op_api_symbol("aclnnSglGatherStridedBlockTable"));

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = query(descriptors[0].get(), descriptors[1].get(), bs, max_seq_pages, pageShift,
                              effectiveBlockDim, descriptors[2].get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "gather_strided_block_table workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    at::Tensor workspace;
    if (workspaceSize) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, req_to_token.options().dtype(at::kByte));
    }
    auto aclStream = stream.stream(false);
    auto launch = [tensors, descriptors, workspace, workspaceSize, executor, aclStream]() -> int {
        const auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "gather_strided_block_table execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglGatherStridedBlockTable", launch);
    return out_block_tables;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "gather_strided_block_table(Tensor req_to_token, Tensor req_pool_indices, "
        "Tensor(a!) out_block_tables, int bs, int max_seq_pages, int page_size, int block_dim=0) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("gather_strided_block_table", &gather_strided_block_table);
}
