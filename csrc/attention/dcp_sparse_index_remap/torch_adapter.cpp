#include <algorithm>
#include <cstdint>
#include <limits>

#include <c10/core/DeviceGuard.h>

#ifndef SGL_KERNEL_ENABLE_A3_ONLY_OPS
#include "aclnn_runtime.h"
#include "aclnn_sgl_dcp_sparse_index_remap.h"
#else
#include "aclrtlaunch_sgl_dcp_sparse_index_remap.h"
#include "torch_helper.h"
#endif

#include <torch/library.h>

namespace {
at::Tensor dcp_sparse_index_remap(const at::Tensor &input, int64_t dcp_size, int64_t rank, int64_t page_size)
{
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 && input.scalar_type() == at::kInt,
                "DSA DCP remap requires int32 NPU indices");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == 2048 && input.is_contiguous(),
                "DSA DCP remap requires contiguous [rows, 2048] indices");
    TORCH_CHECK(dcp_size > 0 && dcp_size <= std::numeric_limits<int32_t>::max() && rank >= 0 && rank < dcp_size,
                "DSA DCP remap requires a valid DCP rank");
    TORCH_CHECK(page_size > 0 && page_size <= 65536 && !(page_size & (page_size - 1)),
                "DSA DCP remap requires a power-of-two page size");
    TORCH_CHECK(input.numel() <= std::numeric_limits<uint32_t>::max(),
                "DSA DCP remap input exceeds the kernel index range");
    const c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    const uint32_t rows = input.size(0);
    if (rows == 0) {
        return output;
    }
#ifndef SGL_KERNEL_ENABLE_A3_ONLY_OPS
    static const auto query = reinterpret_cast<decltype(&aclnnSglDcpSparseIndexRemapGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglDcpSparseIndexRemapGetWorkspaceSize"));
    static const auto execute = reinterpret_cast<decltype(&aclnnSglDcpSparseIndexRemap)>(
        sgl_cann::op_api_symbol("aclnnSglDcpSparseIndexRemap"));
    auto input_desc = sgl_cann::tensor_descriptor(input, ACL_INT32);
    auto output_desc = sgl_cann::tensor_descriptor(output, ACL_INT32);
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        query(input_desc.get(), dcp_size, rank, page_size, output_desc.get(), &workspace_size, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "aclnnSglDcpSparseIndexRemap workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspace_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, input.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    input.record_stream(stream);
    output.record_stream(stream);
    workspace.record_stream(stream);
    auto acl_stream = stream.stream(false);
    // Retain descriptors and tensors until the queued host launch has run.
    auto launch = [input, output, input_desc, output_desc, workspace, workspace_size, executor, acl_stream]() -> int {
        const auto result =
            execute(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, acl_stream);
        TORCH_CHECK(result == ACL_SUCCESS, "aclnnSglDcpSparseIndexRemap execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglDcpSparseIndexRemap", launch);
#else
    const uint32_t blocks = std::min(rows, 32U);
    const int32_t page_shift = __builtin_ctzll(static_cast<uint64_t>(page_size));
    const int32_t group_size = static_cast<int32_t>(dcp_size);
    const int32_t dcp_rank = rank;
    EXEC_KERNEL_CMD(sgl_dcp_sparse_index_remap, blocks, input, output, rows, page_shift, group_size, dcp_rank);
#endif
    return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sgl_dcp_sparse_index_remap(Tensor indices, int dcp_size, int dcp_rank, int page_size) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_dcp_sparse_index_remap", dcp_sparse_index_remap);
}
