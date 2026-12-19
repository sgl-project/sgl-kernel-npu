#include <cstdint>
#include <limits>

#include <c10/core/DeviceGuard.h>

#include "../dcp_common/aclnn.h"
#include "aclnn_sgl_dcp_sparse_index_remap.h"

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
    if (input.size(0) == 0) {
        return output;
    }
    static const auto query = reinterpret_cast<decltype(&aclnnSglDcpSparseIndexRemapGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglDcpSparseIndexRemapGetWorkspaceSize"));
    static const auto execute = reinterpret_cast<decltype(&aclnnSglDcpSparseIndexRemap)>(
        sgl_cann::op_api_symbol("aclnnSglDcpSparseIndexRemap"));
    dcp::AclnnCall call;
    call.run("aclnnSglDcpSparseIndexRemap", query, execute, call.tensor(input, ACL_INT32), dcp_size, rank, page_size,
             call.tensor(output, ACL_INT32));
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
