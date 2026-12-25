#include "../dcp_common/aclnn.h"
#include "aclnn_sgl_dcp_aiv_context.h"
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
namespace {
at::Tensor run(const at::Tensor &state, const std::string &group, int64_t rank, int64_t peers, int64_t capacity)
{
    TORCH_CHECK(state.device().type() == c10::DeviceType::PrivateUse1 && state.scalar_type() == at::kInt &&
                    state.is_contiguous() && state.numel() == 128,
                "DCP AIV state must be contiguous int32[128] on NPU");
    TORCH_CHECK(peers > 1 && rank >= 0 && rank < peers && capacity > 0,
                "DCP AIV requires a valid group rank and positive capacity");
    const c10::DeviceGuard guard(state.device());
    auto windows = at::empty({4 + (peers + 3) / 4 * 4}, state.options().dtype(at::kLong));
    static const auto query = reinterpret_cast<decltype(&aclnnSglDcpAivContextGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglDcpAivContextGetWorkspaceSize"));
    static const auto execute =
        reinterpret_cast<decltype(&aclnnSglDcpAivContext)>(sgl_cann::op_api_symbol("aclnnSglDcpAivContext"));
    dcp::AclnnCall call;
    call.group = std::make_shared<std::string>(group);
    call.run("aclnnSglDcpAivContext", query, execute, call.tensor(state, ACL_INT32), call.group->data(), rank, peers,
             capacity, call.tensor(windows, ACL_INT64));
    return windows;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sgl_dcp_aiv_context(Tensor(a!) state, str group, int rank, int peers, int capacity) -> Tensor");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_dcp_aiv_context", run);
}
