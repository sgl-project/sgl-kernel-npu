#include "aclnn_runtime.h"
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
    auto state_desc = sgl_cann::tensor_descriptor(state, ACL_INT32);
    auto windows_desc = sgl_cann::tensor_descriptor(windows, ACL_INT64);
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    auto group_name = std::make_shared<std::string>(group);
    const auto status = query(state_desc.get(), group_name->data(), rank, peers, capacity, windows_desc.get(),
                              &workspace_size, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "SglDcpAivContext workspace query failed: ", aclGetRecentErrMsg());
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, state.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    state.record_stream(stream);
    windows.record_stream(stream);
    workspace.record_stream(stream);
    auto acl_stream = stream.stream(false);
    auto launch = [state, windows, state_desc, windows_desc, workspace, workspace_size, executor, acl_stream,
                   group_name]() -> int {
        const auto rc = execute(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, acl_stream);
        TORCH_CHECK(rc == ACL_SUCCESS, "SglDcpAivContext launch failed: ", aclGetRecentErrMsg());
        return rc;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglDcpAivContext", launch);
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
