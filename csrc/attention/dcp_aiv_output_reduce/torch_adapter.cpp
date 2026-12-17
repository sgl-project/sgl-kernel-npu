#include "aclnn_runtime.h"
#include "aclnn_sgl_dcp_aiv_output_reduce.h"
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
namespace {
at::Tensor run(const at::Tensor &output, const at::Tensor &maxima, const at::Tensor &sums, const at::Tensor &windows,
               const at::Tensor &state, int64_t peers)
{
    TORCH_CHECK(peers > 1 && output.device().type() == c10::DeviceType::PrivateUse1 &&
                    output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.dim() == 3 &&
                    output.size(1) > 0 && output.size(1) % peers == 0 && output.size(2) == 512,
                "Expected contiguous BF16 DCP output [N,H*peers,512]");
    TORCH_CHECK(maxima.device() == output.device() && sums.device() == output.device() &&
                    maxima.scalar_type() == at::kFloat && sums.scalar_type() == at::kFloat && maxima.is_contiguous() &&
                    sums.is_contiguous() && maxima.dim() == 2 && maxima.size(0) == output.size(0) &&
                    maxima.size(1) == output.size(1) && maxima.sizes() == sums.sizes(),
                "Expected contiguous FP32 softmax statistics [N,H*peers]");
    TORCH_CHECK(windows.device() == output.device() && windows.scalar_type() == at::kLong && windows.is_contiguous() &&
                    windows.numel() == 4 + (peers + 3) / 4 * 4 && state.device() == output.device() &&
                    state.scalar_type() == at::kInt && state.is_contiguous() && state.numel() == 128,
                "Invalid DCP AIV window/state tensors");
    const c10::DeviceGuard guard(output.device());
    const int64_t rows = output.size(0);
    auto result = at::empty({rows, output.size(1) / peers, 512}, output.options());
    if (!rows) return result;
    static const auto query = reinterpret_cast<decltype(&aclnnSglDcpAivOutputReduceGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglDcpAivOutputReduceGetWorkspaceSize"));
    static const auto execute =
        reinterpret_cast<decltype(&aclnnSglDcpAivOutputReduce)>(sgl_cann::op_api_symbol("aclnnSglDcpAivOutputReduce"));
    auto output_desc = sgl_cann::tensor_descriptor(output, ACL_BF16);
    auto maxima_desc = sgl_cann::tensor_descriptor(maxima, ACL_FLOAT);
    auto sums_desc = sgl_cann::tensor_descriptor(sums, ACL_FLOAT);
    auto windows_desc = sgl_cann::tensor_descriptor(windows, ACL_INT64);
    auto state_desc = sgl_cann::tensor_descriptor(state, ACL_INT32);
    auto result_desc = sgl_cann::tensor_descriptor(result, ACL_BF16);
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = query(output_desc.get(), maxima_desc.get(), sums_desc.get(), windows_desc.get(),
                              state_desc.get(), rows, peers, result_desc.get(), &workspace_size, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "SglDcpAivOutputReduce workspace query failed: ", aclGetRecentErrMsg());
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, state.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    output.record_stream(stream);
    maxima.record_stream(stream);
    sums.record_stream(stream);
    windows.record_stream(stream);
    state.record_stream(stream);
    result.record_stream(stream);
    workspace.record_stream(stream);
    auto acl_stream = stream.stream(false);
    auto launch = [output, maxima, sums, windows, state, result, output_desc, maxima_desc, sums_desc, windows_desc,
                   state_desc, result_desc, workspace, workspace_size, executor, acl_stream]() -> int {
        const auto rc = execute(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, acl_stream);
        TORCH_CHECK(rc == ACL_SUCCESS, "SglDcpAivOutputReduce launch failed: ", aclGetRecentErrMsg());
        return rc;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglDcpAivOutputReduce", launch);
    return result;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "sgl_dcp_aiv_output_reduce(Tensor output, Tensor maxima, Tensor sums, Tensor windows, Tensor(a!) state, int "
        "peers) -> Tensor");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_dcp_aiv_output_reduce", run);
}
