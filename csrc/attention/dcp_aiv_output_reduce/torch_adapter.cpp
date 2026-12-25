#include "../dcp_common/aclnn.h"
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
    dcp::AclnnCall call;
    call.run("aclnnSglDcpAivOutputReduce", query, execute, call.tensor(output, ACL_BF16),
             call.tensor(maxima, ACL_FLOAT), call.tensor(sums, ACL_FLOAT), call.tensor(windows, ACL_INT64),
             call.tensor(state, ACL_INT32), rows, peers, call.tensor(result, ACL_BF16));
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
