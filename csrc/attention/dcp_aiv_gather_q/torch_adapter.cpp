#include "../dcp_common/aclnn.h"
#include "aclnn_sgl_dcp_aiv_gather_q.h"
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
namespace {
std::tuple<at::Tensor, at::Tensor> run(const at::Tensor &q, const at::Tensor &rope, const at::Tensor &windows,
                                       const at::Tensor &state, int64_t peers)
{
    TORCH_CHECK(peers > 1 && q.device().type() == c10::DeviceType::PrivateUse1 && q.scalar_type() == at::kBFloat16 &&
                    rope.scalar_type() == at::kBFloat16 && q.device() == rope.device(),
                "Expected BF16 Q on one NPU");
    TORCH_CHECK(q.dim() == 3 && rope.dim() == 3 && q.size(1) > 0 && q.size(2) == 512 && rope.size(0) == q.size(0) &&
                    rope.size(1) == q.size(1) && rope.size(2) == 64,
                "Expected Q [N,H,512] and RoPE [N,H,64]");
    TORCH_CHECK(q.stride(2) == 1 && rope.stride(2) == 1 && !(q.stride(0) % 16) && !(q.stride(1) % 16) &&
                    !(rope.stride(0) % 16) && !(rope.stride(1) % 16) &&
                    !(reinterpret_cast<uintptr_t>(q.data_ptr()) % 32) &&
                    !(reinterpret_cast<uintptr_t>(rope.data_ptr()) % 32),
                "Q rows and addresses must be 32-byte aligned");
    TORCH_CHECK(windows.device() == q.device() && windows.scalar_type() == at::kLong && windows.is_contiguous() &&
                    windows.numel() == 4 + (peers + 3) / 4 * 4 && state.device() == q.device() &&
                    state.scalar_type() == at::kInt && state.is_contiguous() && state.numel() == 128,
                "Invalid DCP AIV window/state tensors");
    const c10::DeviceGuard guard(q.device());
    const int64_t heads = q.size(1);
    const int64_t rows = q.size(0), nt = q.stride(0), nh = q.stride(1), rt = rope.stride(0), rh = rope.stride(1);
    auto nope_out = at::empty({rows, heads * peers, 512}, q.options());
    auto rope_out = at::empty({rows, heads * peers, 64}, rope.options());
    if (!rows) return {nope_out, rope_out};
    // Flat views describe the existing storage span, avoiding implicit ACLNN
    // contiguous copies for packed and head-major Q views.
    auto q_flat = q.as_strided({(rows - 1) * nt + (heads - 1) * nh + 512}, {1});
    auto rope_flat = rope.as_strided({(rows - 1) * rt + (heads - 1) * rh + 64}, {1});
    static const auto query = reinterpret_cast<decltype(&aclnnSglDcpAivGatherQGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglDcpAivGatherQGetWorkspaceSize"));
    static const auto execute =
        reinterpret_cast<decltype(&aclnnSglDcpAivGatherQ)>(sgl_cann::op_api_symbol("aclnnSglDcpAivGatherQ"));
    dcp::AclnnCall call;
    call.run("aclnnSglDcpAivGatherQ", query, execute, call.tensor(q_flat, ACL_BF16), call.tensor(rope_flat, ACL_BF16),
             call.tensor(windows, ACL_INT64), call.tensor(state, ACL_INT32), rows, peers, nt, nh, rt, rh, heads,
             call.tensor(nope_out, ACL_BF16), call.tensor(rope_out, ACL_BF16));
    return {nope_out, rope_out};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "sgl_dcp_aiv_gather_q(Tensor q, Tensor rope, Tensor windows, Tensor(a!) state, int peers) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_dcp_aiv_gather_q", run);
}
