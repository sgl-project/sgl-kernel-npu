#include "aclnn_runtime.h"
#include "aclnn_sgl_longcat_restore_windows.h"

#include <array>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

namespace {
at::Tensor RestoreWindows(const at::Tensor &indices, const at::Tensor &scores, const at::Tensor &visible)
{
    TORCH_CHECK(indices.device().type() == c10::DeviceType::PrivateUse1 && scores.device() == indices.device() &&
                    visible.device() == indices.device(),
                "expected all inputs on the same NPU");
    TORCH_CHECK(
        indices.dim() == 3 && indices.size(1) == 1 && indices.size(2) == 1024 && scores.sizes() == indices.sizes(),
        "expected indices and scores of shape [rows, 1, 1024]");
    TORCH_CHECK(visible.dim() == 1 && visible.size(0) == indices.size(0), "expected visible of shape [rows]");
    TORCH_CHECK(
        indices.scalar_type() == at::kInt && scores.scalar_type() == at::kFloat && visible.scalar_type() == at::kInt,
        "expected int32 indices, float32 scores and int32 visible");
    TORCH_CHECK(indices.is_contiguous() && scores.is_contiguous() && visible.is_contiguous(),
                "expected contiguous tensors");
    TORCH_CHECK(indices.size(0) <= UINT32_MAX / 2048, "too many window rows");
    const c10::DeviceGuard guard(indices.device());
    auto output = at::empty({indices.size(0), 2048}, indices.options());
    if (!indices.size(0)) {
        return output;
    }

    static auto prepare = reinterpret_cast<decltype(&aclnnSglLongcatRestoreWindowsGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglLongcatRestoreWindowsGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglLongcatRestoreWindows)>(
        sgl_cann::op_api_symbol("aclnnSglLongcatRestoreWindows"));
    std::array<at::Tensor, 4> tensors = {indices, scores, visible, output};
    std::array<std::shared_ptr<aclTensor>, 4> desc;
    for (size_t i = 0; i < tensors.size(); ++i) {
        desc[i] = sgl_cann::tensor_descriptor(tensors[i], i == 1 ? ACL_FLOAT : ACL_INT32);
    }
    uint64_t size = 0;
    aclOpExecutor *executor = nullptr;
    auto status = prepare(desc[0].get(), desc[1].get(), desc[2].get(), desc[3].get(), &size, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "LongCat window workspace query failed: ", aclGetRecentErrMsg());
    auto workspace = at::empty({static_cast<int64_t>(size)}, output.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [tensors, desc, workspace, size, executor, stream]() -> int {
        auto result = execute(size ? workspace.data_ptr() : nullptr, size, executor, stream);
        TORCH_CHECK(result == ACL_SUCCESS, "LongCat window restoration failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglLongcatRestoreWindows", launch);
    return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("longcat_restore_windows(Tensor indices, Tensor scores, Tensor visible) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("longcat_restore_windows", &RestoreWindows);
}
