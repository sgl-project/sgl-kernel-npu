#ifdef SGL_CPP_CCE_MHC_POST
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/mhc_post.h"

namespace {

at::Tensor mhc_post(const at::Tensor &x, const at::Tensor &residual,
                    const at::Tensor &post, const at::Tensor &comb)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "NPU required");
    for (const auto *t : {&x, &residual, &post, &comb}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "expected contiguous inputs on one NPU");
    }
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) <= 16384 && x.size(1) % 64 == 0 &&
                x.numel() <= INT32_MAX / 4, "expected x [T,H], H a multiple of 64 up to 16384");
    const auto tokens = x.size(0), hidden = x.size(1);
    TORCH_CHECK(residual.sizes() == at::IntArrayRef({tokens, 4, hidden}) &&
                post.sizes() == at::IntArrayRef({tokens, 4}) && comb.sizes() == at::IntArrayRef({tokens, 4, 4}),
                "four streams required for mHC post");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16 &&
                post.scalar_type() == at::kFloat && comb.scalar_type() == at::kFloat,
                "expected BF16 activations and FP32 mixing weights");
    const c10::DeviceGuard guard(x.device());
    auto out = at::empty_like(residual);
    if (tokens) {
        auto status = cce_launch_mhc_post(
            x.data_ptr(), residual.data_ptr(), post.data_ptr(), comb.data_ptr(), out.data_ptr(),
            tokens, hidden, c10_npu::getCurrentNPUStream(x.get_device()).stream());
        TORCH_CHECK(status == ACL_SUCCESS, "CCE mHC post launch failed: ", status);
    }
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("mhc_post(Tensor x, Tensor residual, Tensor post, Tensor comb) -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("mhc_post", &mhc_post);
}
#endif
