#ifdef SGL_CPP_CCE_MOE_EPILOGUE
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/moe_epilogue.h"

namespace {

at::Tensor cce_swiglu_bf16(const at::Tensor &input)
{
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "BF16 required");
    TORCH_CHECK(input.dim() >= 1, "input must have >= 1 dim");
    const int64_t last_dim = input.size(-1);
    TORCH_CHECK((last_dim % 128) == 0 && last_dim > 0, "last_dim must be positive multiple of 128");
    const int64_t half_dim = last_dim / 2;
    auto in_c = input.contiguous();
    auto out_sizes = in_c.sizes().vec();
    out_sizes.back() = half_dim;
    auto out = at::empty(out_sizes, in_c.options());
    const int64_t rows = in_c.numel() / last_dim;
    if (rows == 0) {
        return out;
    }
    const c10::DeviceGuard guard(in_c.device());
    auto stream = c10_npu::getCurrentNPUStream(in_c.get_device());
    auto status = cce_launch_swiglu_bf16(
        in_c.data_ptr(), out.data_ptr(), rows, static_cast<int>(half_dim), stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE swiglu_bf16 launch failed: ", status);
    return out;
}

void cce_fused_gate_sigmoid_mul_add_bf16(
    const at::Tensor &hidden_states,
    const at::Tensor &gate_weight,
    const at::Tensor &shared_output,
    at::Tensor &final_hidden_states)
{
    TORCH_CHECK(hidden_states.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    TORCH_CHECK(
        hidden_states.scalar_type() == at::kBFloat16 &&
            gate_weight.scalar_type() == at::kBFloat16 &&
            shared_output.scalar_type() == at::kBFloat16 &&
            final_hidden_states.scalar_type() == at::kBFloat16,
        "BF16 required");
    const int64_t rows = hidden_states.size(0);
    const int64_t hidden_dim = hidden_states.size(1);
    TORCH_CHECK(hidden_dim >= 64 && hidden_dim <= 8192 && (hidden_dim % 64) == 0,
                "hidden_dim must be multiple of 64 in [64, 8192]");
    if (rows == 0) {
        return;
    }
    auto h_c = hidden_states.contiguous();
    auto w_c = gate_weight.reshape({hidden_dim}).contiguous();
    auto s_c = shared_output.contiguous();
    auto r_c = final_hidden_states.is_contiguous() ? final_hidden_states : final_hidden_states.contiguous();
    const c10::DeviceGuard guard(h_c.device());
    auto stream = c10_npu::getCurrentNPUStream(h_c.get_device());
    auto status = cce_launch_fused_gate_sigmoid_mul_add_bf16(
        h_c.data_ptr(), w_c.data_ptr(), s_c.data_ptr(), r_c.data_ptr(),
        rows, static_cast<int>(hidden_dim), stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE fused_gate_sigmoid_mul_add launch failed: ", status);
    if (!final_hidden_states.is_contiguous()) {
        final_hidden_states.copy_(r_c);
    }
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("swiglu_bf16(Tensor input) -> Tensor");
    m.def(
        "fused_gate_sigmoid_mul_add_bf16(Tensor hidden_states, Tensor gate_weight, "
        "Tensor shared_output, Tensor(a!) final_hidden_states) -> ()");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("swiglu_bf16", &cce_swiglu_bf16);
    m.impl("fused_gate_sigmoid_mul_add_bf16", &cce_fused_gate_sigmoid_mul_add_bf16);
}
#endif
