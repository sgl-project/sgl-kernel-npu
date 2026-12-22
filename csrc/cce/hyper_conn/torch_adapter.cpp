#ifdef SGL_CPP_CCE_HYPER_CONN
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/hyper_conn.h"

namespace {

at::Tensor grouped_gemma_rmsnorm(
    const at::Tensor &x,
    const at::Tensor &weight,
    int64_t group_size,
    double eps)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on NPU");
    TORCH_CHECK(weight.device() == x.device(), "weight must be on same NPU");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16, "BF16 required");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(group_size >= 64 && group_size <= 8192 && group_size % 64 == 0, "group_size must be 64-aligned <= 8192");
    TORCH_CHECK(x.numel() % group_size == 0 && weight.numel() % group_size == 0, "invalid group_size");
    auto out = at::empty_like(x);
    if (x.numel() == 0) {
        return out;
    }
    const c10::DeviceGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    auto status = cce_launch_grouped_gemma_rmsnorm(
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        x.numel() / group_size,
        weight.numel() / group_size,
        static_cast<int>(group_size),
        static_cast<float>(eps),
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE grouped_gemma_rmsnorm launch failed: ", status);
    return out;
}

std::tuple<at::Tensor, at::Tensor> hc_combine(
    const at::Tensor &block,
    const at::Tensor &residual,
    const at::Tensor &normed,
    const at::Tensor &weight,
    int64_t hc,
    int64_t hs,
    const c10::optional<at::Tensor> &norm_weight,
    double norm_eps,
    const c10::optional<at::Tensor> &precomputed_gates)
{
    TORCH_CHECK(residual.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    TORCH_CHECK(hs >= 64 && hs <= 8192 && hs % 64 == 0, "hs must be 64-aligned in [64, 8192]");
    const int64_t rows = residual.size(0);
    auto out = at::empty_like(residual);
    const bool has_norm = norm_weight.has_value() && norm_weight->defined();
    auto out_normed = has_norm ? at::empty_like(residual) : at::Tensor();
    if (rows == 0) {
        return std::make_tuple(out, out_normed);
    }
    const bool has_gates = precomputed_gates.has_value() && precomputed_gates->defined();
    at::Tensor gates_c;
    int gates_is_fp32 = 0;
    if (has_gates) {
        gates_c = precomputed_gates->contiguous();
        gates_is_fp32 = (gates_c.scalar_type() == at::kFloat) ? 1 : 0;
    }
    const c10::DeviceGuard guard(residual.device());
    auto stream = c10_npu::getCurrentNPUStream(residual.get_device());
    auto status = cce_launch_hc_combine(
        block.data_ptr(),
        residual.data_ptr(),
        normed.data_ptr(),
        weight.data_ptr(),
        has_norm ? norm_weight->data_ptr() : nullptr,
        has_gates ? gates_c.data_ptr() : nullptr,
        gates_is_fp32,
        out.data_ptr(),
        has_norm ? out_normed.data_ptr() : nullptr,
        static_cast<int>(rows),
        static_cast<int>(hc),
        static_cast<int>(hs),
        static_cast<float>(norm_eps),
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE hc_combine launch failed: ", status);
    return std::make_tuple(out, out_normed);
}

at::Tensor hc_mix_decode(
    const at::Tensor &x,
    const at::Tensor &down,
    const at::Tensor &up,
    int64_t hc,
    int64_t hs)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    const int64_t rows = x.size(0);
    const int64_t width = hc * hs;
    const int64_t lowrank = down.size(0);
    TORCH_CHECK(rows <= 16, "hc_mix_decode supports rows <= 16");
    TORCH_CHECK(width % 128 == 0 && hs % 32 == 0, "alignment mismatch");
    TORCH_CHECK(lowrank % 64 == 0 && lowrank <= 512, "lowrank must be multiple of 64 up to 512");

    auto out = at::empty({rows, hs}, x.options());
    if (rows == 0) {
        return out;
    }
    // Choose split_k in {2, 4, 1} to saturate live AIV cores (56 on 950PR, 64 on 950DT) in 1 wave
    const int max_cores = static_cast<int>(cce_hyper_conn_aiv_cores());
    const int n_tiles = static_cast<int>(lowrank / 8);
    int split_k = 1;
    if (n_tiles < max_cores) {
        if ((width % (2 * 128) == 0) && n_tiles * 2 >= max_cores) {
            split_k = 2;
        } else if ((width % (4 * 128) == 0) && n_tiles * 4 <= 128) {
            split_k = 4;
        } else if (width % (2 * 128) == 0) {
            split_k = 2;
        }
    }
    auto partial = at::empty({split_k, rows, lowrank}, x.options().dtype(at::kFloat));
    const c10::DeviceGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    auto status = cce_launch_hc_mix_decode(
        x.data_ptr(),
        down.data_ptr(),
        up.data_ptr(),
        partial.data_ptr(),
        out.data_ptr(),
        static_cast<int>(rows),
        static_cast<int>(hc),
        static_cast<int>(hs),
        static_cast<int>(lowrank),
        split_k,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE hc_mix_decode launch failed: ", status);
    return out;
}

at::Tensor hc_silu_scaled(const at::Tensor &low, double inv_hc)
{
    TORCH_CHECK(low.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    auto low_c = low.contiguous();
    auto out = at::empty_like(low_c);
    if (low_c.numel() == 0) {
        return out;
    }
    const c10::DeviceGuard guard(low_c.device());
    auto stream = c10_npu::getCurrentNPUStream(low_c.get_device());
    auto status = cce_launch_hc_silu_scaled(
        low_c.data_ptr(), out.data_ptr(), low_c.numel(), static_cast<float>(inv_hc), stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE hc_silu_scaled launch failed: ", status);
    return out;
}

at::Tensor hc_branch_mix(
    const at::Tensor &x,
    const at::Tensor &gate_logits,
    int64_t hc,
    int64_t hs)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    TORCH_CHECK(hs >= 64 && hs <= 8192 && hs % 64 == 0, "hs must be 64-aligned in [64, 8192]");
    const int64_t rows = x.size(0);
    auto out = at::empty({rows, hs}, x.options());
    if (rows == 0) {
        return out;
    }
    const c10::DeviceGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    auto status = cce_launch_hc_branch_mix(
        x.data_ptr(),
        gate_logits.data_ptr(),
        out.data_ptr(),
        static_cast<int>(rows),
        static_cast<int>(hc),
        static_cast<int>(hs),
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE hc_branch_mix launch failed: ", status);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("grouped_gemma_rmsnorm(Tensor x, Tensor weight, int group_size, float eps) -> Tensor");
    m.def(
        "hc_combine(Tensor block, Tensor residual, Tensor normed, Tensor weight, int hc, int hs, "
        "Tensor? norm_weight=None, float norm_eps=1e-6, Tensor? precomputed_gates=None) -> (Tensor, Tensor)");
    m.def("hc_mix_decode(Tensor x, Tensor down, Tensor up, int hc, int hs) -> Tensor");
    m.def("hc_silu_scaled(Tensor low, float inv_hc) -> Tensor");
    m.def("hc_branch_mix(Tensor x, Tensor gate_logits, int hc, int hs) -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("grouped_gemma_rmsnorm", &grouped_gemma_rmsnorm);
    m.impl("hc_combine", &hc_combine);
    m.impl("hc_mix_decode", &hc_mix_decode);
    m.impl("hc_silu_scaled", &hc_silu_scaled);
    m.impl("hc_branch_mix", &hc_branch_mix);
}
#endif
