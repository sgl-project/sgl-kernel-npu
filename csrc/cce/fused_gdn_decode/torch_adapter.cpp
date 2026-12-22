#ifdef SGL_CPP_CCE_FUSED_GDN_DECODE
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/fused_gdn_decode.h"

namespace {

at::Tensor fused_gdn_decode_rmsnorm(
    const at::Tensor &qkvz,
    const at::Tensor &ba,
    const at::Tensor &conv_weights_t,
    at::Tensor &conv_states,
    at::Tensor &ssm_states,
    const at::Tensor &cache_indices,
    const at::Tensor &a_log,
    const at::Tensor &dt_bias,
    const c10::optional<at::Tensor> &norm_weight,
    int64_t nk,
    int64_t nv,
    double scale,
    double norm_eps,
    bool gate_is_sigmoid,
    const c10::optional<at::Tensor> &conv_bias)
{
    TORCH_CHECK(qkvz.device().type() == c10::DeviceType::PrivateUse1, "qkvz must be on NPU");
    TORCH_CHECK(qkvz.scalar_type() == at::kBFloat16, "qkvz must be BF16");
    TORCH_CHECK(ba.scalar_type() == at::kBFloat16, "ba must be BF16");
    TORCH_CHECK(conv_weights_t.scalar_type() == at::kBFloat16, "conv_weights_t must be BF16");
    TORCH_CHECK(conv_states.scalar_type() == at::kBFloat16, "conv_states must be BF16");
    TORCH_CHECK(
        ssm_states.scalar_type() == at::kBFloat16 || ssm_states.scalar_type() == at::kFloat,
        "ssm_states must be BF16 or FP32");
    TORCH_CHECK(
        cache_indices.scalar_type() == at::kInt || cache_indices.scalar_type() == at::kLong,
        "cache_indices must be int32 or int64");
    TORCH_CHECK(nk > 0 && nv > 0 && (nv % nk) == 0, "nv must be a positive multiple of nk");

    const int64_t batch = qkvz.size(0);
    const int64_t qkv_dim = (2 * nk + nv) * 128;
    const int64_t qkvz_dim = qkv_dim + nv * 128;
    TORCH_CHECK(qkvz.is_contiguous() && qkvz.dim() == 2 && qkvz.size(1) == qkvz_dim, "invalid qkvz");
    TORCH_CHECK(ba.is_contiguous() && ba.dim() == 2 && ba.size(0) == batch && ba.size(1) == 2 * nv, "invalid ba");
    TORCH_CHECK(
        conv_weights_t.is_contiguous() && conv_weights_t.dim() == 2 &&
            conv_weights_t.size(0) == 4 && conv_weights_t.size(1) == qkv_dim,
        "invalid conv_weights_t");
    TORCH_CHECK(
        conv_states.is_contiguous() && conv_states.dim() == 3 &&
            conv_states.size(1) >= 3 && conv_states.size(2) == qkv_dim,
        "invalid conv_states");
    TORCH_CHECK(
        ssm_states.is_contiguous() && ssm_states.dim() == 4 &&
            ssm_states.size(1) == nv && ssm_states.size(2) == 128 && ssm_states.size(3) == 128,
        "invalid ssm_states");

    auto out = at::empty({batch, nv * 128}, qkvz.options());
    if (batch == 0) {
        return out;
    }

    auto idx_c = cache_indices.contiguous();
    auto alog_c = a_log.contiguous();
    auto dt_c = dt_bias.contiguous();

    const bool has_bias = conv_bias.has_value() && conv_bias->defined() && conv_bias->numel() > 0;
    at::Tensor bias_c;
    int bias_is_fp32 = 0;
    if (has_bias) {
        bias_c = conv_bias->contiguous();
        TORCH_CHECK(
            bias_c.scalar_type() == at::kBFloat16 || bias_c.scalar_type() == at::kFloat,
            "conv_bias must be BF16 or FP32");
        bias_is_fp32 = (bias_c.scalar_type() == at::kFloat) ? 1 : 0;
    }

    const bool has_norm = norm_weight.has_value() && norm_weight->defined() && norm_weight->numel() > 0;
    at::Tensor nw_c;
    int nw_is_fp32 = 0;
    int nw_per_head = 0;
    if (has_norm) {
        nw_c = norm_weight->contiguous();
        TORCH_CHECK(
            nw_c.scalar_type() == at::kBFloat16 || nw_c.scalar_type() == at::kFloat,
            "norm_weight must be BF16 or FP32");
        TORCH_CHECK(
            nw_c.numel() == 128 || nw_c.numel() == nv * 128,
            "norm_weight must have 128 or nv * 128 elements");
        nw_is_fp32 = (nw_c.scalar_type() == at::kFloat) ? 1 : 0;
        nw_per_head = (nw_c.numel() == nv * 128) ? 1 : 0;
    }

    const c10::DeviceGuard guard(qkvz.device());
    auto stream = c10_npu::getCurrentNPUStream(qkvz.get_device());
    auto status = cce_launch_fused_gdn_decode_rmsnorm(
        qkvz.data_ptr(),
        ba.data_ptr(),
        conv_weights_t.data_ptr(),
        has_bias ? bias_c.data_ptr() : nullptr,
        bias_is_fp32,
        conv_states.data_ptr(),
        ssm_states.data_ptr(),
        ssm_states.scalar_type() == at::kFloat ? 1 : 0,
        idx_c.data_ptr(),
        idx_c.scalar_type() == at::kLong ? 1 : 0,
        alog_c.data_ptr(),
        alog_c.scalar_type() == at::kBFloat16 ? 1 : 0,
        dt_c.data_ptr(),
        dt_c.scalar_type() == at::kBFloat16 ? 1 : 0,
        has_norm ? nw_c.data_ptr() : nullptr,
        nw_is_fp32,
        nw_per_head,
        gate_is_sigmoid ? 1 : 0,
        out.data_ptr(),
        static_cast<int>(batch),
        static_cast<int>(nk),
        static_cast<int>(nv),
        static_cast<int>(conv_states.size(1)),
        static_cast<float>(scale),
        static_cast<float>(norm_eps),
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE fused_gdn_decode_rmsnorm launch failed: ", status);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "fused_gdn_decode_rmsnorm(Tensor qkvz, Tensor ba, Tensor conv_weights_t, "
        "Tensor(a!) conv_states, Tensor(b!) ssm_states, Tensor cache_indices, "
        "Tensor a_log, Tensor dt_bias, Tensor? norm_weight, int nk, int nv, "
        "float scale, float norm_eps, bool gate_is_sigmoid=False, Tensor? conv_bias=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("fused_gdn_decode_rmsnorm", &fused_gdn_decode_rmsnorm);
}
#endif
