#ifdef SGL_CPP_CCE_KV_FP4_FAKE_QUANT
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/kv_fp4_fake_quant.h"

namespace {

void check_kv_tensor(const at::Tensor &t, const char *name)
{
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, name, " must be on NPU");
    TORCH_CHECK(
        t.scalar_type() == at::kBFloat16 || t.scalar_type() == at::kHalf,
        name,
        " must be BF16 or FP16");
    TORCH_CHECK(t.dim() >= 1 && t.size(-1) % 16 == 0, name, " last dimension must be divisible by 16");
}

at::Tensor kv_fp4_fake_quant(const at::Tensor &x)
{
    check_kv_tensor(x, "x");
    auto x_c = x.contiguous();
    auto out = at::empty_like(x_c);
    const int64_t numel = x_c.numel();
    if (numel == 0) {
        return out;
    }
    const c10::DeviceGuard guard(x_c.device());
    auto stream = c10_npu::getCurrentNPUStream(x_c.get_device());
    const int is_fp16 = (x_c.scalar_type() == at::kHalf) ? 1 : 0;
    auto status = cce_launch_kv_fp4_fake_quant(
        x_c.data_ptr(), out.data_ptr(), numel / 16, is_fp16, stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE kv_fp4_fake_quant launch failed: ", status);
    return out;
}

std::tuple<at::Tensor, at::Tensor> kv_fp4_fake_quant_pair(const at::Tensor &k, const at::Tensor &v)
{
    check_kv_tensor(k, "k");
    check_kv_tensor(v, "v");
    TORCH_CHECK(k.device() == v.device(), "k and v must be on the same NPU");
    TORCH_CHECK(k.scalar_type() == v.scalar_type(), "k and v must have the same dtype");
    auto k_c = k.contiguous();
    auto v_c = v.contiguous();
    auto out_k = at::empty_like(k_c);
    auto out_v = at::empty_like(v_c);
    const int64_t numel_k = k_c.numel();
    const int64_t numel_v = v_c.numel();
    if (numel_k == 0 && numel_v == 0) {
        return std::make_tuple(out_k, out_v);
    }
    const c10::DeviceGuard guard(k_c.device());
    auto stream = c10_npu::getCurrentNPUStream(k_c.get_device());
    const int is_fp16 = (k_c.scalar_type() == at::kHalf) ? 1 : 0;
    auto status = cce_launch_kv_fp4_fake_quant_pair(
        k_c.data_ptr(),
        v_c.data_ptr(),
        out_k.data_ptr(),
        out_v.data_ptr(),
        numel_k / 16,
        numel_v / 16,
        is_fp16,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE kv_fp4_fake_quant_pair launch failed: ", status);
    return std::make_tuple(out_k, out_v);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("kv_fp4_fake_quant(Tensor x) -> Tensor");
    m.def("kv_fp4_fake_quant_pair(Tensor k, Tensor v) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("kv_fp4_fake_quant", &kv_fp4_fake_quant);
    m.impl("kv_fp4_fake_quant_pair", &kv_fp4_fake_quant_pair);
}
#endif
