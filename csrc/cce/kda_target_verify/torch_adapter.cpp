#ifdef SGL_CPP_CCE_KDA_TARGET_VERIFY
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cmath>

#include "op_kernel/kda_target_verify.h"

namespace {

using at::Tensor;

Tensor verify(const Tensor &alog, const Tensor &bias, const Tensor &q, const Tensor &k,
              const Tensor &v, const Tensor &a, const Tensor &b, const Tensor &pool,
              const Tensor &src, const Tensor &scratch, const Tensor &dst,
              int64_t steps, double scale, bool activated)
{
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    for (const auto *t : {&alog, &bias, &k, &v, &a, &b, &pool, &src, &scratch, &dst}) {
        TORCH_CHECK(t->device() == q.device(), "all inputs must use the same NPU");
        TORCH_CHECK(t == &scratch || !scratch.is_alias_of(*t), "snapshot storage must be disjoint");
    }
    TORCH_CHECK(!scratch.is_alias_of(q), "snapshot storage must be disjoint");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == 128, "expected [1,T,H,128]");
    const auto tokens = q.size(1), heads = q.size(2);
    TORCH_CHECK(tokens > 0 && heads > 0 && steps >= 1 && steps <= 8 && tokens % steps == 0 &&
                q.numel() <= INT32_MAX, "invalid KDA dimensions");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)) && static_cast<float>(scale) > 0,
                "scale must be positive and finite");
    for (const auto *t : {&q, &k, &v}) {
        TORCH_CHECK(t->sizes() == q.sizes() && t->scalar_type() == at::kBFloat16 &&
                    t->stride(3) == 1 && t->stride(2) == 128, "expected packed or contiguous BF16 QKV");
    }
    TORCH_CHECK(a.dim() == 3 && b.dim() == 2 && a.size(0) == tokens && a.size(1) == heads &&
                a.size(2) == 128 && b.size(0) == tokens && b.size(1) == heads &&
                a.stride(2) == 1 && a.stride(1) == 128 && b.stride(1) == 1 &&
                a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "expected FP32 gates [T,H,128], [T,H]");
    if (!activated) {
        TORCH_CHECK(alog.numel() == heads && bias.sizes() == at::IntArrayRef({heads, 128}) &&
                    alog.is_contiguous() && bias.is_contiguous() && alog.scalar_type() == at::kFloat &&
                    bias.scalar_type() == at::kFloat, "invalid FP32 KDA decay parameters");
    }
    const auto batch = tokens / steps;
    for (const auto *t : {&src, &dst}) {
        TORCH_CHECK(t->dim() == 1 && t->numel() >= batch && t->is_contiguous() &&
                    (t->scalar_type() == at::kInt || t->scalar_type() == at::kLong),
                    "expected contiguous int32/int64 slot indices");
    }
    TORCH_CHECK(pool.dim() == 4 && pool.sizes().slice(1) == at::IntArrayRef({heads, 128, 128}) &&
                (pool.scalar_type() == at::kFloat || pool.scalar_type() == at::kBFloat16) && pool.stride(1) == 16384 &&
                ((pool.stride(2) == 128 && pool.stride(3) == 1) ||
                 (pool.stride(2) == 1 && pool.stride(3) == 128)), "invalid FP32/BF16 VK/KV pool");
    TORCH_CHECK(scratch.dim() == 5 && scratch.sizes().slice(1) == at::IntArrayRef({steps, heads, 128, 128}) &&
                scratch.scalar_type() == pool.scalar_type() && scratch.stride(0) >= steps * heads * 16384 &&
                scratch.stride(1) == heads * 16384 && scratch.stride(2) == 16384 &&
                scratch.stride(3) == 128 && scratch.stride(4) == 1, "expected VK snapshots in pool dtype");

    const c10::DeviceGuard guard(q.device());
    auto out = at::empty(q.sizes(), q.options());
    KdaConfig cfg{static_cast<int>(batch), static_cast<int>(heads), static_cast<int>(steps), 0,
                  q.stride(1), k.stride(1), v.stride(1), a.stride(0), b.stride(0),
                  pool.size(0), pool.stride(0), scratch.size(0), scratch.stride(0),
                  pool.stride(2) == 1, !activated, src.scalar_type() == at::kLong,
                  dst.scalar_type() == at::kLong, pool.scalar_type() == at::kBFloat16, static_cast<float>(scale)};
    auto status = cce_launch_kda_verify(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(), alog.data_ptr(),
        bias.data_ptr(), pool.data_ptr(), src.data_ptr(), scratch.data_ptr(), dst.data_ptr(),
        out.data_ptr(), cfg, c10_npu::getCurrentNPUStream(q.get_device()).stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE KDA verify launch failed: ", status);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("kda_target_verify(Tensor alog, Tensor bias, Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, "
          "Tensor pool, Tensor src, Tensor(a!) scratch, Tensor dst, int steps, float scale, bool activated) -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("kda_target_verify", &verify);
}
#endif
