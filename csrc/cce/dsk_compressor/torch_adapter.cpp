#ifdef SGL_CPP_CCE_DSK_COMPRESSOR
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cmath>

#include "op_kernel/dsk_compressor.h"

namespace {
using at::Tensor;

Tensor compress(const Tensor &rows, const Tensor &cache, const Tensor &blocks,
                const Tensor &starts, const Tensor &gamma, int64_t ratio, double eps)
{
    TORCH_CHECK(rows.device().type() == c10::DeviceType::PrivateUse1 && cache.device() == rows.device(),
                "expected NPU inputs");
    for (const auto *t : {&rows, &blocks, &starts, &gamma}) {
        TORCH_CHECK(t->device() == rows.device() && t->is_contiguous() && !cache.is_alias_of(*t),
                    "expected contiguous inputs on the same NPU, disjoint from cache");
    }
    TORCH_CHECK(rows.dim() == 3 && rows.size(2) == 1024 && rows.scalar_type() == at::kFloat &&
                rows.numel() > 0 && rows.numel() <= INT32_MAX, "expected FP32 [B,S,1024]");
    TORCH_CHECK(cache.dim() == 3 && cache.size(1) == 8 && cache.size(2) == 1024 && cache.is_contiguous() &&
                cache.size(0) > 0 && cache.size(0) <= INT32_MAX && cache.scalar_type() == at::kFloat,
                "expected FP32 cache [blocks,8,1024]");
    for (const auto *t : {&blocks, &starts}) {
        TORCH_CHECK(t->scalar_type() == at::kInt && t->dim() == 1 && t->size(0) == rows.size(0),
                    "expected int32 metadata [B]");
    }
    TORCH_CHECK((ratio == 1 || ratio == 2) && gamma.sizes() == at::IntArrayRef({512}) &&
                gamma.scalar_type() == at::kBFloat16 && std::isfinite(float(eps)) && float(eps) > 0,
                "expected ratio 1 or 2, BF16 gamma [512] and positive epsilon");
    const auto batch = rows.size(0), length = rows.size(1);
    const c10::DeviceGuard guard(rows.device());
    auto out = at::empty({batch, (length + ratio - 1) / ratio, 512}, rows.options().dtype(at::kBFloat16));
    auto status = cce_launch_dsk_compressor(
        rows.data_ptr(), cache.data_ptr(), blocks.data_ptr(), starts.data_ptr(), gamma.data_ptr(),
        out.data_ptr(), batch, length, cache.size(0), ratio, eps,
        c10_npu::getCurrentNPUStream(rows.get_device()).stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE compressor launch failed: ", status);
    return out;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("dsk_compressor(Tensor rows, Tensor(a!) cache, Tensor blocks, Tensor starts, "
          "Tensor gamma, int ratio, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("dsk_compressor", &compress);
}
#endif
