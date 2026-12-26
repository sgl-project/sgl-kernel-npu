// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_packed_kv_rmsnorm_rope_cache.h"

#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <array>
#include <cmath>
#include <limits>
#include <tuple>

namespace {

std::tuple<at::Tensor, at::Tensor, at::Tensor> PackedKvRmsnormRopeCache(
    const at::Tensor &kv, const at::Tensor &gamma, const at::Tensor &cos, const at::Tensor &sin,
    const at::Tensor &index, const at::Tensor &cache, double epsilon, bool isOutputKv)
{
    TORCH_CHECK(kv.device().type() == c10::DeviceType::PrivateUse1, "kv must be on an NPU");
    const c10::DeviceGuard guard(kv.device());
    for (const auto *input : {&kv, &gamma, &cos, &sin, &index, &cache}) {
        TORCH_CHECK(input->device() == kv.device() && input->is_contiguous(),
                    "packed KV expects contiguous tensors on the same NPU");
        TORCH_CHECK(input->scalar_type() == (input == &index ? at::kLong : at::kBFloat16),
                    "packed KV expects BF16 data and int64 index");
        if (input != &cache) at::assert_no_overlap(cache, *input);
    }
    TORCH_CHECK(kv.dim() == 4 && kv.size(1) == 1 && kv.size(3) == 576 && kv.numel() > 0,
                "expected nonempty kv [B, 1, S, 576]");
    TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == 512, "expected gamma [512]");
    TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 576 && cache.numel() > 0,
                "expected nonempty packed cache [pages, page_size, 1, 576]");
    const int64_t batch = kv.size(0);
    const int64_t seq = kv.size(2);
    TORCH_CHECK(cos.dim() == 4 && cos.size(0) == batch && cos.size(1) == 1 &&
                    (cos.size(2) == seq || cos.size(2) == 1) && cos.size(3) == 64 && sin.sizes() == cos.sizes(),
                "expected matching cos/sin [B, 1, S or 1, 64]");
    TORCH_CHECK(index.dim() == 1 && index.numel() == batch * seq, "expected index [B*S]");
    TORCH_CHECK(std::isfinite(static_cast<float>(epsilon)) && epsilon >= 0, "invalid epsilon");

    // Keep a live allocation for each empty ACL tensor as in sparse_flash_attention.
    auto dense = [&](int64_t width) {
        return isOutputKv ? at::empty({batch, 1, seq, width}, kv.options())
                          : at::empty({1}, kv.options()).narrow(0, 0, 0);
    };
    auto rope = dense(64);
    auto latent = dense(512);
    std::array<at::Tensor, 8> tensors{kv, gamma, cos, sin, index, cache, rope, latent};
    std::array<std::shared_ptr<aclTensor>, 8> desc;
    auto stream = c10_npu::getCurrentNPUStream();
    for (size_t i = 0; i < tensors.size(); ++i) {
        desc[i] = sgl_cann::tensor_descriptor(tensors[i], i == 4 ? ACL_INT64 : ACL_BF16);
        tensors[i].record_stream(stream);
    }
    static auto query = reinterpret_cast<decltype(&aclnnSglPackedKvRmsnormRopeCacheGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglPackedKvRmsnormRopeCacheGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglPackedKvRmsnormRopeCache)>(
        sgl_cann::op_api_symbol("aclnnSglPackedKvRmsnormRopeCache"));
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(desc[0].get(), desc[1].get(), desc[2].get(), desc[3].get(), desc[4].get(), desc[5].get(),
                        static_cast<float>(epsilon), isOutputKv, desc[6].get(), desc[7].get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "packed KV workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "packed KV workspace too large");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, kv.options().dtype(at::kByte));
    auto aclStream = stream.stream(false);
    auto launch = [tensors, desc, workspace, bytes, executor, aclStream]() -> int {
        auto result = execute(bytes ? workspace.data_ptr() : nullptr, bytes, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "packed KV ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglPackedKvRmsnormRopeCache", launch);
    return {cache, rope, latent};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sgl_packed_kv_rmsnorm_rope_cache(Tensor kv, Tensor gamma, Tensor cos, Tensor sin, Tensor index, "
          "Tensor(a!) cache, float epsilon=1e-5, bool is_output_kv=False) -> (Tensor(a!), Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_packed_kv_rmsnorm_rope_cache", &PackedKvRmsnormRopeCache);
}
