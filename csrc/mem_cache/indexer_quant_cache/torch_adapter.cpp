// SPDX-License-Identifier: Apache-2.0

#include "aclnn_runtime.h"
#include "aclnn_sgl_indexer_quant_cache_packed.h"

#include <ATen/MemoryOverlap.h>
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace {

constexpr int64_t kInt8Page = 128 * (128 + 2);
constexpr int64_t kFp8Page = 128 * (128 + 4);

void IndexerQuantCachePacked(const at::Tensor &x, const at::Tensor &slots, const at::Tensor &cache,
                             bool preferGrouped, int64_t policy)
{
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 128 && x.scalar_type() == at::kBFloat16, "expected BF16 x [T,128]");
    TORCH_CHECK(slots.dim() == 1 && slots.size(0) == x.size(0) && slots.scalar_type() == at::kInt,
                "expected INT32 slots [T]");
    TORCH_CHECK(cache.dim() == 2 && cache.scalar_type() == at::kByte &&
                    (cache.size(1) == kInt8Page || cache.size(1) == kFp8Page),
                "expected uint8 cache [P,16640] for INT8 or [P,16896] for FP8");
    TORCH_CHECK(cache.size(0) > 0 && cache.size(0) <= (1LL << 24) && x.size(0) < (1LL << 31),
                "shape exceeds the INT32 slot range");
    TORCH_CHECK(x.is_contiguous() && slots.is_contiguous() && cache.is_contiguous(),
                "x, slots and cache must be contiguous");
    TORCH_CHECK(x.device() == slots.device() && x.device() == cache.device(), "all inputs must share one device");
    TORCH_CHECK(policy >= 0 && policy <= 2 && (cache.size(1) == kFp8Page || policy == 2),
                "INT8 requires policy=2. FP8 accepts 0, 1 or 2.");
    if (x.is_meta()) return;

    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    const c10::DeviceGuard guard(x.device());
    const char *soc = aclrtGetSocName();
    const std::string_view name(soc ? soc : "");
    TORCH_CHECK((cache.size(1) == kInt8Page && name.find("Ascend910_93") == 0) ||
                    (cache.size(1) == kFp8Page && name.find("Ascend950") == 0),
                "unsupported packed indexer page width ", cache.size(1), " for ", soc ? soc : "unknown SoC");
    if (x.size(0) == 0) return;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0 &&
                    reinterpret_cast<uintptr_t>(cache.data_ptr()) % 32 == 0,
                "x and cache base addresses must be aligned to 32 bytes");
    at::assert_no_overlap(cache, x);
    at::assert_no_overlap(cache, slots);

    auto stream = c10_npu::getCurrentNPUStream();
    std::array<at::Tensor, 3> tensors{x, slots, cache};
    for (auto &tensor : tensors) tensor.record_stream(stream);
    // ACLNN exposes the same-named cache input/output as one mutable cacheRef.
    std::array<std::shared_ptr<aclTensor>, 3> desc{
        sgl_cann::tensor_descriptor(x, ACL_BF16), sgl_cann::tensor_descriptor(slots, ACL_INT32),
        sgl_cann::tensor_descriptor(cache, ACL_UINT8)};
    static auto query = reinterpret_cast<decltype(&aclnnSglIndexerQuantCachePackedGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglIndexerQuantCachePackedGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglIndexerQuantCachePacked)>(
        sgl_cann::op_api_symbol("aclnnSglIndexerQuantCachePacked"));
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(desc[0].get(), desc[1].get(), desc[2].get(), preferGrouped, policy, &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "packed indexer workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "workspace size overflow");
    at::Tensor workspace;
    if (bytes) workspace = at::empty({static_cast<int64_t>(bytes)}, cache.options());
    auto aclStream = stream.stream(false);
    auto launch = [tensors, desc, workspace, bytes, executor, aclStream]() -> int {
        auto result = execute(bytes ? workspace.data_ptr() : nullptr, bytes, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "packed indexer ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglIndexerQuantCachePacked", launch);
}

void IndexerQuantCacheInt8(const at::Tensor &x, const at::Tensor &slots, const at::Tensor &cache, bool preferGrouped)
{
    TORCH_CHECK(cache.dim() == 2 && cache.size(1) == kInt8Page, "the INT8 entry requires 16640 bytes per page");
    IndexerQuantCachePacked(x, slots, cache, preferGrouped, 2);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sgl_indexer_quant_cache_packed(Tensor x, Tensor slots, Tensor(a!) cache, "
          "*, bool prefer_grouped=False, int policy=2) -> ()");
    m.def("sgl_indexer_quant_cache_int8(Tensor x, Tensor slots, Tensor(a!) cache, "
          "*, bool prefer_grouped=False) -> ()");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_indexer_quant_cache_packed", &IndexerQuantCachePacked);
    m.impl("sgl_indexer_quant_cache_int8", &IndexerQuantCacheInt8);
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("sgl_indexer_quant_cache_packed", &IndexerQuantCachePacked);
    m.impl("sgl_indexer_quant_cache_int8", &IndexerQuantCacheInt8);
}
