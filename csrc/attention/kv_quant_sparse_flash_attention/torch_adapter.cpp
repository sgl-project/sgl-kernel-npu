// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_kv_quant_sparse_flash_attention.h"
#include "../sparse_flash_attention/op_kernel/sparse_flash_attention_tiling_data.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

// Mode 0 consumes prefiltered indices, including rank-local DCP positions.
// Mode 3 applies the right-aligned causal mask for ordinary RoPE requests.
std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_kv_quant_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &packed_kv,
    const at::Tensor &sparse_indices, const at::Tensor &block_table, const at::Tensor &actual_seq_lengths_query,
    const at::Tensor &actual_seq_lengths_kv, double scale_value, bool return_softmax_lse, int64_t sparse_mode)
{
    TORCH_CHECK(sparse_mode == 0 || sparse_mode == 3, "packed sparse attention requires sparse_mode 0 or 3");
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && query.dim() == 3 && query.size(2) == kSfaPackedKvLatentDim,
                "packed sparse attention requires BF16 query [tokens, heads, ", kSfaPackedKvLatentDim, "]");
    TORCH_CHECK(query_rope.dim() == 3 && query_rope.size(0) == query.size(0) && query_rope.size(1) == query.size(1) &&
                    (query_rope.size(2) == 0 || query_rope.size(2) == kSfaPackedKvRopeDim),
                "query_rope must match query with a last dimension of 0 or ", kSfaPackedKvRopeDim);
    TORCH_CHECK(query_rope.scalar_type() == query.scalar_type() && query_rope.device() == query.device(),
                "query_rope dtype and device must match query");
    const bool hasRope = query_rope.size(2) != 0;
    const auto rowBytes = hasRope ? kSfaPackedKvBytes : kSfaPackedKvNoRopeBytes;
    TORCH_CHECK((packed_kv.scalar_type() == at::kByte || packed_kv.scalar_type() == at::kChar) &&
                    packed_kv.dim() == 4 && packed_kv.size(2) == 1 && packed_kv.size(3) == rowBytes,
                "packed KV must be uint8 (E4M3) or int8 [pages, page_size, 1, ", rowBytes, "]");
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1 && query.numel() && packed_kv.numel(),
                "QSFA requires nonempty NPU query and packed KV");
    TORCH_CHECK(packed_kv.device() == query.device(), "packed KV must be on the query device");
    TORCH_CHECK(query.size(1) <= 128, "QSFA supports 1..128 query heads");
    TORCH_CHECK(sparse_indices.dim() == 3 && sparse_indices.size(0) == query.size(0) && sparse_indices.size(1) == 1 &&
                    sparse_indices.size(2) > 0,
                "sparse_indices must be [tokens, 1, K]");
    TORCH_CHECK(block_table.dim() == 2 && block_table.numel() && actual_seq_lengths_query.dim() == 1 &&
                    actual_seq_lengths_kv.dim() == 1 && actual_seq_lengths_query.size(0) == block_table.size(0) &&
                    actual_seq_lengths_kv.size(0) == block_table.size(0),
                "block_table and lengths must have matching batch sizes");
    for (const auto *metadata : {&sparse_indices, &block_table, &actual_seq_lengths_query, &actual_seq_lengths_kv}) {
        TORCH_CHECK(metadata->device() == query.device() && metadata->scalar_type() == at::kInt,
                    "QSFA metadata must be int32 on the query device");
    }

    const c10::DeviceGuard guard(query.device());
    constexpr bool splitQuery = SGL_ARCH_VERSION == 3510;
    auto q = hasRope && !splitQuery ? at::cat({query, query_rope}, -1) : query.contiguous();
    auto out = at::empty(query.sizes(), query.options());
    auto stats = [&]() {
        auto opts = query.options().dtype(at::kFloat);
        if (return_softmax_lse) {
            return at::empty({1, query.size(0), query.size(1)}, opts);
        }
        return at::empty({1}, opts).narrow(0, 0, 0);
    };
    auto maximum = stats();
    auto sum = stats();
    // Each record contains mixed fields. Preserve all bytes, including the
    // BF16 RoPE and FP32 scale tail, when describing E4M3 storage to ACL.
    const auto kvType = packed_kv.scalar_type() == at::kChar ? ACL_INT8 : ACL_FLOAT8_E4M3FN;
    std::vector<at::Tensor> keepAlive{q,
                                      packed_kv.contiguous(),
                                      sparse_indices.contiguous(),
                                      block_table.contiguous(),
                                      actual_seq_lengths_query.contiguous(),
                                      actual_seq_lengths_kv.contiguous(),
                                      out,
                                      maximum,
                                      sum};
    auto desc = [&](size_t index, aclDataType type) { return sgl_cann::tensor_descriptor(keepAlive[index], type); };
    std::shared_ptr<aclTensor> ropeDesc;
    if (splitQuery && hasRope) {
        keepAlive.emplace_back(query_rope.contiguous());
        ropeDesc = desc(keepAlive.size() - 1, ACL_BF16);
    }
    auto queryDesc = desc(0, ACL_BF16);
    auto keyDesc = desc(1, kvType);
    auto valueDesc = desc(1, kvType);
    auto indicesDesc = desc(2, ACL_INT32);
    auto tableDesc = desc(3, ACL_INT32);
    auto qLenDesc = desc(4, ACL_INT32);
    auto kvLenDesc = desc(5, ACL_INT32);
    auto outDesc = desc(6, ACL_BF16);
    auto maxDesc = desc(7, ACL_FLOAT);
    auto sumDesc = desc(8, ACL_FLOAT);

    static auto getWorkspace = reinterpret_cast<decltype(&aclnnSglKvQuantSparseFlashAttentionGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglKvQuantSparseFlashAttentionGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglKvQuantSparseFlashAttention)>(
        sgl_cann::op_api_symbol("aclnnSglKvQuantSparseFlashAttention"));
    std::string layoutQ = "TND";
    std::string layoutKv = "PA_BSND";
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    constexpr int64_t quantMode = 2;
    constexpr int64_t attentionMode = 2;
    constexpr int64_t embeddedScales = 1;
    const auto status =
        getWorkspace(queryDesc.get(), keyDesc.get(), valueDesc.get(), indicesDesc.get(), nullptr, nullptr,
                     tableDesc.get(), qLenDesc.get(), kvLenDesc.get(), ropeDesc.get(), static_cast<float>(scale_value),
                     quantMode, quantMode, 1, layoutQ.data(), layoutKv.data(), sparse_mode, INT64_MAX, INT64_MAX,
                     attentionMode, embeddedScales, kSfaPackedKvQuantBlockSize, query_rope.size(2), return_softmax_lse,
                     outDesc.get(), maxDesc.get(), sumDesc.get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "QSFA workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "QSFA workspace overflow");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, query.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    std::vector<std::shared_ptr<aclTensor>> descriptors{queryDesc, keyDesc, valueDesc, indicesDesc, tableDesc, qLenDesc,
                                                        kvLenDesc, outDesc, maxDesc,   sumDesc,     ropeDesc};
    auto launch = [keepAlive, descriptors, workspace, bytes, executor, stream, layoutQ, layoutKv]() -> int {
        auto result = execute(bytes ? workspace.data_ptr() : nullptr, bytes, executor, stream);
        TORCH_CHECK(result == ACL_SUCCESS, "QSFA execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglKvQuantSparseFlashAttention", launch);
    return {out, maximum, sum};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "kv_quant_sparse_flash_attention(Tensor query, Tensor query_rope, Tensor packed_kv, "
        "Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_kv, float scale_value, *, bool return_softmax_lse=True, int sparse_mode=0) "
        "-> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("kv_quant_sparse_flash_attention", &sgl_kv_quant_sparse_flash_attention);
}
