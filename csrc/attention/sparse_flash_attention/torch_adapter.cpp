// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

// Framework bridge for the migrated sparse flash attention operator. Validation
// and output shapes mirror the legacy Host wrapper; all computation stays in the
// copied Device kernel.

#include "aclnn_runtime.h"
#include "aclnn_sgl_sparse_flash_attention.h"
#include "op_kernel/sparse_flash_attention_tiling_data.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr int64_t kTndDimensions = 3;
constexpr int64_t kBsndDimensions = 4;

aclDataType ToAclType(const at::Tensor &tensor)
{
    switch (tensor.scalar_type()) {
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kBFloat16:
            return ACL_BF16;
        case at::kFloat:
            return ACL_FLOAT;
        case at::kInt:
            return ACL_INT32;
        case at::kFloat8_e4m3fn:
        case at::kByte:
            return ACL_UINT8;
        case at::kChar:
            return ACL_INT8;
        default:
            TORCH_CHECK(false, "sparse_flash_attention does not support dtype ", tensor.scalar_type());
            return ACL_FLOAT;
    }
}

void CheckTensor(const at::Tensor &tensor, const at::Tensor &query, const char *name)
{
    TORCH_CHECK(tensor.device().type() == query.device().type() && tensor.device().index() == query.device().index(),
                name, " must be on the same device as query");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckOptionalTensor(const c10::optional<at::Tensor> &tensor, const at::Tensor &query, const char *name)
{
    if (tensor.has_value()) {
        CheckTensor(*tensor, query, name);
    }
}

c10::optional<at::Tensor> ContiguousOptional(const c10::optional<at::Tensor> &tensor)
{
    if (!tensor.has_value()) {
        return c10::nullopt;
    }
    return tensor->contiguous();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> MakeOutputs(const at::Tensor &query, const at::Tensor &key,
                                                           c10::string_view layout_query, c10::string_view layout_kv,
                                                           bool return_softmax_lse)
{
    TORCH_CHECK(query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16,
                "sparse_flash_attention: query must be float16 or bfloat16");
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1,
                "sparse_flash_attention: query must be an NPU tensor");

    const std::string query_layout(layout_query);
    const std::string kv_layout(layout_kv);
    TORCH_CHECK(query_layout == "BSND" || query_layout == "TND", "layout_query must be BSND or TND, but got ",
                query_layout);
    TORCH_CHECK(query.numel() > 0, "query must not be empty");
    TORCH_CHECK(key.numel() > 0, "key must not be empty");

    at::Tensor attention_out;
    at::Tensor softmax_max;
    at::Tensor softmax_sum;
    if (query_layout == "TND") {
        TORCH_CHECK(query.dim() == kTndDimensions, "query must be 3D for TND layout, but got ", query.dim(),
                    " dimensions");
        attention_out = at::empty(query.sizes(), query.options());
        if (return_softmax_lse) {
            TORCH_CHECK(key.dim() >= kTndDimensions,
                        "key must have at least 3 dimensions when return_softmax_lse is enabled");
            const int64_t kv_heads = kv_layout == "PA_BSND" ? key.size(2) : key.size(1);
            TORCH_CHECK(kv_heads > 0 && query.size(1) % kv_heads == 0,
                        "query head count must be divisible by KV head count");
            const std::array<int64_t, 3> softmax_shape = {kv_heads, query.size(0), query.size(1) / kv_heads};
            softmax_max = at::empty(softmax_shape, query.options().dtype(at::kFloat));
            softmax_sum = at::empty(softmax_shape, query.options().dtype(at::kFloat));
        }
    } else {
        TORCH_CHECK(query.dim() == kBsndDimensions, "query must be 4D for BSND layout, but got ", query.dim(),
                    " dimensions");
        attention_out = at::empty(query.sizes(), query.options());
        if (return_softmax_lse) {
            TORCH_CHECK(key.dim() >= kBsndDimensions,
                        "key must have at least 4 dimensions when return_softmax_lse is enabled");
            const int64_t kv_heads = key.size(2);
            TORCH_CHECK(kv_heads > 0 && query.size(2) % kv_heads == 0,
                        "query head count must be divisible by KV head count");
            const std::array<int64_t, 4> softmax_shape = {query.size(0), kv_heads, query.size(1),
                                                          query.size(2) / kv_heads};
            softmax_max = at::empty(softmax_shape, query.options().dtype(at::kFloat));
            softmax_sum = at::empty(softmax_shape, query.options().dtype(at::kFloat));
        }
    }

    if (!return_softmax_lse) {
        // Keep a valid data pointer for ACLNN while exposing the legacy empty output.
        softmax_max = at::empty({1}, query.options().dtype(at::kFloat)).narrow(0, 0, 0);
        softmax_sum = at::empty({1}, query.options().dtype(at::kFloat)).narrow(0, 0, 0);
    }
    return {attention_out, softmax_max, softmax_sum};
}

// A bounded per-thread eager cache for changing batches. Queued callbacks keep
// the old plan alive on a shape or stream change. Never cache user buffers.
struct PackedPlan {
    std::vector<int64_t> sizes;
    aclrtStream stream;
    int device;
    double scale;
    std::vector<std::shared_ptr<aclTensor>> descriptors;
    uint64_t workspace;
    aclOpExecutor *executor = nullptr;
    ~PackedPlan()
    {
        if (executor) {
            aclDestroyAclOpExecutor(executor);
        }
    }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> sparse_flash_attention_impl(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &sparse_indices,
    double scale_value, const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query, const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope, const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv, int64_t sparse_mode, int64_t pre_tokens,
    int64_t next_tokens, int64_t attention_mode, bool return_softmax_lse, bool packedKv, bool onlyOutput = false)
{
    const auto query_input = query.contiguous();
    const auto key_input = key.contiguous();
    const auto value_input = packedKv ? key_input : value.contiguous();
    const auto sparse_indices_input = sparse_indices.contiguous();
    const auto block_table_input = ContiguousOptional(block_table);
    const auto actual_seq_lengths_query_input = ContiguousOptional(actual_seq_lengths_query);
    const auto actual_seq_lengths_kv_input = ContiguousOptional(actual_seq_lengths_kv);
    const auto query_rope_input = ContiguousOptional(query_rope);
    const auto key_rope_input = ContiguousOptional(key_rope);

    TORCH_CHECK(query_input.numel() > 0, "query must not be empty");
    TORCH_CHECK(key_input.numel() > 0, "key must not be empty");
    TORCH_CHECK(value_input.numel() > 0, "value must not be empty");
    TORCH_CHECK(sparse_indices_input.numel() > 0, "sparse_indices must not be empty");
    TORCH_CHECK(sparse_indices_input.scalar_type() == at::kInt, "sparse_indices must be int32");
    TORCH_CHECK(packedKv || (key_input.scalar_type() == query_input.scalar_type() &&
                             value_input.scalar_type() == query_input.scalar_type()),
                "key and value dtypes must match query");
    auto checkInt32 = [](const c10::optional<at::Tensor> &tensor, const char *name) {
        TORCH_CHECK(!tensor.has_value() || tensor->scalar_type() == at::kInt, name, " must be int32");
    };
    checkInt32(block_table_input, "block_table");
    checkInt32(actual_seq_lengths_query_input, "actual_seq_lengths_query");
    checkInt32(actual_seq_lengths_kv_input, "actual_seq_lengths_kv");
    TORCH_CHECK(!query_rope_input.has_value() || query_rope_input->scalar_type() == query_input.scalar_type(),
                "query_rope dtype must match query");
    TORCH_CHECK(!key_rope_input.has_value() || key_rope_input->scalar_type() == key_input.scalar_type(),
                "key_rope dtype must match key");
    CheckTensor(query_input, query_input, "query");
    CheckTensor(key_input, query_input, "key");
    CheckTensor(value_input, query_input, "value");
    CheckTensor(sparse_indices_input, query_input, "sparse_indices");
    CheckOptionalTensor(block_table_input, query_input, "block_table");
    CheckOptionalTensor(actual_seq_lengths_query_input, query_input, "actual_seq_lengths_query");
    CheckOptionalTensor(actual_seq_lengths_kv_input, query_input, "actual_seq_lengths_kv");
    CheckOptionalTensor(query_rope_input, query_input, "query_rope");
    CheckOptionalTensor(key_rope_input, query_input, "key_rope");

    const std::string query_layout(layout_query);
    const std::string kv_layout(layout_kv);
    const c10::DeviceGuard deviceGuard(query_input.device());
    auto emptyND = [](at::IntArrayRef shape, const at::TensorOptions &options) {
        return at_npu::native::OpPreparation::apply_tensor_without_format(shape, options);
    };
    at::Tensor attention_out, softmax_max, softmax_sum;
    if (onlyOutput) {
        auto options = query_input.options();
        attention_out = emptyND({query_input.size(0), query_input.size(1), kSfaPackedKvLatentDim}, options);
    } else {
        std::tie(attention_out, softmax_max, softmax_sum) =
            MakeOutputs(packedKv && !query_rope_input ? query_input.narrow(-1, 0, kSfaPackedKvLatentDim) : query_input,
                        key_input, query_layout, kv_layout, return_softmax_lse);
    }

    static auto workspaceQuery = reinterpret_cast<decltype(&aclnnSglSparseFlashAttentionGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglSparseFlashAttentionGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglSparseFlashAttention)>(
        sgl_cann::op_api_symbol("aclnnSglSparseFlashAttention"));

    // Only the fixed causal FP8 contract is cacheable. All inputs are contiguous,
    // and the layout, ACL types and attributes other than scale are fixed.
    constexpr size_t maxPlans = 64;
    static thread_local std::vector<std::shared_ptr<PackedPlan>> plans;
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    const bool cacheable = onlyOutput && !c10_npu::isStreamCapturingMayInitCtx(aclStream);
    // All eager commands on one stream are ordered. Share only private
    // scratch space across these launches, never inputs or output storage.
    auto scratch = [&](uint64_t bytes) {
        static thread_local aclrtStream owner = nullptr;
        static thread_local at::Tensor buffer;
        auto options = query_input.options().dtype(at::kByte);
        auto size = static_cast<int64_t>(bytes);
        if (!cacheable) return at::empty({size}, options);
        if (!buffer.defined() || owner != aclStream || buffer.device() != query_input.device() ||
            buffer.numel() < size) {
            buffer = emptyND({size}, options);
            owner = aclStream;
        }
        return buffer;
    };
    std::vector<int64_t> sizes;
    std::vector<at::Tensor> args;
    if (cacheable) {
        args = {query_input,
                key_input,
                value_input,
                sparse_indices_input,
                *block_table_input,
                *actual_seq_lengths_query_input,
                *actual_seq_lengths_kv_input,
                query_rope_input.value_or(at::Tensor()),
                at::Tensor(),
                attention_out};
        sizes.reserve(64);
        for (const auto &t : args) {
            sizes.push_back(t.defined() ? t.dim() : -1);
            if (t.defined()) {
                sizes.insert(sizes.end(), t.sizes().begin(), t.sizes().end());
                sizes.insert(sizes.end(), t.strides().begin(), t.strides().end());
            }
        }
        const auto hit = std::find_if(plans.begin(), plans.end(), [&](const auto &entry) {
            return entry->stream == aclStream && entry->device == query_input.get_device() &&
                   entry->scale == scale_value && entry->sizes == sizes;
        });
        if (hit != plans.end()) {
            if (hit != plans.begin()) std::rotate(plans.begin(), hit, hit + 1);
            const auto &plan = plans.front();
            auto workspace = scratch(plan->workspace);
            // Rebind inside the queue, after the preceding launch has consumed its addresses.
            auto launch = [active = plan, owned = std::make_shared<std::vector<at::Tensor>>(std::move(args)), workspace,
                           aclStream]() -> int {
                const auto &args = *owned;
                // ACLNN inputs 0..8 include both optional RoPE tensors.
                // Only the attention output is materialized on a cache hit.
                constexpr size_t inputs = 9;
                for (size_t i = 0; i < args.size(); i++) {
                    if (!args[i].defined()) continue;
                    auto *desc = active->descriptors[i].get();
                    auto *ptr = args[i].data_ptr();
                    int status = i < inputs ? aclSetInputTensorAddr(active->executor, i, desc, ptr)
                                            : aclSetOutputTensorAddr(active->executor, i - inputs, desc, ptr);
                    TORCH_CHECK(status == ACL_SUCCESS, "Packed SFA rebind ", i, " failed ", status, " ",
                                aclGetRecentErrMsg());
                }
                auto status = execute(active->workspace ? workspace.data_ptr() : nullptr, active->workspace,
                                      active->executor, aclStream);
                TORCH_CHECK(status == ACL_SUCCESS, "Packed SFA repeat failed ", status, " ", aclGetRecentErrMsg());
                return status;
            };
            at_npu::native::OpCommand::RunOpApiV2("aclnnSglSparseFlashAttention", launch);
            return {attention_out, softmax_max, softmax_sum};
        }
    }

    if (onlyOutput) {
        softmax_max = emptyND({0}, query_input.options().dtype(at::kFloat));
        softmax_sum = emptyND({0}, query_input.options().dtype(at::kFloat));
    }
    auto descriptor = [](const at::Tensor &tensor) { return sgl_cann::tensor_descriptor(tensor, ToAclType(tensor)); };
    auto optionalDescriptor = [&descriptor](const c10::optional<at::Tensor> &tensor) -> std::shared_ptr<aclTensor> {
        if (!tensor.has_value()) {
            return {};
        }
        return descriptor(*tensor);
    };

    auto queryDesc = descriptor(query_input);
    auto keyDesc = descriptor(key_input);
    auto valueDesc = descriptor(value_input);
    auto sparseIndicesDesc = descriptor(sparse_indices_input);
    auto blockTableDesc = optionalDescriptor(block_table_input);
    auto actualSeqLengthsQueryDesc = optionalDescriptor(actual_seq_lengths_query_input);
    auto actualSeqLengthsKvDesc = optionalDescriptor(actual_seq_lengths_kv_input);
    auto queryRopeDesc = optionalDescriptor(query_rope_input);
    auto keyRopeDesc = optionalDescriptor(key_rope_input);
    auto attentionOutDesc = descriptor(attention_out);
    auto softmaxMaxDesc = descriptor(softmax_max);
    auto softmaxSumDesc = descriptor(softmax_sum);

    // The generated ACLNN interface exposes string attributes as mutable
    // char*, so keep writable copies of the exact layout names.
    std::string layoutQueryString(query_layout);
    std::string layoutKvString(kv_layout);
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        workspaceQuery(queryDesc.get(), keyDesc.get(), valueDesc.get(), sparseIndicesDesc.get(), blockTableDesc.get(),
                       actualSeqLengthsQueryDesc.get(), actualSeqLengthsKvDesc.get(), queryRopeDesc.get(),
                       keyRopeDesc.get(), static_cast<float>(scale_value), sparse_block_size, layoutQueryString.data(),
                       layoutKvString.data(), sparse_mode, pre_tokens, next_tokens, attention_mode, return_softmax_lse,
                       attentionOutDesc.get(), softmaxMaxDesc.get(), softmaxSumDesc.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "sparse_flash_attention workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");

    auto workspace = scratch(workspaceSize);

    std::vector<at::Tensor> tensors{query_input,   key_input,   value_input, sparse_indices_input,
                                    attention_out, softmax_max, softmax_sum, workspace};
    for (const auto *tensor : {&block_table_input, &actual_seq_lengths_query_input, &actual_seq_lengths_kv_input,
                               &query_rope_input, &key_rope_input}) {
        if (tensor->has_value()) {
            tensors.push_back(**tensor);
        }
    }

    std::vector<std::shared_ptr<aclTensor>> descriptors{queryDesc,
                                                        keyDesc,
                                                        valueDesc,
                                                        sparseIndicesDesc,
                                                        blockTableDesc,
                                                        actualSeqLengthsQueryDesc,
                                                        actualSeqLengthsKvDesc,
                                                        queryRopeDesc,
                                                        keyRopeDesc,
                                                        attentionOutDesc,
                                                        softmaxMaxDesc,
                                                        softmaxSumDesc};
    std::shared_ptr<PackedPlan> active;
    if (cacheable) {
        auto rc = aclSetAclOpExecutorRepeatable(executor);
        TORCH_CHECK(rc == ACL_SUCCESS, "Packed SFA repeatable failed ", rc, " ", aclGetRecentErrMsg());
        active = std::make_shared<PackedPlan>();
        active->executor = executor;
        active->sizes = std::move(sizes);
        active->stream = aclStream;
        active->device = query_input.get_device();
        active->scale = scale_value;
        active->descriptors = descriptors;
        active->workspace = workspaceSize;
        if (plans.size() == maxPlans) plans.pop_back();
        plans.insert(plans.begin(), active);
    }
    auto launch = [active, tensors, descriptors, layoutQueryString, layoutKvString, workspace, workspaceSize, executor,
                   aclStream]() -> int {
        const auto result = execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "sparse_flash_attention ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglSparseFlashAttention", launch);
    return {attention_out, softmax_max, softmax_sum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &sparse_indices,
    double scale_value, const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query, const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope, const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv, int64_t sparse_mode, int64_t pre_tokens,
    int64_t next_tokens, int64_t attention_mode, bool return_softmax_lse)
{
    return sparse_flash_attention_impl(query, key, value, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, query_rope, key_rope,
                                       sparse_block_size, layout_query, layout_kv, sparse_mode, pre_tokens, next_tokens,
                                       attention_mode, return_softmax_lse, false);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
packed_impl(const at::Tensor &query, const c10::optional<at::Tensor> &query_rope, const at::Tensor &packed_kv,
            const at::Tensor &sparse_indices, const at::Tensor &block_table, const at::Tensor &actual_seq_lengths_query,
            const at::Tensor &actual_seq_lengths_kv, double scale_value, bool return_softmax_lse, int64_t sparse_mode,
            bool onlyOutput)
{
    const bool fp8 =
        packed_kv.scalar_type() == at::kByte || (sparse_mode == 3 && packed_kv.scalar_type() == at::kFloat8_e4m3fn);
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1, "Expected NPU query");
    if (!query_rope.has_value()) {
        TORCH_CHECK(sparse_mode == 3 && query.scalar_type() == at::kBFloat16 && query.dim() == 3 &&
                        query.size(2) == kSfaPackedKvDequantizedDim && fp8 && packed_kv.dim() == 4 &&
                        packed_kv.size(2) == 1 && packed_kv.size(3) == kSfaPackedKvBytes,
                    "Combined Q requires BF16 [tokens, heads, 576], FP8 KV656 and mode 3");
        return sparse_flash_attention_impl(query, packed_kv, packed_kv, sparse_indices, scale_value, block_table,
                                           actual_seq_lengths_query, actual_seq_lengths_kv, c10::nullopt, c10::nullopt,
                                           1, "TND", "PA_BSND", sparse_mode, INT64_MAX, INT64_MAX, 2,
                                           return_softmax_lse, true, onlyOutput);
    }
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && query.dim() == 3 && query.size(2) == kSfaPackedKvLatentDim,
                "packed sparse attention requires BF16 query [tokens, heads, ", kSfaPackedKvLatentDim, "]");
    TORCH_CHECK(query_rope->dim() == 3 && query_rope->size(0) == query.size(0) &&
                    query_rope->size(1) == query.size(1) &&
                    (query_rope->size(2) == 0 || query_rope->size(2) == kSfaPackedKvRopeDim),
                "query_rope must match query with a last dimension of 0 or ", kSfaPackedKvRopeDim);
    TORCH_CHECK(query_rope->scalar_type() == query.scalar_type() && query_rope->device() == query.device(),
                "query_rope dtype and device must match query");
    const bool hasRope = query_rope->size(2) != 0;
    TORCH_CHECK(sparse_mode == 0 || (sparse_mode == 3 && hasRope && fp8),
                "packed sparse_mode=3 requires FP8 KV with RoPE on A5");
    const auto rowBytes = hasRope ? kSfaPackedKvBytes : kSfaPackedKvNoRopeBytes;
    TORCH_CHECK((fp8 || packed_kv.scalar_type() == at::kChar) && packed_kv.dim() == 4 && packed_kv.size(2) == 1 &&
                    packed_kv.size(3) == rowBytes,
                "packed KV must be uint8 (E4M3) or int8 [pages, page_size, 1, ", rowBytes, "]");
    // The Cube consumes separate latent and RoPE tensors. Synthesize only the query-side zeros here.
    const c10::DeviceGuard deviceGuard(query.device());
    const auto ropeInput =
        hasRope ? *query_rope : at::zeros({query.size(0), query.size(1), kSfaPackedKvRopeDim}, query.options());
    return sparse_flash_attention_impl(query, packed_kv, packed_kv, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, ropeInput, c10::nullopt, 1,
                                       "TND", "PA_BSND", sparse_mode, INT64_MAX, INT64_MAX, 2, return_softmax_lse, true,
                                       onlyOutput);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_kv_quant_sparse_flash_attention(
    const at::Tensor &q, const c10::optional<at::Tensor> &rope, const at::Tensor &kv, const at::Tensor &ids,
    const at::Tensor &table, const at::Tensor &qlens, const at::Tensor &lens, double scale, bool lse, int64_t mode)
{
    return packed_impl(q, rope, kv, ids, table, qlens, lens, scale, lse, mode, false);
}

at::Tensor kv_quant_sparse_flash_attention_causal(const at::Tensor &q, const c10::optional<at::Tensor> &rope,
                                                  const at::Tensor &kv, const at::Tensor &ids, const at::Tensor &table,
                                                  const at::Tensor &qlens, const at::Tensor &lens, double scale)
{
    // A split of a single Q576 allocation can be consumed without either copy.
    if (rope && !q.is_contiguous() && !rope->is_contiguous() && q.dim() == 3 && rope->dim() == 3 &&
        q.scalar_type() == at::kBFloat16 && rope->scalar_type() == q.scalar_type() && q.size(2) == 512 &&
        rope->size(2) == 64 && q.size(0) == rope->size(0) && q.size(1) == rope->size(1) &&
        q.strides() == rope->strides() && q.stride(2) == 1 && q.stride(1) == 576 && q.stride(0) == q.size(1) * 576 &&
        q.storage_offset() + 512 == rope->storage_offset() && q.is_alias_of(*rope)) {
        auto combined = q.as_strided({q.size(0), q.size(1), 576}, q.strides());
        return std::get<0>(packed_impl(combined, c10::nullopt, kv, ids, table, qlens, lens, scale, false, 3, true));
    }
    return std::get<0>(packed_impl(q, rope, kv, ids, table, qlens, lens, scale, false, 3, true));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "kv_quant_sparse_flash_attention_causal(Tensor query, Tensor? query_rope, Tensor packed_kv, Tensor "
        "sparse_indices, Tensor "
        "block_table, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, float scale_value) -> Tensor");
    m.def(
        "sgl_sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, "
        "float scale_value, *, Tensor? block_table=None, Tensor? actual_seq_lengths_query=None, "
        "Tensor? actual_seq_lengths_kv=None, Tensor? query_rope=None, Tensor? key_rope=None, "
        "int sparse_block_size=1, str layout_query='BSND', str layout_kv='BSND', int sparse_mode=3, "
        "int pre_tokens=9223372036854775807, int next_tokens=9223372036854775807, "
        "int attention_mode=2, bool return_softmax_lse=False) "
        "-> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)");
    m.def(
        "kv_quant_sparse_flash_attention(Tensor query, Tensor? query_rope, Tensor packed_kv, "
        "Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_kv, float scale_value, *, bool return_softmax_lse=True, int sparse_mode=0) "
        "-> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("kv_quant_sparse_flash_attention_causal", &kv_quant_sparse_flash_attention_causal);
    m.impl("sgl_sparse_flash_attention", &sgl_sparse_flash_attention);
    m.impl("kv_quant_sparse_flash_attention", &sgl_kv_quant_sparse_flash_attention);
}
