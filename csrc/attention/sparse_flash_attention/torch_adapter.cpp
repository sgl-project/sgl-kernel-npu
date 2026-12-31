// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

// Framework bridge for the migrated sparse flash attention operator. Validation
// and output shapes mirror the legacy Host wrapper; all computation stays in the
// copied Device kernel.

#include "aclnn_runtime.h"
#include "aclnn_sgl_sparse_flash_attention.h"
#include "op_kernel/sparse_flash_attention_tiling_data.h"

#include <c10/core/DeviceGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUWorkspaceAllocator.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>

#include <array>
#include <limits>
#include <string>
#include <tuple>
#include <utility>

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

// Snapshot metadata before enqueueing. The caller may resize or transpose a
// tensor before RunOpApiV2 builds its ACLNN descriptor on the queue thread.
struct TensorView {
    c10::Storage storage;
    at::DimVector sizes;
    at::DimVector strides;
    void *data = nullptr;
    aclDataType dtype = ACL_DT_UNDEFINED;

    void set(const at::Tensor &tensor)
    {
        storage = tensor.storage();
        sizes = tensor.sizes();
        strides = tensor.strides();
        data = tensor.data_ptr();
        dtype = ToAclType(tensor);
    }

    aclTensor *descriptor() const
    {
        if (dtype == ACL_DT_UNDEFINED) {
            return nullptr;
        }
        auto *desc = aclCreateTensor(sizes.data(), sizes.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, sizes.data(),
                                     sizes.size(), data);
        TORCH_CHECK(desc, "aclCreateTensor failed: ", aclGetRecentErrMsg());
        return desc;
    }
};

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

// The ACLNN descriptors below use ACL_FORMAT_ND, including the LSE outputs.
at::Tensor EmptyND(at::IntArrayRef shape, const at::TensorOptions &options)
{
    return at_npu::native::OpPreparation::apply_tensor_without_format(shape, options);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> MakeOutputs(const at::Tensor &query, const at::Tensor &key,
                                                           c10::string_view layout_query, c10::string_view layout_kv,
                                                           bool return_softmax_lse, bool fp32_out)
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

    const auto output_options = fp32_out ? query.options().dtype(at::kFloat) : query.options();
    at::Tensor attention_out;
    at::Tensor softmax_max;
    at::Tensor softmax_sum;
    if (query_layout == "TND") {
        TORCH_CHECK(query.dim() == kTndDimensions, "query must be 3D for TND layout, but got ", query.dim(),
                    " dimensions");
        attention_out = EmptyND(query.sizes(), output_options);
        if (return_softmax_lse) {
            TORCH_CHECK(key.dim() >= kTndDimensions,
                        "key must have at least 3 dimensions when return_softmax_lse is enabled");
            const int64_t kv_heads = kv_layout == "PA_BSND" ? key.size(2) : key.size(1);
            TORCH_CHECK(kv_heads > 0 && query.size(1) % kv_heads == 0,
                        "query head count must be divisible by KV head count");
            const std::array<int64_t, 3> softmax_shape = {kv_heads, query.size(0), query.size(1) / kv_heads};
            softmax_max = EmptyND(softmax_shape, query.options().dtype(at::kFloat));
            softmax_sum = EmptyND(softmax_shape, query.options().dtype(at::kFloat));
        }
    } else {
        TORCH_CHECK(query.dim() == kBsndDimensions, "query must be 4D for BSND layout, but got ", query.dim(),
                    " dimensions");
        attention_out = EmptyND(query.sizes(), output_options);
        if (return_softmax_lse) {
            TORCH_CHECK(key.dim() >= kBsndDimensions,
                        "key must have at least 4 dimensions when return_softmax_lse is enabled");
            const int64_t kv_heads = key.size(2);
            TORCH_CHECK(kv_heads > 0 && query.size(2) % kv_heads == 0,
                        "query head count must be divisible by KV head count");
            const std::array<int64_t, 4> softmax_shape = {query.size(0), kv_heads, query.size(1),
                                                          query.size(2) / kv_heads};
            softmax_max = EmptyND(softmax_shape, query.options().dtype(at::kFloat));
            softmax_sum = EmptyND(softmax_shape, query.options().dtype(at::kFloat));
        }
    }

    if (!return_softmax_lse) {
        // Keep a valid data pointer for ACLNN while exposing the legacy empty output.
        softmax_max = EmptyND({1}, query.options().dtype(at::kFloat)).narrow(0, 0, 0);
        softmax_sum = EmptyND({1}, query.options().dtype(at::kFloat)).narrow(0, 0, 0);
    }
    return {attention_out, softmax_max, softmax_sum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sparse_flash_attention_impl(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &sparse_indices,
    double scale_value, const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query, const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope, const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv, int64_t sparse_mode, int64_t pre_tokens,
    int64_t next_tokens, int64_t attention_mode, bool return_softmax_lse, bool return_fp32_out, bool packedKv)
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

    std::string query_layout(layout_query);
    std::string kv_layout(layout_kv);
    const c10::DeviceGuard deviceGuard(query_input.device());
    TORCH_CHECK(!return_fp32_out || (!packedKv && query_input.scalar_type() == at::kBFloat16),
                "return_fp32_out requires BF16 query and KV inputs with unpacked KV");
    at::Tensor attention_out, softmax_max, softmax_sum;
    if (packedKv && !return_softmax_lse &&
        (sparse_mode == 3 || (key_input.scalar_type() == at::kByte && key_input.size(3) == kSfaPackedKvNoRopeBytes))) {
        auto options = query_input.options();
        attention_out = EmptyND({query_input.size(0), query_input.size(1), kSfaPackedKvLatentDim}, options);
        softmax_max = EmptyND({0}, options.dtype(at::kFloat));
        softmax_sum = EmptyND({0}, options.dtype(at::kFloat));
    } else {
        std::tie(attention_out, softmax_max, softmax_sum) =
            MakeOutputs(query_input, key_input, query_layout, kv_layout, return_softmax_lse, return_fp32_out);
    }

    static auto workspaceQuery = reinterpret_cast<decltype(&aclnnSglSparseFlashAttentionGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglSparseFlashAttentionGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglSparseFlashAttention)>(
        sgl_cann::op_api_symbol("aclnnSglSparseFlashAttention"));

    using MemFn = void (*)(void *, bool);
    static const auto init =
        reinterpret_cast<int (*)(void *, bool)>(sgl_cann::try_op_api_symbol("InitHugeMemThreadLocal"));
    static const auto uninit = reinterpret_cast<MemFn>(sgl_cann::try_op_api_symbol("UnInitHugeMemThreadLocal"));
    static const auto release = reinterpret_cast<MemFn>(sgl_cann::try_op_api_symbol("ReleaseHugeMem"));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    auto optionalPtr = [](const c10::optional<at::Tensor> &t) { return t ? &*t : nullptr; };
    const at::Tensor *args[] = {&query_input,
                                &key_input,
                                &value_input,
                                &sparse_indices_input,
                                optionalPtr(block_table_input),
                                optionalPtr(actual_seq_lengths_query_input),
                                optionalPtr(actual_seq_lengths_kv_input),
                                optionalPtr(query_rope_input),
                                optionalPtr(key_rope_input),
                                &attention_out,
                                &softmax_max,
                                &softmax_sum};
    constexpr size_t numArgs = std::size(args);
    auto views = std::make_shared<std::array<TensorView, numArgs>>();
    for (size_t i = 0; i < numArgs; ++i) {
        if (args[i]) {
            (*views)[i].set(*args[i]);
        }
    }

    // Scope ACLNN temporary allocations to one submission on the queue thread.
    auto launch = [=]() mutable -> int {
        const bool useArena = init && uninit && release;
        if (useArena) {
            init(nullptr, false);
        }
        std::array<aclTensor *, numArgs> desc{};
        auto cleanup = c10::make_scope_exit([&] {
            for (auto *tensor : desc) {
                if (tensor) {
                    aclDestroyTensor(tensor);
                }
            }
            if (useArena) {
                release(nullptr, false);
                uninit(nullptr, false);
            }
        });
        for (size_t i = 0; i < desc.size(); ++i) {
            desc[i] = (*views)[i].descriptor();
        }
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        const auto &[query, key, value, sparse, blockTable, queryLens, keyLens, queryRope, keyRope, output, softmaxMax,
                     softmaxSum] = desc;
        const auto status =
            workspaceQuery(query, key, value, sparse, blockTable, queryLens, keyLens, queryRope, keyRope,
                           static_cast<float>(scale_value), sparse_block_size, query_layout.data(), kv_layout.data(),
                           sparse_mode, pre_tokens, next_tokens, attention_mode, return_softmax_lse, return_fp32_out,
                           output, softmaxMax, softmaxSum, &workspaceSize, &executor);
        TORCH_CHECK(status == ACL_SUCCESS, "sparse_flash_attention workspace query failed: ", aclGetRecentErrMsg());
        TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                    "ACLNN workspace size exceeds the Tensor allocation limit");

        at::Tensor workspace;
        if (workspaceSize) {
            workspace = at_npu::native::allocate_workspace(workspaceSize, aclStream);
        }
        const auto result =
            execute(workspaceSize ? workspace.storage().data_ptr().get() : nullptr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "sparse_flash_attention ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApiV2("aclnnSglSparseFlashAttention", std::move(launch));
    return {attention_out, softmax_max, softmax_sum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &sparse_indices,
    double scale_value, const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query, const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope, const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv, int64_t sparse_mode, int64_t pre_tokens,
    int64_t next_tokens, int64_t attention_mode, bool return_softmax_lse, bool return_fp32_out)
{
    return sparse_flash_attention_impl(query, key, value, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, query_rope, key_rope,
                                       sparse_block_size, layout_query, layout_kv, sparse_mode, pre_tokens, next_tokens,
                                       attention_mode, return_softmax_lse, return_fp32_out, false);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sgl_kv_quant_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &packed_kv,
    const at::Tensor &sparse_indices, const at::Tensor &block_table, const at::Tensor &actual_seq_lengths_query,
    const at::Tensor &actual_seq_lengths_kv, double scale_value, bool return_softmax_lse, int64_t sparse_mode)
{
    const bool fp8 =
        packed_kv.scalar_type() == at::kByte || (sparse_mode == 3 && packed_kv.scalar_type() == at::kFloat8_e4m3fn);
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1, "Expected NPU query");
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && query.dim() == 3 && query.size(2) == kSfaPackedKvLatentDim,
                "packed sparse attention requires BF16 query [tokens, heads, ", kSfaPackedKvLatentDim, "]");
    TORCH_CHECK(query_rope.dim() == 3 && query_rope.size(0) == query.size(0) && query_rope.size(1) == query.size(1) &&
                    (query_rope.size(2) == 0 || query_rope.size(2) == kSfaPackedKvRopeDim),
                "query_rope must match query with a last dimension of 0 or ", kSfaPackedKvRopeDim);
    TORCH_CHECK(query_rope.scalar_type() == query.scalar_type() && query_rope.device() == query.device(),
                "query_rope dtype and device must match query");
    const bool hasRope = query_rope.size(2) != 0;
    TORCH_CHECK(sparse_mode == 0 || (sparse_mode == 3 && hasRope && fp8),
                "packed sparse_mode=3 requires FP8 KV with RoPE on A5");
    const auto rowBytes = hasRope ? kSfaPackedKvBytes : kSfaPackedKvNoRopeBytes;
    TORCH_CHECK((fp8 || packed_kv.scalar_type() == at::kChar) && packed_kv.dim() == 4 && packed_kv.size(2) == 1 &&
                    packed_kv.size(3) == rowBytes,
                "packed KV must be uint8 (E4M3) or int8 [pages, page_size, 1, ", rowBytes, "]");
    const c10::DeviceGuard deviceGuard(query.device());
    auto q = query;
    c10::optional<at::Tensor> rope = query_rope;
    if (!hasRope) {
        // The Cube consumes separate latent and RoPE tensors even with 528-byte KV.
        rope = at::zeros({query.size(0), query.size(1), kSfaPackedKvRopeDim}, query.options());
    } else if (sparse_mode == 3 && !return_softmax_lse && query.strides() == query_rope.strides() &&
               query.stride(2) == 1 && query.stride(1) == kSfaPackedKvDequantizedDim &&
               query.stride(0) == query.size(1) * kSfaPackedKvDequantizedDim &&
               query.storage_offset() + kSfaPackedKvLatentDim == query_rope.storage_offset() &&
               query.is_alias_of(query_rope)) {
        // Adjacent views of a contiguous Q576 can share the same Cube load.
        q = query.as_strided({query.size(0), query.size(1), kSfaPackedKvDequantizedDim}, query.strides());
        rope = c10::nullopt;
    }
    return sparse_flash_attention_impl(q, packed_kv, packed_kv, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, rope, c10::nullopt, 1, "TND",
                                       "PA_BSND", sparse_mode, INT64_MAX, INT64_MAX, 2, return_softmax_lse, false, true);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "sgl_sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, "
        "float scale_value, *, Tensor? block_table=None, Tensor? actual_seq_lengths_query=None, "
        "Tensor? actual_seq_lengths_kv=None, Tensor? query_rope=None, Tensor? key_rope=None, "
        "int sparse_block_size=1, str layout_query='BSND', str layout_kv='BSND', int sparse_mode=3, "
        "int pre_tokens=9223372036854775807, int next_tokens=9223372036854775807, "
        "int attention_mode=2, bool return_softmax_lse=False, bool return_fp32_out=False) "
        "-> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)");
    m.def(
        "kv_quant_sparse_flash_attention(Tensor query, Tensor query_rope, Tensor packed_kv, "
        "Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_kv, float scale_value, *, bool return_softmax_lse=True, int sparse_mode=0) "
        "-> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_sparse_flash_attention", &sgl_sparse_flash_attention);
    m.impl("kv_quant_sparse_flash_attention", &sgl_kv_quant_sparse_flash_attention);
}
