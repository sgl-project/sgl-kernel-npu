/**
 * Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
 *
 * \file torch_adapter.cpp
 * \brief torch.ops.npu.mega_moe_a3: ACLNN bridge of the A3 fused MoE kernel.
 *
 * The expert weights stay in their fractal-NZ storage. The host describes each
 * of them as a flat int8 buffer and passes the logical sizes as attributes, so
 * the adapter never depends on the NPU format tag of a tensor.
 */

#include "aclnn_runtime.h"
#include "aclnn_sgl_mega_moe_a3.h"
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <c10/core/DeviceGuard.h>
#include <array>
#include <dlfcn.h>
#include <memory>
#include <vector>

namespace {

using TensorPtr = std::shared_ptr<aclTensor>;

// Describes `tensor` as one flat buffer of `dtype` (one element per byte).
TensorPtr FlatBytesDescriptor(const at::Tensor& tensor, aclDataType dtype)
{
    const int64_t bytes = static_cast<int64_t>(tensor.storage().nbytes());
    TORCH_CHECK(bytes % 8 == 0 || dtype == ACL_INT8, "mega_moe_a3: unexpected tensor byte length ", bytes);
    const int64_t sizes[1] = {dtype == ACL_INT8 ? bytes : bytes / 4};
    const int64_t strides[1] = {1};
    aclTensor* desc = aclCreateTensor(sizes, 1, dtype, strides, 0, ACL_FORMAT_ND, sizes, 1, tensor.data_ptr());
    TORCH_CHECK(desc != nullptr, "mega_moe_a3: aclCreateTensor failed: ", aclGetRecentErrMsg());
    return TensorPtr(desc, [](aclTensor* value) { aclDestroyTensor(value); });
}

std::unique_ptr<aclTensorList, int (*)(const aclTensorList*)> MakeTensorList(const std::vector<TensorPtr>& items)
{
    std::vector<const aclTensor*> raw;
    raw.reserve(items.size());
    for (const auto& item : items) {
        raw.push_back(item.get());
    }
    aclTensorList* list = aclCreateTensorList(raw.data(), raw.size());
    TORCH_CHECK(list != nullptr, "mega_moe_a3: aclCreateTensorList failed: ", aclGetRecentErrMsg());
    // aclDestroyTensorList is resolved like the CANN torch extensions do, so the
    // build does not depend on its presence in the installed headers.
    using Destroy = int (*)(const aclTensorList*);
    static Destroy destroy = []() -> Destroy { return reinterpret_cast<Destroy>(dlsym(RTLD_DEFAULT, "aclDestroyTensorList")); }();
    auto deleter = [](aclTensorList* value) {
        using Destroy = int (*)(const aclTensorList*);
        Destroy destroy = reinterpret_cast<Destroy>(dlsym(RTLD_DEFAULT, "aclDestroyTensorList"));
        if (destroy != nullptr) {
            destroy(value);
        }
    };
    (void)destroy;
    return std::unique_ptr<aclTensorList, void (*)(aclTensorList*)>(list, deleter);
}

void CheckList(const at::TensorList& list, int64_t expected, at::ScalarType dtype, const char* name)
{
    TORCH_CHECK(static_cast<int64_t>(list.size()) == expected, "mega_moe_a3: ", name, " must have ", expected,
                " tensors, got ", list.size());
    for (const auto& tensor : list) {
        TORCH_CHECK(tensor.scalar_type() == dtype, "mega_moe_a3: ", name, " must be ", dtype);
        TORCH_CHECK(tensor.is_contiguous(), "mega_moe_a3: ", name, " must be contiguous");
        TORCH_CHECK(tensor.device().is_npu(), "mega_moe_a3: ", name, " must be an NPU tensor");
    }
}

std::tuple<at::Tensor, at::Tensor> mega_moe_a3(
    const at::Tensor& context, const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_weights,
    const at::TensorList& weight1, const at::TensorList& weight2, const at::TensorList& scale1,
    const at::TensorList& scale2, const c10::optional<at::Tensor>& x_active_mask, const at::Tensor& epoch,
    const c10::optional<at::Tensor>& time_out, int64_t num_experts, int64_t ep_world_size, int64_t ccl_buffer_size, int64_t num_max_tokens_per_rank,
    int64_t activation, double clamp, double alpha, double beta, int64_t timing)
{
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "mega_moe_a3: x must be a contiguous [tokens, hidden] bf16 tensor");
    const int64_t cap = x.size(0);
    const int64_t hidden = x.size(1);
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous() && topk_ids.size(0) == cap &&
                    topk_ids.dim() == 2,
                "mega_moe_a3: topk_ids must be contiguous int32 [tokens, topk]");
    TORCH_CHECK(topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous() &&
                    topk_weights.sizes() == topk_ids.sizes(),
                "mega_moe_a3: topk_weights must be contiguous fp32 [tokens, topk]");
    TORCH_CHECK(context.scalar_type() == at::kInt && context.is_contiguous() && context.numel() >= 18,
                "mega_moe_a3: context must be a contiguous int32 tensor of at least 18 elements");
    TORCH_CHECK(epoch.scalar_type() == at::kInt && epoch.is_contiguous() && epoch.numel() == 1,
                "mega_moe_a3: epoch must be a contiguous int32 tensor with one element");
    TORCH_CHECK(!time_out.has_value() || (time_out->scalar_type() == at::kLong && time_out->is_contiguous() &&
                                          time_out->numel() == 16 * 128),
                "mega_moe_a3: time_out must be a contiguous int64[16, 128] tensor");
    const int64_t experts = static_cast<int64_t>(weight1.size());
    TORCH_CHECK(experts >= 1 && num_experts == experts * ep_world_size && ep_world_size >= 2 && cap >= 1,
                "mega_moe_a3: num_experts must equal experts_per_rank * ep_world_size");
    TORCH_CHECK(cap == num_max_tokens_per_rank, "mega_moe_a3: x rows must equal num_max_tokens_per_rank");
    TORCH_CHECK(x_active_mask.has_value() == false || (x_active_mask->scalar_type() == at::kChar &&
                                                        x_active_mask->is_contiguous() &&
                                                        x_active_mask->numel() == cap),
                "mega_moe_a3: x_active_mask must be a contiguous int8 [tokens] tensor");
    CheckList(weight1, experts, at::kChar, "weight1");
    CheckList(weight2, experts, at::kChar, "weight2");
    CheckList(scale1, experts, at::kFloat, "scale1");
    CheckList(scale2, experts, at::kFloat, "scale2");
    for (int64_t e = 0; e < experts; ++e) {
        // weight1[e] is NZ of [hidden, 2 * inter], weight2[e] is NZ of [inter, hidden].
        const int64_t bytes1 = static_cast<int64_t>(weight1[e].storage().nbytes());
        const int64_t bytes2 = static_cast<int64_t>(weight2[e].storage().nbytes());
        TORCH_CHECK(bytes1 % hidden == 0 && scale1[e].numel() == bytes1 / hidden && (bytes1 / hidden) % 2 == 0,
                    "mega_moe_a3: scale1 length does not match weight1");
        const int64_t inter = bytes1 / hidden / 2;
        TORCH_CHECK(bytes2 == (inter + 15) / 16 * 16 * hidden && scale2[e].numel() == hidden,
                    "mega_moe_a3: weight2 / scale2 shapes do not match weight1");
    }

    const c10::DeviceGuard guard(x.device());
    at::Tensor y = at::empty({cap, hidden}, x.options());
    at::Tensor token_nums = at::empty({experts}, x.options().dtype(at::kInt));
    if (cap == 0) {
        return std::make_tuple(y, token_nums);
    }

    std::vector<TensorPtr> w1;
    std::vector<TensorPtr> w2;
    std::vector<TensorPtr> s1;
    std::vector<TensorPtr> s2;
    w1.reserve(experts);
    w2.reserve(experts);
    s1.reserve(experts);
    s2.reserve(experts);
    for (int64_t e = 0; e < experts; ++e) {
        w1.push_back(FlatBytesDescriptor(weight1[e], ACL_INT8));
        w2.push_back(FlatBytesDescriptor(weight2[e], ACL_INT8));
        s1.push_back(FlatBytesDescriptor(scale1[e], ACL_FLOAT));
        s2.push_back(FlatBytesDescriptor(scale2[e], ACL_FLOAT));
    }
    auto w1List = MakeTensorList(w1);
    auto w2List = MakeTensorList(w2);
    auto s1List = MakeTensorList(s1);
    auto s2List = MakeTensorList(s2);

    TensorPtr mask;
    if (x_active_mask.has_value()) {
        mask = sgl_cann::tensor_descriptor(*x_active_mask, ACL_INT8);
    }
    TensorPtr ctxDesc = sgl_cann::tensor_descriptor(context, ACL_INT32);
    TensorPtr xDesc = sgl_cann::tensor_descriptor(x, ACL_BF16);
    TensorPtr idsDesc = sgl_cann::tensor_descriptor(topk_ids, ACL_INT32);
    TensorPtr wDesc = sgl_cann::tensor_descriptor(topk_weights, ACL_FLOAT);
    TensorPtr epochDesc = sgl_cann::tensor_descriptor(epoch, ACL_INT32);
    TensorPtr timeDesc;
    if (time_out.has_value()) {
        timeDesc = sgl_cann::tensor_descriptor(*time_out, ACL_INT64);
    }
    TensorPtr yDesc = sgl_cann::tensor_descriptor(y, ACL_BF16);
    TensorPtr numsDesc = sgl_cann::tensor_descriptor(token_nums, ACL_INT32);

    static auto query = reinterpret_cast<decltype(&aclnnSglMegaMoeA3GetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglMegaMoeA3GetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnSglMegaMoeA3)>(sgl_cann::op_api_symbol("aclnnSglMegaMoeA3"));
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    auto status = query(ctxDesc.get(), xDesc.get(), idsDesc.get(), wDesc.get(), w1List.get(), w2List.get(),
                        s1List.get(), s2List.get(), mask.get(), epochDesc.get(), timeDesc.get(), num_experts,
                        ep_world_size,
                        ccl_buffer_size, num_max_tokens_per_rank, activation, clamp, alpha, beta, timing,
                        yDesc.get(),
                        numsDesc.get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "mega_moe_a3: workspace query failed (unsupported shape?): ",
                aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= INT64_MAX, "mega_moe_a3: workspace exceeds tensor allocation limit");
    auto ws = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream();
    auto launch = [ws, bytes, executor, stream]() -> int {
        auto result = execute(bytes ? ws.data_ptr() : nullptr, bytes, executor, stream.stream(false));
        TORCH_CHECK(result == ACL_SUCCESS, "mega_moe_a3: execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    if (c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::Active) {
        TORCH_CHECK(stream.stream() != nullptr, "mega_moe_a3: failed to drain the host task queue");
        launch();
    } else {
        at_npu::native::OpCommand::RunOpApi("aclnnSglMegaMoeA3", launch);
    }
    return std::make_tuple(y, token_nums);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mega_moe_a3(Tensor context, Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor[] weight1, "
        "Tensor[] weight2, Tensor[] scale1, Tensor[] scale2, Tensor? x_active_mask, Tensor epoch, "
        "Tensor? time_out, int num_experts, "
        "int ep_world_size, int ccl_buffer_size, int num_max_tokens_per_rank, int activation, float clamp, "
        "float alpha, float beta, int timing) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mega_moe_a3", &mega_moe_a3);
}
