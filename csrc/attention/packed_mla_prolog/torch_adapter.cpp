/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "aclnn_runtime.h"
#include "aclnn_sgl_packed_mla_prolog.h"

#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <array>
#include <limits>
#include <tuple>

namespace
{
using Tensor = at::Tensor;
using Desc = std::shared_ptr<aclTensor>;
using OptionalTensor = c10::optional<Tensor>;

Desc NzWeight(const Tensor& weight, aclDataType dtype)
{
    TORCH_CHECK(at_npu::native::get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ,
                "packed MLA projection weights must already be FRACTAL_NZ");
    const auto storage = at_npu::native::get_npu_storage_sizes(weight);
    TORCH_CHECK(storage.size() == 4 && weight.storage_offset() == 0 && weight.stride(1) == 1 &&
                    weight.stride(0) == weight.size(1),
                "expected a whole rank-two NZ weight");
    auto* desc = aclCreateTensor(weight.sizes().data(), weight.dim(), dtype, weight.strides().data(), 0,
                                 ACL_FORMAT_FRACTAL_NZ, storage.data(), storage.size(), weight.data_ptr());
    TORCH_CHECK(desc, "packed MLA NZ descriptor failed: ", aclGetRecentErrMsg());
    return {desc, [](aclTensor* v) { aclDestroyTensor(v); }};
}

std::tuple<Tensor, Tensor, Tensor, OptionalTensor> PackedMlaProlog(
    const Tensor& x, const Tensor& dq, const Tensor& uqQr, const Tensor& uk, const Tensor& dkvKr, const Tensor& gammaCq,
    const Tensor& gammaCkv, const Tensor& sin, const Tensor& cos, const Tensor& cache, const Tensor& index,
    const OptionalTensor& sx, const OptionalTensor& sdq, const OptionalTensor& suqQr, const OptionalTensor& sdkvKr,
    double epsCq, double epsCkv, double scaleQ, double scaleKv)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "packed MLA requires NPU tensors");
    const c10::DeviceGuard guard(x.device());
    constexpr auto fp8 = at::kFloat8_e4m3fn;
    constexpr auto e8 = at::kFloat8_e8m0fnu;
    constexpr auto bf = at::kBFloat16;
    const auto xType = x.scalar_type();
    const auto qbType = uqQr.scalar_type();
    const bool mx = xType == fp8;
    TORCH_CHECK((xType == bf && qbType == bf) || ((xType == bf || xType == at::kChar) && qbType == at::kChar) ||
                    (mx && qbType == fp8),
                "expected (token_x, weight_uq_qr) types BF16/BF16, BF16/INT8, INT8/INT8 or MXFP8/MXFP8");
    TORCH_CHECK(gammaCq.dim() == 1 && gammaCq.numel() > 0, "expected a nonempty RMSNorm vector");

    // ACLNN has a fixed 15-input ABI. Unused descriptors reference a single
    // existing BF16 element and are never dereferenced by these specializations.
    const auto unused = xType == bf ? gammaCq.narrow(0, 0, 1) : Tensor();
    auto scale = [&](const OptionalTensor& arg, bool required, const char* name) {
        TORCH_CHECK(arg.has_value() == required, name, required ? " is required" : " must be None");
        return required ? *arg : unused;
    };
    const std::array<Tensor, 15> inputs{
        x, dq, uqQr, uk, dkvKr, gammaCq, gammaCkv, sin, cos, cache, index,
        scale(sx, xType != bf, "dequant_scale_x"),
        scale(sdq, xType != bf, "dequant_scale_w_dq"),
        scale(suqQr, qbType != bf, "dequant_scale_w_uq_qr"),
        scale(sdkvKr, xType != bf, "dequant_scale_w_dkv_kr")};
    const auto xScaleType = xType == bf ? bf : (mx ? e8 : at::kFloat);
    const auto qbScaleType = qbType == bf ? bf : (mx ? e8 : at::kFloat);
    const std::array<at::ScalarType, 15> expected{
        xType, xType, qbType, bf, xType, bf, bf, bf, bf, bf, at::kLong,
        xScaleType, xScaleType, qbScaleType, xScaleType};
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& v = inputs[i];
        TORCH_CHECK(v.device() == x.device() && v.scalar_type() == expected[i], "packed MLA input ", i, " must be on ",
                    x.device(), " with dtype ", expected[i]);
        if (i != 9) {
            at::assert_no_overlap(cache, v);
            TORCH_CHECK(v.is_contiguous(), "packed MLA input ", i, " must be contiguous");
        }
    }
    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.numel() > 0 && uk.dim() == 3 && gammaCkv.dim() == 1 &&
                    gammaCkv.numel() == 512,
                "expected token_x [T,H] or [B,S,H], weight_uk [N,D,512] and RMSNorm weights");
    const auto hidden = x.size(-1), rank = gammaCq.size(0), heads = uk.size(0), dim = uk.size(1);
    const int64_t tokens = x.numel() / hidden;
    TORCH_CHECK((hidden == 6144 && rank == 2048 && dim == 192) || (hidden == 7168 && rank == 1536 && dim == 128),
                "unsupported packed MLA hidden/rank/Qc dimensions");
    TORCH_CHECK(heads > 0 && heads <= 128 && uk.size(2) == 512 && tokens <= INT32_MAX, "invalid MLA shape");
    const int64_t qWidth = heads * (dim + 64);
    auto matrix = [](const Tensor& v, int64_t m, int64_t n) {
        return v.dim() == 2 && v.size(0) == m && v.size(1) == n;
    };
    TORCH_CHECK(matrix(dq, hidden, rank) && matrix(uqQr, rank, qWidth) && matrix(dkvKr, hidden, 576),
                "invalid packed MLA NZ weight shapes");
    if (mx) {
        TORCH_CHECK(matrix(*sx, tokens, hidden / 32) && matrix(*sdq, rank, hidden / 32) &&
                        matrix(*suqQr, qWidth, rank / 32) && matrix(*sdkvKr, 576, hidden / 32),
                    "MXFP8 scales must be [T,H/32], [R,H/32], [W,R/32] and [576,H/32]");
    } else if (qbType == at::kChar) {
        TORCH_CHECK(matrix(*suqQr, 1, qWidth), "INT8 weight_uq_qr scale must be [1,N*(D+64)]");
        if (xType == at::kChar) {
            TORCH_CHECK(matrix(*sx, tokens, 1) && matrix(*sdq, 1, rank) && matrix(*sdkvKr, 1, 576),
                        "INT8 activation, weight_dq and weight_dkv_kr scales must be [T,1], [1,R] and [1,576]");
        }
    }
    TORCH_CHECK(sin.numel() == tokens * 64 && cos.sizes() == sin.sizes() && sin.size(-1) == 64 &&
                    index.numel() == tokens,
                "expected 64 rotary values and one slot per token");
    TORCH_CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(1) > 0 && cache.size(2) == 1 &&
                    cache.size(3) == 576 && cache.stride(3) == 1 && cache.stride(1) == 576 &&
                    cache.stride(0) >= cache.size(1) * 576,
                "expected packed BF16 [pages,page_size,1,576] with only page padding allowed");

    // Describe only the reachable span. The kernel computes page * stride + row * 576.
    const auto span = (cache.size(0) - 1) * cache.stride(0) + cache.size(1) * 576;
    const auto cacheStorage = cache.as_strided({span}, {1});
    auto query = at::empty({tokens, heads, 512}, x.options().dtype(bf));
    auto rope = at::empty({tokens, heads, 64}, x.options().dtype(bf));
    auto norm = at::empty({tokens, rank}, x.options().dtype(qbType));
    auto normScale = at::empty({tokens, mx ? rank / 32 : 1}, x.options().dtype(mx ? e8 : at::kFloat));
    const auto nd = sgl_cann::tensor_descriptor;
    const auto xAcl = xType == bf ? ACL_BF16 : (mx ? ACL_FLOAT8_E4M3FN : ACL_INT8);
    const auto qbAcl = qbType == bf ? ACL_BF16 : (mx ? ACL_FLOAT8_E4M3FN : ACL_INT8);
    const auto scaleAcl = mx ? ACL_FLOAT8_E8M0 : ACL_FLOAT;
    const auto xScaleAcl = xType == bf ? ACL_BF16 : scaleAcl;
    const auto qbScaleAcl = qbType == bf ? ACL_BF16 : scaleAcl;
    std::array<Desc, 19> d{nd(x.view({tokens, hidden}), xAcl),
                           NzWeight(dq, xAcl),
                           NzWeight(uqQr, qbAcl),
                           nd(uk, ACL_BF16),
                           NzWeight(dkvKr, xAcl),
                           nd(gammaCq, ACL_BF16),
                           nd(gammaCkv, ACL_BF16),
                           nd(sin.view({tokens, 64}), ACL_BF16),
                           nd(cos.view({tokens, 64}), ACL_BF16),
                           nd(cacheStorage, ACL_BF16),
                           nd(index.view({tokens}), ACL_INT64),
                           nd(inputs[11], xScaleAcl),
                           nd(inputs[12], xScaleAcl),
                           nd(inputs[13], qbScaleAcl),
                           nd(inputs[14], xScaleAcl),
                           nd(query, ACL_BF16),
                           nd(rope, ACL_BF16),
                           nd(norm, qbAcl),
                           nd(normScale, scaleAcl)};

    static auto getWorkspace = reinterpret_cast<decltype(&aclnnSglPackedMlaPrologGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglPackedMlaPrologGetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnSglPackedMlaProlog)>(sgl_cann::op_api_symbol("aclnnSglPackedMlaProlog"));
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    const auto status = getWorkspace(
        d[0].get(), d[1].get(), d[2].get(), d[3].get(), d[4].get(), d[5].get(), d[6].get(), d[7].get(), d[8].get(),
        d[9].get(), d[10].get(), d[11].get(), d[12].get(), d[13].get(), d[14].get(), static_cast<float>(epsCq),
        static_cast<float>(epsCkv), static_cast<float>(scaleQ), static_cast<float>(scaleKv), cache.size(1),
        cache.stride(0), d[15].get(), d[16].get(), d[17].get(), d[18].get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "packed MLA workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "packed MLA workspace too large");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [inputs, query, rope, norm, normScale, d, workspace, bytes, executor, stream]() -> int {
        const auto result = execute(bytes ? workspace.data_ptr() : nullptr, bytes, executor, stream);
        TORCH_CHECK(result == ACL_SUCCESS, "packed MLA execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglPackedMlaProlog", launch);
    if (x.dim() == 3) {
        query = query.view({x.size(0), x.size(1), heads, 512});
        rope = rope.view({x.size(0), x.size(1), heads, 64});
        norm = norm.view({x.size(0), x.size(1), rank});
    }
    return {query, rope, norm, qbType == bf ? OptionalTensor{} : OptionalTensor{normScale}};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sgl_packed_mla_prolog(Tensor token_x, Tensor weight_dq, Tensor weight_uq_qr, "
          "Tensor weight_uk, Tensor weight_dkv_kr, Tensor rmsnorm_gamma_cq, Tensor rmsnorm_gamma_ckv, "
          "Tensor rope_sin, Tensor rope_cos, Tensor(a!) kv_cache, Tensor cache_index, "
          "Tensor? dequant_scale_x=None, Tensor? dequant_scale_w_dq=None, Tensor? dequant_scale_w_uq_qr=None, "
          "Tensor? dequant_scale_w_dkv_kr=None, *, float rmsnorm_epsilon_cq=1e-5, float rmsnorm_epsilon_ckv=1e-5, "
          "float qc_qr_scale=1., float kc_scale=1.) -> (Tensor, Tensor, Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_packed_mla_prolog", &PackedMlaProlog);
}
