/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "aclnn_runtime.h"
#include "aclnn_sgl_packed_mla_decode.h"
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <array>
#include <cmath>
#include <limits>
#include <memory>

namespace {
at::Tensor Decode(const at::Tensor &query, const at::Tensor &queryRope, const at::Tensor &kvCache,
                  const at::Tensor &blockTable, at::IntArrayRef seqLens, double scale)
{
    const c10::DeviceGuard guard(query.device());
    const auto device = query.device();
    for (const auto *t : {&query, &queryRope, &kvCache, &blockTable}) {
        TORCH_CHECK(t->device() == device && t->is_contiguous(), "packed MLA requires contiguous tensors on one NPU");
    }
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && queryRope.scalar_type() == at::kBFloat16 &&
                kvCache.scalar_type() == at::kBFloat16, "query, query_rope and kv_cache must be BF16");
    TORCH_CHECK(query.dim() == 4 && query.size(0) > 0 && query.size(1) == 1 && query.size(2) > 0 &&
                query.size(2) <= 128 && query.size(3) == 512, "expected query [B,1,H,512], 1 <= H <= 128");
    const auto batch = query.size(0);
    TORCH_CHECK(queryRope.dim() == 4 && queryRope.size(0) == batch && queryRope.size(1) == 1 &&
                queryRope.size(2) == query.size(2) && queryRope.size(3) == 64, "expected query_rope [B,1,H,64]");
    TORCH_CHECK(((kvCache.dim() == 3 && kvCache.size(1) == 128) ||
                 (kvCache.dim() == 4 && ((kvCache.size(1) == 128 && kvCache.size(2) == 1) ||
                                         (kvCache.size(1) == 1 && kvCache.size(2) == 128)))) &&
                kvCache.size(0) > 0 && kvCache.size(-1) == 576,
                "expected cache [P,128,576], [P,128,1,576] or [P,1,128,576]");
    TORCH_CHECK(blockTable.scalar_type() == at::kInt && blockTable.dim() == 2 && blockTable.size(0) == batch &&
                blockTable.size(1) > 0 && blockTable.size(1) <= INT32_MAX / 128, "expected INT32 block_table [B,L]");
    TORCH_CHECK(seqLens.size() == static_cast<size_t>(batch), "expected one sequence length per request");
    for (const auto len : seqLens) {
        TORCH_CHECK(len > 0 && len <= blockTable.size(1) * 128, "invalid sequence length ", len);
    }
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "invalid scale_value");

    static auto getWorkspace = reinterpret_cast<decltype(&aclnnSglPackedMlaDecodeGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglPackedMlaDecodeGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglPackedMlaDecode)>(
        sgl_cann::op_api_symbol("aclnnSglPackedMlaDecode"));

    auto output = at::empty_like(query);
    std::array<std::shared_ptr<aclTensor>, 5> desc{
        sgl_cann::tensor_descriptor(query, ACL_BF16), sgl_cann::tensor_descriptor(queryRope, ACL_BF16),
        sgl_cann::tensor_descriptor(kvCache, ACL_BF16), sgl_cann::tensor_descriptor(blockTable, ACL_INT32),
        sgl_cann::tensor_descriptor(output, ACL_BF16)};
    auto lengths = std::shared_ptr<aclIntArray>(aclCreateIntArray(seqLens.data(), seqLens.size()), aclDestroyIntArray);
    TORCH_CHECK(lengths, "cannot create sequence length array");
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = getWorkspace(desc[0].get(), desc[1].get(), desc[2].get(), desc[3].get(), lengths.get(),
                                     static_cast<float>(scale), desc[4].get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS && executor, "packed MLA tiling failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "workspace too large");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, query.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // Keep inputs, descriptors and workspace alive until the queued command runs.
    std::array<at::Tensor, 5> tensors{query, queryRope, kvCache, blockTable, output};
    auto launch = [tensors, desc, lengths, workspace, bytes, executor, stream]() -> int {
        const auto rc = execute(bytes ? workspace.data_ptr() : nullptr, bytes, executor, stream);
        TORCH_CHECK(rc == ACL_SUCCESS, "packed MLA decode failed: ", aclGetRecentErrMsg());
        return rc;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglPackedMlaDecode", launch);
    return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sgl_packed_mla_decode(Tensor query, Tensor query_rope, Tensor kv_cache, Tensor block_table, "
          "int[] seq_lens, float scale_value) -> Tensor");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_packed_mla_decode", &Decode);
}
