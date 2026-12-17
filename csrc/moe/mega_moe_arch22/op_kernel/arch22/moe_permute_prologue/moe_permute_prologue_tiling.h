/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_permute_prologue_tiling.h
 * \brief 发送侧 chunk Permute Prologue 的 host tiling。
 */

#ifndef MC2_MOE_PERMUTE_PROLOGUE_TILING_H
#define MC2_MOE_PERMUTE_PROLOGUE_TILING_H

#include <cstdint>
#include <cstddef>

namespace Mc2Tiling {

constexpr int64_t MEGA_MOE_PERMUTE_CHUNK = 1024;

namespace MegaMoeCompactIndex {
constexpr uint32_t MAX_EP_WORLD_SIZE = 16;  // 16：支持的 EP rank 数上限。
constexpr uint32_t MAX_TOPK = 8;            // 8：非 Batched Dispatch 每 token 的路由数上限。
constexpr uint32_t MAX_ROUTE_ROWS = 4096;   // 4096：非 Batched Dispatch 的 token 数乘以 TopK 的上限。
constexpr uint32_t BATCHED_MAX_TOKENS = 128 * 1024;  // 128 × 1024：Batched Dispatch 每 rank 的 token 上限。
constexpr uint32_t BATCHED_MAX_EXPERTS = 512;        // 512：Batched Dispatch 的全局专家数上限。
constexpr uint32_t COMPACT_MAX_EXPERTS = 1024;       // 1024：非 Batched Dispatch 的全局专家数上限。
constexpr uint32_t BATCHED_MAX_TOPK = 10;            // 10：Batched Dispatch 支持的最大每 token 路由数。
constexpr uint32_t ROUTE_SLOT_BITS = 17;  // 17：低位保存 chunk 内路由槽号，高位保存来源 rank。
constexpr uint32_t L1_TILE_M = 128;       // 128：GMM 的 L1 行 tile 高度，分块写回要求至少一块。
constexpr uint32_t L1_TILE_N = 256;       // 256：Combine 分块写回的列块宽度。

static_assert(MAX_ROUTE_ROWS <= MEGA_MOE_PERMUTE_CHUNK * MAX_TOPK);
}  // namespace MegaMoeCompactIndex

// host 侧 TilingBase：推导 workspace
// expandedX 行步长 rowStride 由 kernel 侧 MoePermutePrologue 按 ElementDst
// 模板类型推导（int8 → hidden+512，其余 → hidden），host 无需下发。
class MoePermutePrologueTilingBase
{
public:
    uint64_t workspaceSize_ = 0;

    // 供上层 mega_moe tiling 调用的统一入口
    bool DoTiling(int64_t m, int64_t topK, int64_t expertNumIn)
    {
        numTokens_ = m;
        topK_ = topK;
        expertNum_ = expertNumIn;

        // workspace
        workspaceSize_ = CalcWorkspaceSize();

        return true;
    }

private:
    // workspace: expandedRowIdx 全量 + preSumBeforeRank/cumsumMM 元数据 + 16MB 余量
    uint64_t CalcWorkspaceSize() const
    {
        constexpr size_t METADATA_ARRAY_COUNT = 2U;                                     // preSumBeforeRank + cumsumMM
        size_t metadataWs = static_cast<size_t>(numTokens_) * topK_ * sizeof(int32_t);  // expandedRowIdx 全量
        metadataWs +=
            static_cast<size_t>(expertNum_) * sizeof(int32_t) * METADATA_ARRAY_COUNT;  // preSumBeforeRank + cumsumMM
        constexpr size_t RESERVED_16MB = 16U * 1024U * 1024U;
        return static_cast<uint64_t>(metadataWs + RESERVED_16MB);
    }

    int64_t numTokens_ = 0;
    int64_t topK_ = 0;
    int64_t expertNum_ = 0;
};

}  // namespace Mc2Tiling

#endif  // MC2_MOE_PERMUTE_PROLOGUE_TILING_H
