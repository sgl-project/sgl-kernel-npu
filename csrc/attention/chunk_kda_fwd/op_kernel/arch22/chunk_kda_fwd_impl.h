/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "../chunk_kda_fwd_common.h"
#include "mixed/chunk_kda_mixed_device.h"

namespace KdaForward::arch22 {

template <typename TilingData>
__aicore__ inline KdaMixedArch22::MixedChunkKdaShape MakeMixedShape(const TilingData &tiling)
{
    const int tokens = static_cast<int>(tiling.batch * tiling.seqlen);
    const int sequences = static_cast<int>(tiling.isVarLen ? tiling.seqNum : tiling.batch);
    const int heads = static_cast<int>(tiling.vHeadNum);
    const int blocks = static_cast<int>(tiling.prepareUsedCoreNum);
    const int chunks = static_cast<int>(tiling.mixedChunksPerSequence);
    const int groups = static_cast<int>(heads * (tiling.isVarLen ? tiling.totalChunks : sequences * chunks));
    const int waves = (groups + blocks * 2 - 1) / (blocks * 2);
    const int batches = static_cast<int>(tiling.mixedBatches);
    const auto layout = tiling.isVarLen ? (tiling.inputSequenceMajor ? KdaMixedArch22::MixedInputLayout::TND
                                                                     : KdaMixedArch22::MixedInputLayout::NTD)
                                        : (tiling.inputSequenceMajor ? KdaMixedArch22::MixedInputLayout::BSND
                                                                     : KdaMixedArch22::MixedInputLayout::BNSD);
    return {
        tokens,
        heads,
        sequences,
        chunks,
        blocks,
        groups,
        batches,
        (waves + batches - 1) / batches,
        static_cast<int>(tiling.qHeadNum),
        static_cast<int>(tiling.kHeadDim),
        static_cast<int>(tiling.vHeadDim),
        static_cast<int>(tiling.mixedVSplits),
        static_cast<int>(tiling.mixedBaseOwners),
        static_cast<int>(tiling.mixedTailVSplits),
        tiling.scale,
        layout,
        tiling.hasInitialState,
        tiling.storeFinalState,
        true,
        tiling.mixedPrecomputedGate,
        tiling.mixedBf16Beta,
        static_cast<int>(tiling.totalChunks),
        tiling.isVarLen && sequences > 1,
    };
}

template <typename TilingData>
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
                           GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg, GM_ADDR kg,
                           GM_ADDR w, GM_ADDR u, GM_ADDR vNew, GM_ADDR h, GM_ADDR attnOut, GM_ADDR finalState,
                           GM_ADDR gk, GM_ADDR userWorkspace, const TilingData &tiling)
{
    if (!tiling.mixedExtended) {
        KdaMixedArch22::RunMixedChunkKda<bfloat16_t, false>(q, k, v, g, beta, cuSeqlens, initialState, aqk, akk,
                                                            attnOut, finalState, userWorkspace, MakeMixedShape(tiling));
        return;
    }
    GM_ADDR gate = g;
    if (tiling.mixedPrecomputedGate) {
        gate = tiling.storeGk ? gk : userWorkspace + tiling.mixedGatePrefixOffset;
        KdaForward::RunGateCumsum(g, aLog, dtBias, cuSeqlens, gate, tiling);
        AscendC::SyncAll<false>();
    }
    const KdaMixedArch22::MixedChunkKdaOutputs extra{tiling.storeQG ? qg : nullptr,     tiling.storeKg ? kg : nullptr,
                                                     tiling.storeW ? w : nullptr,       tiling.storeU ? u : nullptr,
                                                     tiling.storeVNew ? vNew : nullptr, tiling.storeH ? h : nullptr};
    KdaMixedArch22::RunMixedChunkKda<bfloat16_t, true>(q, k, v, gate, beta, cuSeqlens, initialState, aqk, akk, attnOut,
                                                       finalState, userWorkspace, MakeMixedShape(tiling), extra);
}

}  // namespace KdaForward::arch22
