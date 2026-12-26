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

#include "../../op_kernel/arch22/mixed/chunk_kda_mixed_geometry.h"
#include "../../op_kernel/chunk_kda_fwd_tiling_data.h"
#include <climits>
#include <cstdint>

namespace optiling::arch22 {

inline void ConfigureChunkKdaFwdMixedArch22(bool isAscend950, ChunkKdaFwdTilingData &td, uint64_t &userWorkspace)
{
    constexpr uint64_t align = 512;
    const auto alignWorkspace = [](uint64_t bytes) { return (bytes + align - 1) / align * align; };

    const uint64_t fwdHTaskCount =
        static_cast<uint64_t>(td.isVarLen ? td.seqNum : td.batch) * static_cast<uint64_t>(td.vHeadNum);
    const uint64_t tokenHeads =
        static_cast<uint64_t>(td.batch) * static_cast<uint64_t>(td.vHeadNum) * static_cast<uint64_t>(td.seqlen);
    const uint32_t blockDim = static_cast<uint32_t>(td.prepareUsedCoreNum);

    const uint64_t maxChunks = static_cast<uint64_t>(td.seqlen + KdaMixedGeometry::Chunk - 1) / KdaMixedGeometry::Chunk;
    const uint64_t chunkHeadTasks = td.isVarLen
                                        ? static_cast<uint64_t>(td.totalChunks) * static_cast<uint64_t>(td.vHeadNum)
                                        : fwdHTaskCount * maxChunks;
    const bool fitsMixedSchedule =
        td.batch > 0 && td.seqlen > 0 && td.seqNum > 0 && td.totalChunks > 0 && (!td.isVarLen || td.batch == 1) &&
        static_cast<uint64_t>(td.batch) * static_cast<uint64_t>(td.seqlen) <=
            static_cast<uint64_t>(INT32_MAX - 2 * KdaMixedGeometry::Chunk) &&
        chunkHeadTasks <= static_cast<uint64_t>(INT32_MAX) - 8 * static_cast<uint64_t>(blockDim);
    // Shape/dtype-gated arch22 mixed Cube/Vector fast path for chunk=64, K/V in [16, 128]
    // (multiple of 16), v_heads <= 128 (e.g., GLM-5.3-Flash, Kimi-Linear).
    const bool useMixedArch22 = !isAscend950 && td.chunkSize == KdaMixedGeometry::Chunk && td.kHeadDim >= 16 &&
                                td.kHeadDim <= KdaMixedGeometry::Dim && (td.kHeadDim % 16 == 0) && td.vHeadDim >= 16 &&
                                td.vHeadDim <= KdaMixedGeometry::Dim && (td.vHeadDim % 16 == 0) && td.vHeadNum <= 128 &&
                                fitsMixedSchedule;
    if (!useMixedArch22) {
        return;
    }

    const bool precomputeGate = td.useGateInKernel || (td.gateDataType != 2) || td.storeGk;
    const bool extended = precomputeGate || (td.betaDataType != 0) || td.storeW || td.storeU || td.storeQG ||
                          td.storeKg || td.storeVNew || td.storeH;
    const uint64_t waves =
        (chunkHeadTasks + static_cast<uint64_t>(blockDim) * 2 - 1) / (static_cast<uint64_t>(blockDim) * 2);
    td.useMixedArch22 = true;
    td.mixedExtended = extended;
    td.mixedPrecomputedGate = precomputeGate;
    td.mixedBf16Beta = (td.betaDataType != 0);
    td.mixedChunksPerSequence = td.isVarLen ? td.totalChunks : static_cast<int64_t>(maxChunks);
    td.mixedBatches = KdaMixedGeometry::BatchCount(static_cast<int>(waves));
    const auto vPlan = KdaMixedGeometry::SelectMixedVPlan(fwdHTaskCount, blockDim, td.vHeadDim);
    td.mixedVSplits = vPlan.baseVSplits;
    td.mixedBaseOwners = vPlan.baseOwners;
    td.mixedTailVSplits = vPlan.tailVSplits;
    uint64_t mixedWs =
        alignWorkspace(KdaMixedGeometry::WorkspaceBytes(chunkHeadTasks, blockDim, static_cast<uint64_t>(td.seqNum)));
    if (precomputeGate && !td.storeGk) {
        const uint64_t gkBytes = tokenHeads * static_cast<uint64_t>(td.kHeadDim) * sizeof(float);
        const uint64_t offset = alignWorkspace(mixedWs);
        td.mixedGatePrefixOffset = static_cast<int64_t>(offset);
        mixedWs = alignWorkspace(offset + gkBytes);
    }
    userWorkspace = mixedWs;
}

}  // namespace optiling::arch22
