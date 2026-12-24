/**
 * Copyright (c) 2026 Duet contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHUNK_KDA_MIXED_GEOMETRY_H
#define CHUNK_KDA_MIXED_GEOMETRY_H

#include <cstdint>

namespace KdaMixedGeometry {
inline constexpr int Chunk = 64;
inline constexpr int Dim = 128;
inline constexpr int ScoreRows = 32;
inline constexpr int ScoreBands = Chunk / ScoreRows;
inline constexpr int ScoreModeWords = 8;

// Calibrated fixed vs V-dependent weights for SequenceVSlice on arch22 (910_9362):
// alpha/beta ~= 0.911 (48% of recurrent step cost is V-independent shared loads & sync).
inline constexpr uint64_t FixedCostWeight = 9;
inline constexpr uint64_t VDepCostWeight = 10;
inline constexpr uint64_t CostScale = 4;

struct MixedVPlan {
    int64_t baseOwners;
    int64_t baseVSplits;
    int64_t tailVSplits;
};

inline constexpr uint64_t RecurrentWaveCost(int64_t s)
{
    return CostScale * FixedCostWeight + (CostScale * VDepCostWeight) / static_cast<uint64_t>(s);
}

// Selects uniform or two-tier hybrid per-owner V-splits.
// Hybrid splits full waves of `blocks` owners at s=1 (zero redundant shared loads)
// and splits only the remainder wave across s in {2, 4}.
inline constexpr MixedVPlan SelectMixedVPlan(uint64_t owners, uint64_t blocks, int64_t vDim)
{
    if (vDim != Dim || owners == 0 || blocks == 0) {
        return {static_cast<int64_t>(owners), 1, 1};
    }
    MixedVPlan best{static_cast<int64_t>(owners), 1, 1};
    uint64_t bestCost = ((owners + blocks - 1) / blocks) * RecurrentWaveCost(1);
    const int64_t candidates[2] = {2, 4};
    for (int64_t s : candidates) {
        const uint64_t tasks = owners * static_cast<uint64_t>(s);
        const uint64_t waves = (tasks + blocks - 1) / blocks;
        const uint64_t cost = waves * RecurrentWaveCost(s);
        if (cost < bestCost) {
            bestCost = cost;
            best = {static_cast<int64_t>(owners), s, s};
        }
    }
    const uint64_t fullWaves = owners / blocks;
    const uint64_t rem = owners % blocks;
    if (fullWaves > 0 && rem > 0) {
        const int64_t baseOwners = static_cast<int64_t>(fullWaves * blocks);
        for (int64_t ts : candidates) {
            const uint64_t tailWaves = (rem * static_cast<uint64_t>(ts) + blocks - 1) / blocks;
            const uint64_t cost = fullWaves * RecurrentWaveCost(1) + tailWaves * RecurrentWaveCost(ts);
            if (cost < bestCost) {
                bestCost = cost;
                best = {baseOwners, 1, ts};
            }
        }
    }
    return best;
}

inline constexpr int64_t SelectVSplits(uint64_t owners, uint64_t blocks, int64_t vDim)
{
    return SelectMixedVPlan(owners, blocks, vDim).baseVSplits;
}

inline constexpr uint64_t WorkspaceBytes(uint64_t groups, uint64_t owners, uint64_t blocks, uint64_t sequences)
{
    const uint64_t rows = groups * Chunk;
    // Reserve aligned storage for both chunkPrefix and seqOrder int32 metadata arrays.
    const uint64_t prefixBytes = 2 * ((sequences + 8) / 8) * 32;
    return prefixBytes +
           sizeof(uint16_t) * (rows * ((10 + ScoreBands) * Dim + 2 * Chunk) + owners * (Dim * Dim + Chunk * Dim) +
                               blocks * Chunk * Chunk) +
           sizeof(float) * (rows * (4 * Chunk + 1) + blocks * Chunk * Chunk + groups * (Dim + ScoreModeWords) +
                            owners * (Dim * Dim + 2 * Chunk * Dim));
}

inline constexpr int BatchCount(int waves)
{
    return waves >= 9 ? 3 : (waves >= 4 ? 2 : 1);
}
}  // namespace KdaMixedGeometry

#endif
