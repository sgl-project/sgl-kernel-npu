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

inline constexpr int64_t SelectVSplits(uint64_t owners, uint64_t blocks, int64_t vDim)
{
    if (vDim != Dim || owners == 0 || blocks == 0) {
        return 1;
    }
    int64_t bestS = 1;
    uint64_t bestWaves = (owners + blocks - 1) / blocks;
    const int64_t candidates[2] = {2, 4};
    for (int64_t s : candidates) {
        const uint64_t tasks = owners * static_cast<uint64_t>(s);
        const uint64_t waves = (tasks + blocks - 1) / blocks;
        if (waves * static_cast<uint64_t>(bestS) < bestWaves * static_cast<uint64_t>(s)) {
            bestWaves = waves;
            bestS = s;
        }
    }
    return bestS;
}

inline constexpr uint64_t WorkspaceBytes(uint64_t groups, uint64_t owners, uint64_t blocks, uint64_t sequences)
{
    const uint64_t rows = groups * Chunk;
    const uint64_t prefixBytes = ((sequences + 8) / 8) * 32;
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
