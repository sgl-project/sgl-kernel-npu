// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#pragma once

#include <cstdint>

namespace optiling {

struct GatherStridedBlockTableTilingData {
    uint32_t maxReqs;
    uint32_t reqStride;
    uint32_t bs;
    uint32_t totalOutRows;
    uint32_t maxSeqPages;
    uint32_t outCols;
    uint32_t pageShift;
    uint32_t isIdxI64;
};

}  // namespace optiling
