// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#pragma once

#include <cstdint>

namespace optiling {

constexpr uint32_t kMoeActiveMaxTiles = 2048u;
constexpr uint32_t kMoeActiveHdrWords = 8u;
constexpr uint32_t kMoeActiveTotalHdrWords = kMoeActiveHdrWords + kMoeActiveMaxTiles;
constexpr uint32_t kMoeActiveMaxSlotCols = 2560u;

struct MoeW8a8ActiveGroupedMatmulTilingData {
    uint32_t stage;
    uint32_t totalRows;
    uint32_t numExperts;
    uint32_t k13Dim;
    uint32_t k2Dim;
    uint32_t n2Dim;
    uint32_t isCumsumInput;
    uint32_t isInt64GroupList;
    uint32_t mTileSize;
    uint32_t fullRowMinTiles;
};

}  // namespace optiling
