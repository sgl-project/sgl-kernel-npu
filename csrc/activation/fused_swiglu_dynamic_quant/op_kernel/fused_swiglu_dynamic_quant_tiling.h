// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#pragma once

#include <cstdint>

namespace optiling {

constexpr uint32_t SWIGLU_QUANT_MIN_ALIGN = 128u;
constexpr uint32_t SWIGLU_QUANT_MAX_HALF_WIDTH = 18432u;

struct SglFusedSwigluDynamicQuantTilingData {
    uint32_t rows;
    uint32_t halfWidth;
    uint32_t tile;
    uint32_t xDtype;  // 0: bf16, 1: fp16
};

static_assert(sizeof(SglFusedSwigluDynamicQuantTilingData) == 4 * sizeof(uint32_t),
              "Host and Kernel must share the four-field tiling layout");

}  // namespace optiling
