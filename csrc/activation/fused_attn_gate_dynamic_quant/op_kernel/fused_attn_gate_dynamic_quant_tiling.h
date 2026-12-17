// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#pragma once

#include <cstdint>

namespace optiling {

constexpr uint32_t ATTN_GATE_MAX_WIDTH = 8192u;

struct SglFusedAttnGateDynamicQuantTilingData {
    uint32_t rows;
    uint32_t numHeads;
    uint32_t headDim;
    uint32_t gateRowStride;
    uint32_t gateHeadStride;
    uint32_t attnDtype;  // 0: bf16, 1: fp16
    uint32_t gateDtype;  // 0: bf16, 1: fp16
};

static_assert(sizeof(SglFusedAttnGateDynamicQuantTilingData) == 7 * sizeof(uint32_t),
              "Host and Kernel must share the seven-field tiling layout");

}  // namespace optiling
