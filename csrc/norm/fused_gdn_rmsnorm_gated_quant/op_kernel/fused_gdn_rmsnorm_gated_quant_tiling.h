// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#pragma once

#include <cstdint>

namespace optiling {

constexpr uint32_t GDN_NORM_HEAD_DIM = 128u;
constexpr uint32_t GDN_NORM_MAX_HEADS = 48u;

struct SglFusedGdnRmsnormGatedQuantTilingData {
    uint32_t rows;
    uint32_t numHeads;
    uint32_t xRowStride;
    uint32_t zRowStride;
    uint32_t xDtype;     // 0: bf16, 1: fp16
    uint32_t zDtype;     // 0: bf16, 1: fp16
    uint32_t wDtype;     // 0: bf16, 1: fp16, 2: fp32
    uint32_t isSigmoid;  // 0: swish/silu, 1: sigmoid
    float eps;
    float inScale;
};

static_assert(sizeof(SglFusedGdnRmsnormGatedQuantTilingData) == 10 * sizeof(uint32_t),
              "Host and Kernel must share the ten-field tiling layout");

}  // namespace optiling
