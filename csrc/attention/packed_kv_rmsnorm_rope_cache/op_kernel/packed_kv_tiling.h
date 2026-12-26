/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#pragma once

#include <cstdint>

namespace optiling {
struct PackedKvTiling {
    int64_t batchSize;
    int64_t seqLength;
    int64_t blockFactor;
    int64_t ubFactor;
    int64_t cacheRowLimit;
    float epsilon;
    uint32_t cosSinNeedBrc;
    uint32_t isOutputKv;
    uint32_t reserved;
};
static_assert(sizeof(PackedKvTiling) == 56, "Host and kernel tiling layouts must match");
}  // namespace optiling
