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

namespace optiling
{
struct MlaPrologBaseParams {
    uint32_t tokenSize;
    uint32_t stepBatchSize;
    uint32_t vectorBlockNum;
    uint32_t headSizeX;
    uint32_t headSizeCq;
    uint32_t headSizeCkv;
    uint32_t headSizeQc;
    uint32_t headSizeQr;
    uint32_t headSizeKr;
    uint32_t dimHeadSizeQc;
    uint32_t dimHeadRope;
    uint32_t numHeadSize;
    uint32_t blockSize;
    uint32_t blockNum;
    uint32_t dtileSize;
    uint32_t queryNormFlag;
    uint32_t mm1BlockNum;
    uint32_t mm2BlockNum;
    uint32_t mm3BlockNum;
    uint32_t mm4BlockNum;
    uint32_t mm1SingleCoreN;
    uint32_t mm2SingleCoreN;
    uint32_t mm3SingleCoreN;
    uint32_t mm4SingleCoreBatch;
    uint64_t kvCacheStride0;
    float reciprocalCq;
    float reciprocalCkv;
    float epsilonCq;
    float epsilonCkv;
    float qcQrScale;
    float kcScale;
    uint16_t isQcQrScaleEnable;
    uint16_t isKcScaleEnable;
};

struct MlaPrologTilingData {
    MlaPrologBaseParams baseParams;
};
} // namespace optiling
