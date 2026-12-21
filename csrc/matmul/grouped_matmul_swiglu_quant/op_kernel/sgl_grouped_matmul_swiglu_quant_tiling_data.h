/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace SGL_GROUPED_MATMUL_SWIGLU_QUANT {

struct GMMSwigluBaseParams {
    uint32_t groupNum;
    uint32_t coreNum;
    uint32_t K;
    uint32_t N;
    uint32_t M;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t mLimit;
    uint32_t workSpaceOffset1;
    uint32_t workSpaceOffset2;
    uint32_t quantGroupNum;
    float limited;
};

struct GMMSwiglu {
    uint32_t maxProcessRowNum;
    uint32_t groupListLen;
    uint32_t tokenLen;
};

using AscendC::tiling::TCubeTiling;
struct GMMSwigluQuantTilingData {
    GMMSwigluBaseParams gmmSwigluBaseParams;
    GMMSwiglu gmmSwiglu;
    TCubeTiling mmTilingData;
};

} // namespace SGL_GROUPED_MATMUL_SWIGLU_QUANT
