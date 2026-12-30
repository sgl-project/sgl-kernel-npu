/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "packed_kv_kernel.h"

extern "C" __global__ __aicore__ void sgl_packed_kv_rmsnorm_rope_cache(
    GM_ADDR kv, GM_ADDR gamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR index, GM_ADDR cache,
    GM_ADDR cacheRef, GM_ADDR kRope, GM_ADDR cKv, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(optiling::PackedKvTiling);
    GET_TILING_DATA(data, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t overflowBit = 60;
    auto original = AscendC::GetCtrlSpr<overflowBit, overflowBit>();
    AscendC::SetCtrlSpr<overflowBit, overflowBit>(0);
    AscendC::TPipe pipe;
    PackedKv::PackedKvKernel op(&pipe, &data);
    op.Init(kv, gamma, cos, sin, index, cacheRef, kRope, cKv);
    op.Process();
    AscendC::SetCtrlSpr<overflowBit, overflowBit>(original);
}
