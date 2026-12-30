/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

// Specialization of CANN ops-transformer MLA Prolog V3 SplitN for Ascend 950.
#ifndef EVENT_ID0
#define EVENT_ID0 0
#endif
#ifndef EVENT_ID1
#define EVENT_ID1 1
#endif
#ifndef EVENT_ID2
#define EVENT_ID2 2
#endif
#ifndef EVENT_ID3
#define EVENT_ID3 3
#endif
#ifndef EVENT_ID4
#define EVENT_ID4 4
#endif
#ifndef EVENT_ID5
#define EVENT_ID5 5
#endif
#ifndef EVENT_ID6
#define EVENT_ID6 6
#endif
#ifndef EVENT_ID7
#define EVENT_ID7 7
#endif

#include "kernel_mla_prolog_split_n_arch35.h"

extern "C" __global__ __aicore__ void sgl_packed_mla_prolog(GM_ADDR tokenX, GM_ADDR weightDq, GM_ADDR weightUqQr,
                                                            GM_ADDR weightUk, GM_ADDR weightDkvKr, GM_ADDR gammaCq,
                                                            GM_ADDR gammaCkv, GM_ADDR sin, GM_ADDR cos, GM_ADDR cache,
                                                            GM_ADDR cacheIndex, GM_ADDR scaleX, GM_ADDR scaleDq,
                                                            GM_ADDR scaleUqQr, GM_ADDR scaleDkvKr, GM_ADDR cacheRef,
                                                            GM_ADDR query, GM_ADDR queryRope, GM_ADDR queryNorm,
                                                            GM_ADDR queryNormScale, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(optiling::MlaPrologTilingData);
    GET_TILING_DATA(data, tiling);
    constexpr int overflowBit = 60;
    const auto saved = AscendC::GetCtrlSpr<overflowBit, overflowBit>();
    AscendC::SetCtrlSpr<overflowBit, overflowBit>(0);
    AscendC::TPipe pipe;
    using Projection = PackedMlaProlog::PackedProjection<DTYPE_TOKEN_X, DTYPE_WEIGHT_UQ_QR>;
    PackedMlaProlog::MlaPrologVecS1CubS2<Projection> op(&pipe, &data, &data.baseParams);
    op.Init(tokenX, weightDq, weightUqQr, weightUk, weightDkvKr, gammaCq, gammaCkv, sin, cos, cacheRef, cacheIndex,
            scaleX, scaleDq, scaleUqQr, scaleDkvKr, query, queryRope, queryNorm, queryNormScale,
            GetUserWorkspace(workspace));
    op.Process();
    AscendC::SetCtrlSpr<overflowBit, overflowBit>(saved);
}
