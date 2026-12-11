/**
 * Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
 *
 * \file mega_moe_a3.cpp
 * \brief mega_moe_a3 kernel entry (Atlas A3, arch 2201).
 *
 * Inputs
 *   0 context           int32[N]   provider symmetric-buffer context (Mc2MoeContext)
 *   1 x                 bf16[cap, H]
 *   2 topk_ids          int32[cap, K]
 *   3 topk_weights      fp32[cap, K]
 *   4 weight1           E x int8 raw bytes, fractal NZ of [H, 2I]
 *   5 weight2           E x int8 raw bytes, fractal NZ of [I, H]
 *   6 scale1            E x fp32[2I] per-channel dequant scales of weight1
 *   7 scale2            E x fp32[H]  per-channel dequant scales of weight2
 *   8 x_active_mask     int8[cap], optional
 *   9 epoch             int32[1] persistent call counter of the communicator
 *  10 time_out          int64[16, 128], optional phase cycle stamps
 * Outputs
 *   0 y                 bf16[cap, H]
 *   1 expert_token_nums int32[E]
 */

#include "kernel_operator.h"
#include "mega_moe_a3_tiling_data.h"
#include "mega_moe_a3_kernel.h"

using namespace AscendC;
using optiling::MegaMoeA3TilingData;

extern "C" __global__ __aicore__ void sgl_mega_moe_a3(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds,
                                                      GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
                                                      GM_ADDR scale1, GM_ADDR scale2, GM_ADDR xActiveMask,
                                                      GM_ADDR epoch, GM_ADDR timeOut, GM_ADDR y, GM_ADDR tokenNums,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MegaMoeA3TilingData);
    GET_TILING_DATA_WITH_STRUCT(MegaMoeA3TilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    AscendCUtils::SetOverflow(1);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    mega_moe_a3::MegaMoeA3 op(context, x, topkIds, topkWeights, weight1, weight2, scale1, scale2, xActiveMask, epoch, timeOut,
                              y, tokenNums, userWs, &tilingData, &pipe);
    if ASCEND_IS_AIC {
        op.ProcessAic();
    } else {
        op.ProcessAiv();
    }
}
