/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "kernel_operator.h"
#include "fia_tiling_data_noquant_gqa.h"

using namespace optiling;
#include "fia_kernel_noquant_mla.h"

using namespace BaseApi;
using namespace AscendC;

template <bool flashDecode>
__aicore__ inline void RunPackedMlaDecode(GM_ADDR query, GM_ADDR queryRope, GM_ADDR kvCache, GM_ADDR blockTable,
                                          GM_ADDR seqLens, GM_ADDR attentionOut, GM_ADDR workspace, GM_ADDR meta,
                                          const NoQuantTilingArch35* base)
{
    using Cube = BaseApi::FANoQuantMlaBlockCube<bfloat16_t, float>;
    using Vec = BaseApi::FANoQuantMlaBlockVec<bfloat16_t, float, bfloat16_t, flashDecode>;
    using Reduce = BaseApi::FiaBlockVecFlashDecode<bfloat16_t, float, bfloat16_t>;
    fa_base_matmul::ResetIdCounter();
    TPipe pipe;
    BaseApi::FlashAttentionNoQuantMlaKernel<Cube, Vec, Reduce> op;
    op.Init(query, queryRope, kvCache, blockTable, seqLens, attentionOut, workspace, meta, base, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void sgl_packed_mla_decode(
    GM_ADDR query, GM_ADDR queryRope, GM_ADDR kvCache, GM_ADDR blockTable, GM_ADDR seqLens,
    GM_ADDR attentionOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FusedInferAttentionScoreTilingData);
    GET_TILING_DATA_MEMBER(FusedInferAttentionScoreTilingData, baseTiling, base, tiling);
    GM_ADDR meta = tiling + offsetof(FusedInferAttentionScoreTilingData, fiaMetaData);
    if (base.fiaWorkspaceParams.accumOutSize > 0) {
        RunPackedMlaDecode<true>(query, queryRope, kvCache, blockTable, seqLens, attentionOut,
                                 GetUserWorkspace(workspace), meta, &base);
    } else {
        RunPackedMlaDecode<false>(query, queryRope, kvCache, blockTable, seqLens, attentionOut,
                                  nullptr, meta, &base);
    }
}
