/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sgl_grouped_matmul_swiglu_quant.cpp
 * \brief
 */
#include "sgl_grouped_matmul_swiglu_quant_kernel.h"
#include "grouped_matmul_swiglu_pipeline.h"
#include "sgl_grouped_matmul_swiglu_quant_utils_kernel.h"
#include <typeinfo>
#include "sgl_grouped_matmul_swiglu_quant_split_ws.h"
using namespace AscendC;
using namespace matmul;
using namespace SGL_GROUPED_MATMUL_SWIGLU_QUANT;

#define GMM_CV_SPLIT_IMP(computeClass, dtypeWeightScale, sync) \
    do { \
        using xType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_X, false>; \
        using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, DTYPE_WEIGHT, false>; \
        using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>; \
        using matmulType = MMImplTypeStatic<xType, weightType, yType>; \
        matmulType::MT mm; \
        if ASCEND_IS_AIC { \
            mm.SetSubBlockIdx(0); \
            mm.Init(&tilingData.mmTilingData, &tPipe); \
        } \
        computeClass<matmulType, sync, dtypeWeightScale> computeOp(mm); \
        computeOp.Init(x, weight, weightScale, xScale, groupList, y, yScale, user1, &tilingData.gmmSwigluBaseParams, \
                       &tilingData.mmTilingData, &tilingData.gmmSwiglu, &tPipe); \
        computeOp.Process(); \
    } while (0)

#define GMM_CV_SPLIT_IMP_A8W4_MSD(computeClass, aFormat) \
    do { \
        using xType = MatmulType<TPosition::GM, aFormat, int4b_t, false>; \
        using weightType = MatmulType<TPosition::GM, CubeFormat::NZ, int4b_t, false>; \
        using yType = MatmulType<TPosition::GM, CubeFormat::ND, half, false>; \
        using matmulType = MMImplType<xType, weightType, yType>; \
        matmulType::MT mm; \
        if ASCEND_IS_AIC { \
            mm.SetSubBlockIdx(0); \
            mm.Init(&tilingData.mmTilingData); \
        } \
        computeClass<matmulType> op(mm, &tilingData.gmmSwigluBaseParams, &tilingData.gmmSwiglu, &tPipe); \
        op.Init(x, weight, weightScale, xScale, weightAssistanceMatrix, groupList, y, yScale, user1); \
        op.Process(); \
    } while (0)

extern "C" __global__ __aicore__ void sgl_grouped_matmul_swiglu_quant(GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale,
                                                                  GM_ADDR xScale, GM_ADDR weightAssistanceMatrix,
                                                                  GM_ADDR groupList, GM_ADDR y, GM_ADDR yScale,
                                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GMMSwigluQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(GMMSwigluQuantTilingData, tilingData, tiling);
    TPipe tPipe;
    AscendCUtils::SetOverflow(1);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR user1 = GetUserWorkspace(workspace);
#if defined(GMM_SWIGLU_QUANT_A8W8)
    if (TILING_KEY_IS(0)) {
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP(GMMSwigluCompute, DTYPE_WEIGHT_SCALE, false);
    } else if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP(GMMSwigluSplitWorkSpaceCompute, DTYPE_WEIGHT_SCALE, false);
    }
#elif defined(GMM_SWIGLU_QUANT_A8W4_MSD)
    if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP_A8W4_MSD(GMMSwigluQuantPipelineSchedule, CubeFormat::ND);
    } else if (TILING_KEY_IS(6)) {
        KERNEL_TASK_TYPE(6, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP_A8W4_MSD(GMMSwigluQuantPipelineSchedule, CubeFormat::NZ);
    }
#endif
}
