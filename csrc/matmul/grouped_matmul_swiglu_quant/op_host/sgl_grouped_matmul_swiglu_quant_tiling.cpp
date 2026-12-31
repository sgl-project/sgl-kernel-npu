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
 * \file sgl_grouped_matmul_swiglu_quant_tiling.cpp
 * \brief
 */
#include "sgl_grouped_matmul_swiglu_quant_tiling.h"
#include "../op_kernel/sgl_grouped_matmul_swiglu_quant_tiling_data.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include <cstring>

using namespace ge;
using namespace AscendC;
using namespace SglGroupedMatmulSwigluQuantTiling;
using SGL_GROUPED_MATMUL_SWIGLU_QUANT::GMMSwigluQuantTilingData;

namespace {
template <typename T>
static inline auto AlignUp(T a, T base) -> T
{
    if (base == 0) {
        return 0;
    }
    return (a + base - 1) / base * base;
}
} // namespace

namespace optiling {

static int64_t CalMaxRowInUb_A8W4(const uint64_t ubSize, const uint64_t n)
{
    const uint64_t ALIGNMENT = 8;
    const float WEIGHT_FACTOR = 8.5f;
    const uint64_t LINEAR_TERM_FACTOR = 6;
    const uint64_t CONSTANT_TERM = 64;
    const int64_t MIN_ROW_THRESHOLD = 1;

    // Match the 32-byte-aligned post-process InitBuffer allocations:
    // mmOutQueue, quantOutQueue, quantScaleOutQueue, perTokenScaleBuf,
    // weightAuxiliaryMatrixInQueue, and reduceWorkspace.
    auto calcUbBytes = [&](uint64_t row) -> uint64_t {
        uint64_t mmOutBytes = AlignUp<uint64_t>(2U * row * n * FP32_DTYPE_SIZE, BLOCK_BYTE);
        uint64_t quantOutBytes = AlignUp<uint64_t>((row * n) / SWIGLU_REDUCE_FACTOR, BLOCK_BYTE);
        uint64_t scaleBytes = AlignUp<uint64_t>(row, ALIGNMENT) * FP32_DTYPE_SIZE;
        uint64_t auxBytes = AlignUp<uint64_t>(n * FP32_DTYPE_SIZE, BLOCK_BYTE);
        uint64_t reduceWsBytes =
            AlignUp<uint64_t>((n / SWIGLU_REDUCE_FACTOR) * FP32_DTYPE_SIZE + CONSTANT_TERM, BLOCK_BYTE);
        return mmOutBytes + quantOutBytes + 2U * scaleBytes + auxBytes + reduceWsBytes;
    };

    // 忽略对齐项的初始估计
    int64_t maxRowEstimate =
        (ubSize - CONSTANT_TERM - LINEAR_TERM_FACTOR * n) / static_cast<int64_t>(WEIGHT_FACTOR * n);

    // 按各 InitBuffer 实际 32B 对齐后的总占用逐步收敛
    while (maxRowEstimate > 0 && calcUbBytes(static_cast<uint64_t>(maxRowEstimate)) > ubSize) {
        maxRowEstimate--;
    }

    if (maxRowEstimate < MIN_ROW_THRESHOLD) {
        return 0;
    }
    return maxRowEstimate;
}

static int64_t CalMaxRowInUb(const uint64_t ubSize, const uint64_t n)
{
    uint64_t tmpBufSize = (n / SWIGLU_REDUCE_FACTOR) * FP32_DTYPE_SIZE;
    uint64_t perchannleBufSize = n * FP32_DTYPE_SIZE * DOUBLE_BUFFER;
    uint64_t reduceMaxResBufSize = BLOCK_BYTE;
    uint64_t reduceMaxTmpBufSize = BLOCK_BYTE;
    const uint64_t CONSTANT_TERM = 64;
    int64_t remainUbSize = ubSize - tmpBufSize - perchannleBufSize - reduceMaxResBufSize - reduceMaxTmpBufSize;
    int64_t maxRowInUb =
        remainUbSize / (n * INT32_DTYPE_SIZE + n / SWIGLU_REDUCE_FACTOR + FP32_DTYPE_SIZE) / DOUBLE_BUFFER;
    int64_t curUb = DOUBLE_BUFFER * (maxRowInUb * (INT32_DTYPE_SIZE * n + n / SWIGLU_REDUCE_FACTOR) +
                                     AlignUp(maxRowInUb, FP32_BLOCK_SIZE) * FP32_DTYPE_SIZE);
    if (curUb > remainUbSize) {
        // 64 : make sure ub does not excceed maxUbSize after align up to 8
        maxRowInUb = (remainUbSize - CONSTANT_TERM) /
                     (n * INT32_DTYPE_SIZE + n / SWIGLU_REDUCE_FACTOR + FP32_DTYPE_SIZE) / DOUBLE_BUFFER;
    }
    return maxRowInUb;
}

static void SetTilingKey(gert::TilingContext* context, bool isSplitWorkSpace, bool isA8W4MSD, bool useA8W4PreNz)
{
    if (isA8W4MSD) { // A8W4 MSD uses tiling key 6 (PreNZ) or 2 (ND fallback)
        context->SetTilingKey(useA8W4PreNz ? A8W4_MSD_NZ_TILING_KEY_MODE : A8W4_MSD_TILING_KEY_MODE);
        context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    } else if (isSplitWorkSpace) {
        context->SetTilingKey(SPLITWORKSPACE_TILING_KEY_MODE);
        context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    } else {
        context->SetTilingKey(COMMON_TILING_KEY_MODE);
        context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    }
}

static graphStatus TilingGMMSwigluQuant(gert::TilingContext* context)
{
    const auto *x = context->GetInputShape(X_INDEX);
    const auto *weight = context->GetInputShape(WEIGHT_INDEX);
    const auto *weightDesc = context->GetInputDesc(WEIGHT_INDEX);
    const auto *weightScale = context->GetInputShape(WEIGHT_SCALE_INDEX);
    const auto *groupList = context->GetInputShape(GROUPLIST_INDEX);
    const auto *attrs = context->GetAttrs();
    auto *platform = context->GetPlatformInfo();
    if (!x || !weight || !weightDesc || !weightScale || !groupList || !attrs || !platform) {
        return GRAPH_FAILED;
    }
    const auto &xShape = x->GetOriginShape();
    const auto &weightShape = weight->GetOriginShape();
    const auto &scaleShape = weightScale->GetOriginShape();
    const int64_t m = xShape.GetDim(0);
    const int64_t k = xShape.GetDim(1);
    const int64_t n = weightShape.GetDim(2);
    const int64_t groupNum = groupList->GetOriginShape().GetDim(0);
    const int64_t quantGroupNum = scaleShape.GetDimNum() == 3 ? scaleShape.GetDim(1) : 1;
    const bool isA8W4MSD = weightDesc->GetDataType() == ge::DT_INT4;
    // PreNZ packs 64-element INT4 K-blocks in NZ layout. For per-group quantization (quantGroupNum > 1),
    // the repeated per-group K-slice loads with chunkMAlign16 NZ stride regress 3-10% on A3 vs ND, so
    // restrict PreNZ to per-channel (quantGroupNum == 1) where K reduction runs in a single pass.
    const bool useA8W4PreNz = isA8W4MSD && (quantGroupNum == 1) && (k % 64 == 0);
    // 256x128 doubles weight L1 reuse when average INT4 rows per expert exceed 128; otherwise 128x256
    // avoids doubling N-tiles on small-M decode.
    const bool usePreNz256x128 = useA8W4PreNz && (2 * m > A8W4_BASEM * groupNum);
    const int64_t baseM = usePreNz256x128 ? A8W4_PRE_NZ_BASEM : A8W4_BASEM;
    const int64_t baseN = usePreNz256x128 ? A8W4_PRE_NZ_BASEN : A8W4_BASEN;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platform);
    const auto aicNum = ascendcPlatform.GetCoreNumAic();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (m <= 0 || k <= 0 || n <= 0 || groupNum <= 0 || quantGroupNum <= 0 || aicNum == 0 || ubSize == 0) {
        return GRAPH_FAILED;
    }
    GMMSwigluQuantTilingData tilingData{};
    int64_t row = 0;
    if (isA8W4MSD) {
        row = CalMaxRowInUb_A8W4(ubSize, n);
    } else {
        row = CalMaxRowInUb(ubSize, n);
    }

    if (row <= 0) {
        return GRAPH_FAILED;
    }
    const float limited = *attrs->GetAttrPointer<float>(0);
    tilingData.gmmSwigluBaseParams.limited = limited;
    tilingData.gmmSwigluBaseParams.groupNum = groupNum;
    tilingData.gmmSwigluBaseParams.coreNum = aicNum;
    tilingData.gmmSwigluBaseParams.K = k;
    tilingData.gmmSwigluBaseParams.N = n;
    tilingData.gmmSwigluBaseParams.M = m;
    tilingData.gmmSwigluBaseParams.baseM = baseM;
    tilingData.gmmSwigluBaseParams.baseN = baseN;
    tilingData.gmmSwiglu.maxProcessRowNum = row;
    tilingData.gmmSwiglu.groupListLen = groupNum;
    tilingData.gmmSwiglu.tokenLen = n;

    tilingData.gmmSwigluBaseParams.quantGroupNum = quantGroupNum;

    using namespace matmul_tiling;

    MatmulApiTiling tiling(ascendcPlatform);
    tiling.SetAType(TPosition::GM, useA8W4PreNz ? CubeFormat::NZ : CubeFormat::ND, matmul_tiling::DataType::DT_INT4);
    tiling.SetBType(TPosition::GM, CubeFormat::NZ, matmul_tiling::DataType::DT_INT4);
    tiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    tiling.SetBias(false);
    tiling.SetShape(baseM, baseN, k);
    tiling.SetFixSplit(baseM, baseN, A8W4_BASEK);
    tiling.SetOrgShape(m, n, k);
    tiling.SetBufferSpace(-1, -1, -1);
    if (tiling.GetTiling(tilingData.mmTilingData) == -1) {
        return GRAPH_FAILED;
    }
    if (isA8W4MSD) {
        tilingData.mmTilingData.baseM = baseM;
        tilingData.mmTilingData.baseN = baseN;
        tilingData.mmTilingData.baseK = A8W4_BASEK;
        if (usePreNz256x128) {
            tilingData.mmTilingData.singleCoreM = baseM;
            tilingData.mmTilingData.singleCoreN = baseN;
            tilingData.mmTilingData.dbL0A = DOUBLE_BUFFER;
        }
        tilingData.mmTilingData.dbL0B = DOUBLE_BUFFER;
        tilingData.mmTilingData.stepKa = NUM_FOUR;
        tilingData.mmTilingData.stepKb = NUM_FOUR;
        tilingData.mmTilingData.depthA1 = NUM_EIGHT;
        tilingData.mmTilingData.depthB1 = NUM_EIGHT;
        tilingData.mmTilingData.stepM = 1;
        tilingData.mmTilingData.stepN = 1;
    }
    auto workspaceSizes = context->GetWorkspaceSizes(1);
    int64_t usrWorkspaceLimit = USER_WORKSPACE_LIMIT;
    int64_t mLimit = 0;
    if (isA8W4MSD) {
        mLimit = ((usrWorkspaceLimit / DOUBLE_WORKSPACE_SPLIT) / (k * sizeof(int8_t) + DOUBLE_ROW * n * sizeof(uint16_t)));
        if (useA8W4PreNz && mLimit >= 16) {
            mLimit = (mLimit / 16) * 16;
        }
    } else {
        mLimit = ((usrWorkspaceLimit / DOUBLE_WORKSPACE_SPLIT) / INT32_DTYPE_SIZE) / n;
    }
    if (mLimit <= 0) {
        return GRAPH_FAILED;
    }
    tilingData.gmmSwigluBaseParams.mLimit = mLimit;
    if (isA8W4MSD) {
        int64_t workSpaceMTemp =
            (useA8W4PreNz ? AlignUp(mLimit, static_cast<int64_t>(8)) : mLimit) * DOUBLE_WORKSPACE_SPLIT;
        tilingData.gmmSwigluBaseParams.workSpaceOffset1 = workSpaceMTemp * k * sizeof(int8_t);
        tilingData.gmmSwigluBaseParams.workSpaceOffset2 = 2 * workSpaceMTemp * n * sizeof(uint16_t);
        workspaceSizes[0] =
            SYS_WORKSPACE_SIZE +                    // 系统预留16MB
            (workSpaceMTemp * k * sizeof(int8_t)) + // 第一阶段 预处理左矩阵 (mLimit, K) * int8 * 2(double WorkSpace)
            (DOUBLE_ROW * workSpaceMTemp * n *
             sizeof(uint16_t)); // 第二阶段 矩阵乘结果 (2 * mLimit, N) * fp16 * 2(double WorkSpace)
    } else {
        int workSpaceMTemp = (mLimit * DOUBLE_WORKSPACE_SPLIT > m ? m : mLimit * DOUBLE_WORKSPACE_SPLIT);
        tilingData.gmmSwigluBaseParams.workSpaceOffset1 = 0;
        tilingData.gmmSwigluBaseParams.workSpaceOffset2 = 0;
        workspaceSizes[0] = SYS_WORKSPACE_SIZE + (workSpaceMTemp * n * sizeof(int32_t));
    }
    bool isSplitWorkSpace = m > mLimit * DOUBLE_WORKSPACE_SPLIT;
    SetTilingKey(context, isSplitWorkSpace, isA8W4MSD, useA8W4PreNz);
    auto *raw = context->GetRawTilingData();
    if (raw->GetCapacity() < sizeof(tilingData)) {
        return GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tilingData, sizeof(tilingData));
    context->SetBlockDim(aicNum); // block dim is the number of aicube
    raw->SetDataSize(sizeof(tilingData));
    return GRAPH_SUCCESS;
}

struct GMMSwigluCompileInfo {};
static graphStatus TilingPrepareForGMMSwigluQuant(gert::TilingParseContext*)
{
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SglGroupedMatmulSwigluQuant)
    .Tiling(TilingGMMSwigluQuant)
    .TilingParse<GMMSwigluCompileInfo>(TilingPrepareForGMMSwigluQuant);
} // namespace optiling
