/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

// SplitN rules specialized from CANN MLA Prolog V3, arch35.
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../op_kernel/packed_mla_prolog_tiling_data.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace optiling
{
namespace
{
constexpr uint32_t CeilDiv(uint32_t n, uint32_t d)
{
    return (n + d - 1) / d;
}

bool GetShape(gert::TilingContext* ctx, MlaPrologBaseParams& p, ge::DataType xType, ge::DataType qbType)
{
    for (size_t i = 0; i < 15; ++i) {
        if (!ctx->GetInputShape(i)) {
            return false;
        }
    }
    const auto& x = ctx->GetInputShape(0)->GetStorageShape();
    const auto& uk = ctx->GetInputShape(3)->GetStorageShape();
    const auto& gamma = ctx->GetInputShape(5)->GetStorageShape();
    if (x.GetDimNum() != 2 || uk.GetDimNum() != 3 || gamma.GetDimNum() != 1 || x.GetDim(0) <= 0 ||
        x.GetDim(0) > INT32_MAX || uk.GetDim(2) != 512 || uk.GetDim(0) < 1 || uk.GetDim(0) > 128) {
        return false;
    }
    const bool glm = x.GetDim(1) == 6144 && gamma.GetDim(0) == 2048 && uk.GetDim(1) == 192;
    const bool ds = x.GetDim(1) == 7168 && gamma.GetDim(0) == 1536 && uk.GetDim(1) == 128;
    if (!glm && !ds) {
        return false;
    }
    const int64_t t = x.GetDim(0), hidden = x.GetDim(1), rank = gamma.GetDim(0);
    const int64_t heads = uk.GetDim(0), d = uk.GetDim(1), qWidth = heads * (d + 64);
    const bool mx = xType == ge::DT_FLOAT8_E4M3FN;
    const bool intX = xType == ge::DT_INT8;
    const bool intQb = qbType == ge::DT_INT8;
    if (!((xType == ge::DT_BF16 && (qbType == ge::DT_BF16 || intQb)) || (intX && intQb) ||
          (mx && qbType == xType))) {
        return false;
    }
    const int64_t elements[] = {t * hidden,
                                hidden * rank,
                                rank * qWidth,
                                heads * d * 512,
                                hidden * 576,
                                rank,
                                512,
                                t * 64,
                                t * 64,
                                -1,
                                t,
                                mx ? t * hidden / 32 : (intX ? t : 1),
                                mx ? rank * hidden / 32 : (intX ? rank : 1),
                                mx ? qWidth * rank / 32 : (intQb ? qWidth : 1),
                                mx ? 576 * hidden / 32 : (intX ? 576 : 1)};
    for (size_t i = 0; i < 15; ++i) {
        if (i != 9 && ctx->GetInputShape(i)->GetStorageShape().GetShapeSize() != elements[i]) {
            return false;
        }
    }
    p.tokenSize = t;
    p.headSizeX = hidden;
    p.headSizeCq = rank;
    p.headSizeCkv = 512;
    p.headSizeQc = heads * d;
    p.headSizeQr = heads * 64;
    p.headSizeKr = 64;
    p.dimHeadSizeQc = d;
    p.dimHeadRope = 64;
    p.numHeadSize = heads;
    p.dtileSize = 576;
    p.queryNormFlag = 1;
    return true;
}

bool GetAttributes(gert::TilingContext* ctx, MlaPrologBaseParams& p)
{
    const auto* attrs = ctx->GetAttrs();
    if (!attrs) {
        return false;
    }
    const auto* epsQ = attrs->GetAttrPointer<float>(0);
    const auto* epsKv = attrs->GetAttrPointer<float>(1);
    const auto* scaleQ = attrs->GetAttrPointer<float>(2);
    const auto* scaleKv = attrs->GetAttrPointer<float>(3);
    const auto* pageSize = attrs->GetAttrPointer<int64_t>(4);
    const auto* pageStride = attrs->GetAttrPointer<int64_t>(5);
    if (!epsQ || !epsKv || !scaleQ || !scaleKv || !pageSize || !pageStride || !std::isfinite(*epsQ) ||
        !std::isfinite(*epsKv) || *epsQ <= 0 || *epsKv <= 0 || !std::isfinite(*scaleQ) || !std::isfinite(*scaleKv) ||
        *pageSize <= 0 || *pageSize > INT32_MAX || *pageStride < *pageSize * p.dtileSize) {
        return false;
    }
    // The flat backing span includes padding between pages, not after the last page.
    const auto span = ctx->GetInputShape(9)->GetStorageShape().GetShapeSize();
    const int64_t prefix = span - *pageSize * p.dtileSize;
    if (prefix < 0 || prefix % *pageStride || prefix / *pageStride >= INT32_MAX) {
        return false;
    }
    p.blockNum = 1 + prefix / *pageStride;
    p.blockSize = *pageSize;
    p.kvCacheStride0 = *pageStride;
    p.reciprocalCq = 1.0f / p.headSizeCq;
    p.reciprocalCkv = 1.0f / p.headSizeCkv;
    p.epsilonCq = *epsQ;
    p.epsilonCkv = *epsKv;
    p.qcQrScale = *scaleQ;
    p.kcScale = *scaleKv;
    p.isQcQrScaleEnable = std::abs(*scaleQ - 1.0f) >= std::numeric_limits<float>::epsilon();
    p.isKcScaleEnable = std::abs(*scaleKv - 1.0f) >= std::numeric_limits<float>::epsilon();
    return true;
}
} // namespace

static ge::graphStatus TilingPackedMlaProlog(gert::TilingContext* ctx)
{
    if (!ctx || !ctx->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(MlaPrologTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAic();
    if (cores < 9 || platform.GetCoreNumAiv() < 2 * cores) {
        return ge::GRAPH_FAILED;
    }
    auto& p = reinterpret_cast<MlaPrologTilingData*>(raw->GetData())->baseParams;
    p = {};
    const auto* x = ctx->GetInputDesc(0);
    const auto* qb = ctx->GetInputDesc(2);
    if (!x || !qb || !GetShape(ctx, p, x->GetDataType(), qb->GetDataType()) || !GetAttributes(ctx, p)) {
        return ge::GRAPH_FAILED;
    }
    const bool mx = x->GetDataType() == ge::DT_FLOAT8_E4M3FN;
    const bool bf16Qb = qb->GetDataType() == ge::DT_BF16;
    const uint32_t cols = x->GetDataType() == ge::DT_BF16 ? 16U : 32U;
    // This kernel has no quantized cache wave buffer. Even with D=192 each
    // Vector handles at most 96 Qc columns (128 * 96 * (4+2) = 72 KiB).
    p.stepBatchSize = std::min(128U, p.tokenSize);
    p.vectorBlockNum = std::min(p.stepBatchSize, 2 * cores);
    p.mm1SingleCoreN = std::max(64U, CeilDiv(p.headSizeCq, cols * cores) * cols);
    p.mm1BlockNum = CeilDiv(p.headSizeCq, p.mm1SingleCoreN);
    p.mm2SingleCoreN = 64;
    p.mm2BlockNum = 9;
    // Quantized Q-B and Qn share a per-head pipeline. With plain BF16, Qn reads
    // Qc directly from the interleaved QcQr workspace after the Cube barrier.
    p.mm4SingleCoreBatch = CeilDiv(p.numHeadSize, cores);
    p.mm4BlockNum = CeilDiv(p.numHeadSize, p.mm4SingleCoreBatch);
    const uint32_t width = p.headSizeQc + p.headSizeQr;
    p.mm3SingleCoreN = bf16Qb ? CeilDiv(width, cols * cores) * cols :
                                p.mm4SingleCoreBatch * (p.dimHeadSizeQc + p.dimHeadRope);
    p.mm3BlockNum = CeilDiv(width, p.mm3SingleCoreN);

    const uint64_t scaleBytes = mx ? CeilDiv(p.headSizeCq / 32, 32) * 32 : (bf16Qb ? 0 : 32);
    const uint64_t inputResultBytes = x->GetDataType() == ge::DT_BF16 ? 2 : 4;
    const uint64_t bytesPerToken = scaleBytes + inputResultBytes * (p.dtileSize + p.headSizeCq) +
                                   (bf16Qb ? 2 * width : 4 * width + 2 * p.headSizeQc);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + p.stepBatchSize * bytesPerToken;
    raw->SetDataSize(sizeof(MlaPrologTilingData));
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SglPackedMlaProlog).Tiling(TilingPackedMlaProlog);
} // namespace optiling
