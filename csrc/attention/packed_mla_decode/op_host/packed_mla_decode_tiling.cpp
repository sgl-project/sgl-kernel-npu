/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/fia_tiling_data_noquant_gqa.h"
#include "packed_mla_split.h"

namespace optiling {
namespace {
constexpr uint32_t kPage = 128;
constexpr uint32_t kLatent = 512;
constexpr uint32_t kRotary = 64;
constexpr uint32_t kHeadTile = 64;
constexpr uint32_t kVecRatio = 2;

void SetSplitOutput(FusedInferAttentionScoreTilingData &data, const packed_mla_split::FAMetaData &splitRes)
{
    // FA Metadata Generate
    for (size_t i = 0; i < NPU_AIC_CORE_NUM; ++i) {
        if (i >= splitRes.usedCoreNum) {
            data.fiaMetaData.FAMetadata[i][FA_CORE_ENABLE_INDEX] = 0; // AIC disenable
            continue;
        }
        data.fiaMetaData.FAMetadata[i][FA_CORE_ENABLE_INDEX] = 1; // AIC enable
        // FA START
        data.fiaMetaData.FAMetadata[i][FA_BN2_START_INDEX] = (i == 0) ? 0 : splitRes.bN2End[i - 1];
        data.fiaMetaData.FAMetadata[i][FA_M_START_INDEX] = (i == 0) ? 0 : splitRes.mEnd[i - 1];
        data.fiaMetaData.FAMetadata[i][FA_S2_START_INDEX] = (i == 0) ? 0 : splitRes.s2End[i - 1];
        // FA END
        data.fiaMetaData.FAMetadata[i][FA_BN2_END_INDEX] = splitRes.bN2End[i];
        data.fiaMetaData.FAMetadata[i][FA_M_END_INDEX] = splitRes.mEnd[i];
        data.fiaMetaData.FAMetadata[i][FA_S2_END_INDEX] = splitRes.s2End[i];
        // FA idx
        data.fiaMetaData.FAMetadata[i][FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX] =
            splitRes.firstFdDataWorkspaceIdx[i];
    }

    // FD Metadata Generate
    const packed_mla_split::FlashDecodeResult& fdRes = splitRes.fdRes;
    for (size_t i = 0; i < NPU_AIV_CORE_NUM; ++i) {
        if (i >= fdRes.fdUsedVecNum) {
            data.fiaMetaData.FDMetadata[i][FD_CORE_ENABLE_INDEX] = 0; // AIV disenable
            continue;
        }
        data.fiaMetaData.FDMetadata[i][FD_CORE_ENABLE_INDEX] = 1; // AIV enable
        uint32_t curFdIdx = fdRes.taskIdx[i];
        data.fiaMetaData.FDMetadata[i][FD_BN2_IDX_INDEX] = fdRes.fdBN2Idx[curFdIdx];
        data.fiaMetaData.FDMetadata[i][FD_M_IDX_INDEX] = fdRes.fdMIdx[curFdIdx];
        data.fiaMetaData.FDMetadata[i][FD_S2_SPLIT_NUM_INDEX] = fdRes.fdS2SplitNum[curFdIdx];
        data.fiaMetaData.FDMetadata[i][FD_WORKSPACE_IDX_INDEX] = fdRes.fdWorkspaceIdx[curFdIdx];
        data.fiaMetaData.FDMetadata[i][FD_M_START_INDEX] = fdRes.mStart[i];
        data.fiaMetaData.FDMetadata[i][FD_M_NUM_INDEX] = fdRes.mLen[i];
    }
}

bool CheckInputs(gert::TilingContext *ctx, packed_mla_split::BaseInfo &info, FiaBaseParams &p,
                 FiaPageAttentionParams &pa)
{
    for (size_t i = 0; i < 5; ++i) {
        const auto *desc = ctx->GetInputDesc(i);
        const auto type = i == 4 ? ge::DT_INT64 : (i == 3 ? ge::DT_INT32 : ge::DT_BF16);
        if (!ctx->GetInputShape(i) || !desc || desc->GetDataType() != type) {
            return false;
        }
    }
    const auto &q = ctx->GetInputShape(0)->GetStorageShape();
    const auto &qr = ctx->GetInputShape(1)->GetStorageShape();
    const auto &kv = ctx->GetInputShape(2)->GetStorageShape();
    const auto &table = ctx->GetInputShape(3)->GetStorageShape();
    const auto &lens = ctx->GetInputShape(4)->GetStorageShape();
    const auto *lengths = ctx->GetInputTensor(4);
    const float *scale = ctx->GetAttrs() ? ctx->GetAttrs()->GetFloat(0) : nullptr;
    if (q.GetDimNum() != 4 || q.GetDim(1) != 1 || q.GetDim(3) != kLatent ||
        qr.GetDimNum() != 4 || qr.GetDim(0) != q.GetDim(0) || qr.GetDim(1) != 1 ||
        qr.GetDim(2) != q.GetDim(2) || qr.GetDim(3) != kRotary || !scale || !std::isfinite(*scale)) {
        return false;
    }
    const int64_t batch = q.GetDim(0);
    const int64_t heads = q.GetDim(2);
    constexpr auto maxCount = std::numeric_limits<uint32_t>::max();
    if (batch <= 0 || heads <= 0 || heads > 128 || batch > maxCount / (heads * kLatent) ||
        table.GetDimNum() != 2 || table.GetDim(0) != batch || table.GetDim(1) <= 0 ||
        table.GetDim(1) > INT32_MAX / kPage || batch > INT32_MAX / table.GetDim(1) ||
        lens.GetDimNum() != 1 || lens.GetDim(0) != batch || !lengths || !lengths->GetData<int64_t>()) {
        return false;
    }
    // With one KV head both singleton-axis orders have exactly the same row stride.
    if (!((kv.GetDimNum() == 3 && kv.GetDim(1) == kPage && kv.GetDim(2) == kLatent + kRotary) ||
          (kv.GetDimNum() == 4 && kv.GetDim(3) == kLatent + kRotary &&
           ((kv.GetDim(1) == 1 && kv.GetDim(2) == kPage) ||
            (kv.GetDim(1) == kPage && kv.GetDim(2) == 1)))) ||
        kv.GetDim(0) <= 0 || kv.GetDim(0) > INT32_MAX) {
        return false;
    }

    p.bSize = info.bSize = static_cast<uint32_t>(batch);
    p.n2Size = info.n2Size = 1;
    p.s1Size = info.s1Size = 1;
    p.gSize = info.gSize = static_cast<uint32_t>(heads);
    p.dSize = kLatent;
    p.dSizeV = kLatent;
    p.dSizeRope = kRotary;
    p.scaleValue = *scale;
    p.isKvContinuous = true;
    p.actualSeqLengthsKVSize = info.bSize;
    p.l2CacheOffFlag = heads <= kHeadTile;
    pa.blockSize = kPage;
    pa.maxBlockNumPerBatch = static_cast<uint32_t>(table.GetDim(1));
    pa.paLayoutType = 0;
    p.s2Size = pa.maxBlockNumPerBatch * kPage;
    const auto *values = lengths->GetData<int64_t>();
    info.actualSeqS2Size.reserve(batch);
    for (int64_t i = 0; i < batch; ++i) {
        if (values[i] <= 0 || values[i] > p.s2Size) {
            return false;
        }
        info.actualSeqS2Size.push_back(values[i]);
    }
    return true;
}

ge::graphStatus TileDecode(gert::TilingContext *ctx)
{
    FusedInferAttentionScoreTilingData data{};
    auto &base = data.baseTiling;
    auto *raw = ctx->GetRawTilingData();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    packed_mla_split::BaseInfo info{};
    if (!ctx->GetPlatformInfo() || !workspace || !raw || !raw->GetData() || raw->GetCapacity() < sizeof(data) ||
        !CheckInputs(ctx, info, base.fiaBaseParams, base.fiaPageAttentionParams)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAic();
    if (cores == 0 || cores > NPU_AIC_CORE_NUM || cores * kVecRatio > NPU_AIV_CORE_NUM ||
        platform.GetCoreNumAiv() < kVecRatio * cores) {
        return ge::GRAPH_FAILED;
    }

    packed_mla_split::SplitParam params{};
    params.mBaseSize = kHeadTile;
    params.s2BaseSize = kPage;
    params.gS1BaseSizeOfFd = 8;
    params.fdTolerance = 9;
    packed_mla_split::FAMetaData result{cores, kVecRatio};
    packed_mla_split::SplitCore(cores, info, params, result);
    // A vector iteration loads one 32-byte LSE record per row and split.
    // Retry without FD if any task would overrun its 6 KiB UB allocation.
    for (uint32_t i = 0; i < result.fdRes.fdUsedVecNum; ++i) {
        const auto &fd = result.fdRes;
        if (std::min(fd.mLen[i], 8U) * fd.fdS2SplitNum[fd.taskIdx[i]] > 6144U / 32U) {
            params.streamK = false;
            result = packed_mla_split::FAMetaData{cores, kVecRatio};
            packed_mla_split::SplitCore(cores, info, params, result);
            break;
        }
    }
    SetSplitOutput(data, result);
    const uint32_t aiv = result.usedCoreNum * kVecRatio;
    const uint32_t blocks = platform.CalcTschBlockDim(aiv, result.usedCoreNum, aiv);
    base.fiaBaseParams.coreNum = blocks;
    base.fiaSystemPrefixParams.isActualSharedPrefixLenNull = true;
    base.fiaEmptyTensorParams.totalOutputSize = info.bSize * info.gSize * kLatent;
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    if (result.fdRes.fdNum > 0) {
        // A core can contribute two partial rows. Store FP32 PV, row max and row sum.
        auto &ws = base.fiaWorkspaceParams;
        const uint32_t rows = blocks * 2 * kHeadTile;
        ws.accumOutSize = rows * kLatent;
        ws.logSumExpSize = rows * 8;
        workspace[0] += (ws.accumOutSize + 2 * ws.logSumExpSize) * sizeof(float);
    }
    std::memcpy(raw->GetData(), &data, sizeof(data));
    raw->SetDataSize(sizeof(data));
    ctx->SetBlockDim(blocks);
    ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

struct DecodeCompileInfo {};
ge::graphStatus PrepareDecode(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(SglPackedMlaDecode)
    .TilingInputsDataDependency({4})
    .Tiling(TileDecode)
    .TilingParse<DecodeCompileInfo>(PrepareDecode);
}  // namespace optiling
