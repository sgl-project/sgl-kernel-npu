/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "../op_kernel/packed_kv_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace optiling {
static ge::graphStatus TilePackedKv(gert::TilingContext *ctx)
{
    for (size_t i = 0; i < 6; ++i) {
        const auto *desc = ctx->GetInputDesc(i);
        if (!desc || !ctx->GetInputShape(i) || desc->GetDataType() != (i == 4 ? ge::DT_INT64 : ge::DT_BF16)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto &kv = ctx->GetInputShape(0)->GetStorageShape();
    const auto &gamma = ctx->GetInputShape(1)->GetStorageShape();
    const auto &cos = ctx->GetInputShape(2)->GetStorageShape();
    const auto &sin = ctx->GetInputShape(3)->GetStorageShape();
    const auto &slots = ctx->GetInputShape(4)->GetStorageShape();
    const auto &cache = ctx->GetInputShape(5)->GetStorageShape();
    if (kv.GetDimNum() != 4 || kv.GetDim(1) != 1 || kv.GetDim(3) != 576 ||
        gamma.GetDimNum() != 1 || gamma.GetDim(0) != 512 || slots.GetDimNum() != 1 ||
        cache.GetDimNum() != 4 || cache.GetDim(2) != 1 || cache.GetDim(3) != 576 ||
        cos.GetDimNum() != 4 || sin.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = kv.GetDim(0);
    const int64_t seq = kv.GetDim(2);
    constexpr int64_t maxRows = std::numeric_limits<int64_t>::max() / (576 * 2);
    if (batch <= 0 || seq <= 0 || batch > maxRows / seq || slots.GetDim(0) != batch * seq ||
        cache.GetDim(0) <= 0 || cache.GetDim(1) <= 0 || cache.GetDim(0) > maxRows / cache.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    for (const auto *freq : {&cos, &sin}) {
        if (freq->GetDim(0) != batch || freq->GetDim(1) != 1 || freq->GetDim(3) != 64 ||
            freq->GetDim(2) != cos.GetDim(2) || (freq->GetDim(2) != seq && freq->GetDim(2) != 1)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto *attrs = ctx->GetAttrs();
    if (!attrs || !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto *epsilon = attrs->GetAttrPointer<float>(0);
    const auto *output = attrs->GetAttrPointer<bool>(1);
    if (!epsilon || !output || !std::isfinite(*epsilon) || *epsilon < 0) return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const int64_t cores = platform.GetCoreNumAiv();
    // Gamma, two FP32 RoPE vectors, two guarded queues with two buffers each, SDK reserve.
    constexpr uint64_t fixedBytes = 512 * 2 + 2 * 64 * 4 + 2 * 2 * 64 * 2 + 1024;
    // Input, output, four half-width sin/cos channels, and RMS reduction scratch.
    constexpr uint64_t rowBytes = 2 * (576 + 576 + 4 * 32) * 2 + 512 * 4;
    if (cores <= 0 || ubBytes < fixedBytes + rowBytes) return ge::GRAPH_FAILED;
    const int64_t rows = batch * seq;
    const int64_t block = (rows + cores - 1) / cores;
    const int64_t tile = std::min<int64_t>(block, (ubBytes - fixedBytes) / rowBytes);
    auto *raw = ctx->GetRawTilingData();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(PackedKvTiling) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    auto *data = ctx->GetTilingData<PackedKvTiling>();
    if (!data) return ge::GRAPH_FAILED;
    *data = {batch, seq, block, tile, cache.GetDim(0) * cache.GetDim(1), *epsilon,
             static_cast<uint32_t>(cos.GetDim(2) != seq), static_cast<uint32_t>(*output), 0};
    raw->SetDataSize(sizeof(PackedKvTiling));
    ctx->SetBlockDim(static_cast<uint32_t>((rows + block - 1) / block));
    ctx->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *ctx)
{
    const auto *kv = ctx->GetInputShape(0);
    const auto *cache = ctx->GetInputShape(5);
    const auto *attrs = ctx->GetAttrs();
    auto *cacheRef = ctx->GetOutputShape(0);
    auto *rope = ctx->GetOutputShape(1);
    auto *latent = ctx->GetOutputShape(2);
    if (!kv || !cache || !attrs || !cacheRef || !rope || !latent || kv->GetDimNum() != 4) return ge::GRAPH_FAILED;
    const auto *output = attrs->GetAttrPointer<bool>(1);
    if (!output) return ge::GRAPH_FAILED;
    *cacheRef = *cache;
    if (*output) {
        *rope = *kv;
        *latent = *kv;
        rope->SetDim(3, 64);
        latent->SetDim(3, 512);
    } else {
        rope->SetDimNum(1);
        rope->SetDim(0, 0);
        *latent = *rope;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *ctx)
{
    for (size_t i = 0; i < 3; ++i) ctx->SetOutputDataType(i, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

class SglPackedKvRmsnormRopeCache : public OpDef {
public:
    explicit SglPackedKvRmsnormRopeCache(const char *name) : OpDef(name)
    {
        for (const char *input : {"kv", "gamma", "cos", "sin"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("index").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cache").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // A same-name output generates a single in-place ACLNN cacheRef argument.
        for (const char *output : {"cache", "k_rope", "c_kv"}) {
            this->Output(output).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);
        this->Attr("is_output_kv").AttrType(OPTIONAL).Bool(false);
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(optiling::TilePackedKv);
        for (const auto *config : SGL_CANN_CONFIGS) this->AICore().AddConfig(config);
    }
};

OP_ADD(SglPackedKvRmsnormRopeCache);
}  // namespace ops
