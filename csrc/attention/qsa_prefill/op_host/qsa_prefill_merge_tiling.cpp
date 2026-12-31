// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#include "../op_kernel/qsa_prefill_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace optiling {
namespace {

ge::graphStatus TilingQsaPrefillMerge(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType types[] = {ge::DT_BF16,  ge::DT_BF16,  ge::DT_BF16, ge::DT_INT32,
                                  ge::DT_INT64, ge::DT_FLOAT, ge::DT_FLOAT};
    const int ranks[] = {3, 3, 3, 1, 1, 3, 2};
    for (int i = 0; i < 7; i++) {
        if (!context->GetInputShape(i) || !context->GetInputDesc(i) ||
            context->GetInputDesc(i)->GetDataType() != types[i] ||
            context->GetInputShape(i)->GetStorageShape().GetDimNum() != ranks[i])
            return ge::GRAPH_FAILED;
    }
    const auto &q = context->GetInputShape(0)->GetStorageShape();
    const auto &k = context->GetInputShape(1)->GetStorageShape();
    const auto &v = context->GetInputShape(2)->GetStorageShape();
    const auto &o = context->GetInputShape(5)->GetStorageShape();
    const auto &lse = context->GetInputShape(6)->GetStorageShape();
    int64_t rows = q.GetDim(0), heads = q.GetDim(1), kv = k.GetDim(1), capacity = k.GetDim(0);
    const int64_t span = context->GetInputShape(3)->GetStorageShape().GetDim(0);
    auto *attrs = context->GetAttrs();
    if (!attrs || !attrs->GetAttrPointer<int64_t>(0) || !attrs->GetAttrPointer<int64_t>(1) ||
        !attrs->GetAttrPointer<int64_t>(2) || !attrs->GetAttrPointer<float>(3))
        return ge::GRAPH_FAILED;
    const auto stride = *attrs->GetAttrPointer<int64_t>(0), length = *attrs->GetAttrPointer<int64_t>(1),
               base = *attrs->GetAttrPointer<int64_t>(2);
    const float scale = *attrs->GetAttrPointer<float>(3);
    if (rows <= 0 || rows > INT32_MAX / 16 || (kv != 1 && kv != 2) || heads != 8 * kv || q.GetDim(2) != 256 ||
        capacity <= 0 || capacity > INT32_MAX || k.GetDim(2) != 256 || v.GetDim(0) != capacity || v.GetDim(1) != kv ||
        v.GetDim(2) != 256 || o.GetDim(0) != (rows + 15) / 16 || o.GetDim(1) != heads * 16 || o.GetDim(2) != 256 ||
        lse.GetDim(0) != o.GetDim(0) || lse.GetDim(1) != o.GetDim(1) ||
        context->GetInputShape(4)->GetStorageShape().GetDim(0) != 1 || stride < 0 || stride > INT32_MAX ||
        length <= 0 || length > span || length > INT32_MAX || base < 0 || base > INT32_MAX - rows || base % 4 ||
        !std::isfinite(scale) || scale <= 0)
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = std::min<uint32_t>(platform.GetCoreNumAiv(), (rows + 3) / 4 * kv);
    if (!cores || platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) return ge::GRAPH_FAILED;
    SglQsaPrefillMergeTilingData td{};
    td.rows = rows;
    td.heads = heads;
    td.kvHeads = kv;
    td.stride = stride;
    td.length = length;
    td.base = base;
    td.capacity = capacity;
    td.scale = scale;
    td.maxTableRow = stride ? (span - length) / stride : INT64_MAX;
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(td) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &td, sizeof(td));
    raw->SetDataSize(sizeof(td));
    context->SetBlockDim(cores);
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct SglQsaPrefillMergeCompileInfo {};

ge::graphStatus TilingPrepareQsaPrefillMerge(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(SglQsaPrefillMerge)
    .Tiling(TilingQsaPrefillMerge)
    .TilingParse<SglQsaPrefillMergeCompileInfo>(TilingPrepareQsaPrefillMerge);

}  // namespace optiling
