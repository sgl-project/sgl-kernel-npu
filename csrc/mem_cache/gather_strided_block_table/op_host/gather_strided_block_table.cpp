// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "../op_kernel/gather_strided_block_table_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <limits>

namespace optiling {

static ge::graphStatus TilingGatherStridedBlockTable(gert::TilingContext *context)
{
    const auto *reqShapeWrap = context->GetInputShape(0);
    const auto *idxShapeWrap = context->GetInputShape(1);
    const auto *idxDesc = context->GetInputDesc(1);
    const auto *outShapeWrap = context->GetOutputShape(0);
    const auto *attrs = context->GetAttrs();
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!reqShapeWrap || !idxShapeWrap || !idxDesc || !outShapeWrap || !attrs || !context->GetPlatformInfo() || !raw ||
        !raw->GetData() || raw->GetCapacity() < sizeof(GatherStridedBlockTableTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }

    const auto *bsPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto *maxPagesPtr = attrs->GetAttrPointer<int64_t>(1);
    const auto *pageShiftPtr = attrs->GetAttrPointer<int64_t>(2);
    const auto *blockDimPtr = attrs->GetAttrPointer<int64_t>(3);
    if (!bsPtr || !maxPagesPtr || !pageShiftPtr || !blockDimPtr) {
        return ge::GRAPH_FAILED;
    }

    const auto &reqShape = reqShapeWrap->GetStorageShape();
    const auto &idxShape = idxShapeWrap->GetStorageShape();
    const auto &outShape = outShapeWrap->GetStorageShape();
    if (reqShape.GetDimNum() != 2 || idxShape.GetDimNum() != 1 || outShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const int64_t maxReqs = reqShape.GetDim(0);
    const int64_t reqStride = reqShape.GetDim(1);
    const int64_t numReqIdx = idxShape.GetDim(0);
    const int64_t totalOutRows = outShape.GetDim(0);
    const int64_t outCols = outShape.GetDim(1);
    const int64_t bs = *bsPtr;
    const int64_t maxSeqPages = *maxPagesPtr;
    const int64_t pageShift = *pageShiftPtr;
    const int64_t reqBlockDim = *blockDimPtr;

    constexpr int64_t kU32Max = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (maxReqs <= 0 || maxReqs > kU32Max || reqStride <= 0 || reqStride > kU32Max || (reqStride & 7) != 0 ||
        totalOutRows <= 0 || totalOutRows > kU32Max || outCols <= 0 || outCols > kU32Max || bs < 0 ||
        bs > totalOutRows || bs > numReqIdx || maxSeqPages < 0 || maxSeqPages > kU32Max || pageShift < 3 ||
        pageShift > 16) {
        return ge::GRAPH_FAILED;
    }
    if (bs > 0 && maxSeqPages > 0) {
        const int64_t pageSize = 1LL << pageShift;
        if (((maxSeqPages - 1) * pageSize + 8) > reqStride) {
            return ge::GRAPH_FAILED;
        }
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const int64_t aivCores = static_cast<int64_t>(platform.GetCoreNumAiv());
    const int64_t blocks = (reqBlockDim == 0) ? std::min<int64_t>(aivCores, totalOutRows) : reqBlockDim;
    if (blocks <= 0 || blocks > aivCores) {
        return ge::GRAPH_FAILED;
    }

    auto *data = context->GetTilingData<GatherStridedBlockTableTilingData>();
    if (!data) {
        return ge::GRAPH_FAILED;
    }
    data->maxReqs = static_cast<uint32_t>(maxReqs);
    data->reqStride = static_cast<uint32_t>(reqStride);
    data->bs = static_cast<uint32_t>(bs);
    data->totalOutRows = static_cast<uint32_t>(totalOutRows);
    data->maxSeqPages = static_cast<uint32_t>(maxSeqPages);
    data->outCols = static_cast<uint32_t>(outCols);
    data->pageShift = static_cast<uint32_t>(pageShift);
    data->isIdxI64 = (idxDesc->GetDataType() == ge::DT_INT64) ? 1u : 0u;

    raw->SetDataSize(sizeof(*data));
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeGatherStridedBlockTable(gert::InferShapeContext *context)
{
    const auto *outputShape = context->GetOutputShape(0);
    if (!outputShape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeGatherStridedBlockTable(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

class SglGatherStridedBlockTable : public OpDef
{
public:
    explicit SglGatherStridedBlockTable(const char *name) : OpDef(name)
    {
        this->Input("req_to_token")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("req_pool_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out_block_tables")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("bs").AttrType(REQUIRED).Int();
        this->Attr("max_seq_pages").AttrType(REQUIRED).Int();
        this->Attr("page_shift").AttrType(REQUIRED).Int();
        this->Attr("block_dim").AttrType(REQUIRED).Int();
        this->SetInferShape(optiling::InferShapeGatherStridedBlockTable)
            .SetInferDataType(optiling::InferDataTypeGatherStridedBlockTable);
        this->AICore().SetTiling(optiling::TilingGatherStridedBlockTable);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglGatherStridedBlockTable);

}  // namespace ops
