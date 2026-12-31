// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "../op_kernel/moe_w8a8_active_grouped_matmul_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstddef>

namespace optiling {

namespace {

bool IsSupportedK2Dim(int64_t k2)
{
    return k2 == 128 || k2 == 160 || k2 == 256 || k2 == 320 || k2 == 512 || k2 == 640 || k2 == 768 || k2 == 1024;
}

}  // namespace

static ge::graphStatus TilingMoeW8a8ActiveGroupedMatmul(gert::TilingContext *context)
{
    const auto *xShapeWrap = context->GetInputShape(0);
    const auto *w13ScaleShapeWrap = context->GetInputShape(3);
    const auto *w2ScaleShapeWrap = context->GetInputShape(5);
    const auto *glShapeWrap = context->GetInputShape(6);
    const auto *glDesc = context->GetInputDesc(6);
    const auto *attrs = context->GetAttrs();
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!xShapeWrap || !w13ScaleShapeWrap || !w2ScaleShapeWrap || !glShapeWrap || !glDesc || !attrs ||
        !context->GetPlatformInfo() || !raw || !raw->GetData() ||
        raw->GetCapacity() < sizeof(MoeW8a8ActiveGroupedMatmulTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }

    const auto *stagePtr = attrs->GetAttrPointer<int64_t>(0);
    const auto *glTypePtr = attrs->GetAttrPointer<int64_t>(1);
    const auto *fullRowMinPtr = attrs->GetAttrPointer<int64_t>(2);
    const auto *blockDimPtr = attrs->GetAttrPointer<int64_t>(3);
    if (!stagePtr || !glTypePtr || !fullRowMinPtr || !blockDimPtr) {
        return ge::GRAPH_FAILED;
    }

    const auto &xShape = xShapeWrap->GetStorageShape();
    const auto &w13ScaleShape = w13ScaleShapeWrap->GetStorageShape();
    const auto &w2ScaleShape = w2ScaleShapeWrap->GetStorageShape();
    const auto &glShape = glShapeWrap->GetStorageShape();
    if (xShape.GetDimNum() != 2 || w13ScaleShape.GetDimNum() != 2 || w2ScaleShape.GetDimNum() != 2 ||
        glShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    const int64_t stage = *stagePtr;
    const int64_t glType = *glTypePtr;
    const int64_t reqFullRow = *fullRowMinPtr;
    const int64_t reqBlockDim = *blockDimPtr;

    const int64_t totalM = xShape.GetDim(0);
    const int64_t k13 = xShape.GetDim(1);
    const int64_t numExperts = glShape.GetDim(0);
    const int64_t n13 = w13ScaleShape.GetDim(1);
    const int64_t k2 = n13 / 2;
    const int64_t n2 = w2ScaleShape.GetDim(1);

    if (stage < 0 || stage > 2 || (glType != 0 && glType != 1) || totalM <= 0 || totalM > 65535 || numExperts <= 0 ||
        numExperts > 1024 || (numExperts + (totalM + 15) / 16) > static_cast<int64_t>(kMoeActiveMaxTiles) ||
        w13ScaleShape.GetDim(0) != numExperts || w2ScaleShape.GetDim(0) != numExperts || (n13 % 2) != 0 ||
        !IsSupportedK2Dim(k2) || k13 < 64 || k13 > 7168 || (k13 % 64) != 0 || n2 < 512 || n2 > 7168 ||
        (n2 % 512) != 0 || reqFullRow < 0 || reqBlockDim < 0) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const int64_t hwAic = static_cast<int64_t>(platform.GetCoreNumAic());
    if (hwAic <= 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t launchBlocks = 1u;
    size_t wsBytes = 0;
    uint32_t fullRowMinTiles = 0u;
    if (stage > 0) {
        const int64_t blocks = (reqBlockDim == 0) ? hwAic : reqBlockDim;
        if (blocks <= 0 || blocks > hwAic) {
            return ge::GRAPH_FAILED;
        }
        launchBlocks = static_cast<uint32_t>(blocks);
        fullRowMinTiles =
            (reqFullRow > 0) ? static_cast<uint32_t>(reqFullRow) : static_cast<uint32_t>((launchBlocks * 2u) / 3u);
        wsBytes = static_cast<size_t>(launchBlocks) * 2ULL * 16ULL * static_cast<size_t>(kMoeActiveMaxSlotCols) *
                  sizeof(int32_t);
    }

    auto *data = context->GetTilingData<MoeW8a8ActiveGroupedMatmulTilingData>();
    if (!data) {
        return ge::GRAPH_FAILED;
    }
    data->stage = static_cast<uint32_t>(stage);
    data->totalRows = static_cast<uint32_t>(totalM);
    data->numExperts = static_cast<uint32_t>(numExperts);
    data->k13Dim = static_cast<uint32_t>(k13);
    data->k2Dim = static_cast<uint32_t>(k2);
    data->n2Dim = static_cast<uint32_t>(n2);
    data->isCumsumInput = (glType == 0) ? 1u : 0u;
    data->isInt64GroupList = (glDesc->GetDataType() == ge::DT_INT64) ? 1u : 0u;
    data->mTileSize = 16u;
    data->fullRowMinTiles = fullRowMinTiles;

    raw->SetDataSize(sizeof(*data));
    context->SetBlockDim(launchBlocks);
    context->SetTilingKey(0);
    workspace[0] = wsBytes;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeMoeW8a8ActiveGroupedMatmul(gert::InferShapeContext *context)
{
    for (size_t i = 0; i < 4; ++i) {
        if (!context->GetOutputShape(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMoeW8a8ActiveGroupedMatmul(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_INT8);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    context->SetOutputDataType(3, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

class SglMoeW8a8ActiveGroupedMatmul : public OpDef
{
public:
    explicit SglMoeW8a8ActiveGroupedMatmul(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("x_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("w13_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("w13_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("w2_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("w2_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("group_list")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("tile_header")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("inter_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("inter_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("stage").AttrType(REQUIRED).Int();
        this->Attr("group_list_type").AttrType(REQUIRED).Int();
        this->Attr("full_row_min_tiles").AttrType(REQUIRED).Int();
        this->Attr("block_dim").AttrType(REQUIRED).Int();
        this->SetInferShape(optiling::InferShapeMoeW8a8ActiveGroupedMatmul)
            .SetInferDataType(optiling::InferDataTypeMoeW8a8ActiveGroupedMatmul);
        this->AICore().SetTiling(optiling::TilingMoeW8a8ActiveGroupedMatmul);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglMoeW8a8ActiveGroupedMatmul);

}  // namespace ops
