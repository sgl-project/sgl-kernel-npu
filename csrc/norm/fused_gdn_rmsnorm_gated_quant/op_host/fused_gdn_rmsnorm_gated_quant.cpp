// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "../op_kernel/fused_gdn_rmsnorm_gated_quant_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace optiling {
namespace {

uint64_t AlignUp64(uint64_t value, uint64_t align)
{
    return (value + align - 1u) & ~(align - 1u);
}

bool MapActivationDtype(ge::DataType dt, uint32_t &code)
{
    if (dt == ge::DT_BF16) {
        code = 0u;
        return true;
    }
    if (dt == ge::DT_FLOAT16) {
        code = 1u;
        return true;
    }
    return false;
}

bool MapWeightDtype(ge::DataType dt, uint32_t &code)
{
    if (dt == ge::DT_BF16) {
        code = 0u;
        return true;
    }
    if (dt == ge::DT_FLOAT16) {
        code = 1u;
        return true;
    }
    if (dt == ge::DT_FLOAT) {
        code = 2u;
        return true;
    }
    return false;
}

ge::graphStatus TilingFusedGdnRmsnormGatedQuant(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto *xShape = context->GetInputShape(0);
    const auto *zShape = context->GetInputShape(1);
    const auto *wShape = context->GetInputShape(2);
    const auto *xDesc = context->GetInputDesc(0);
    const auto *zDesc = context->GetInputDesc(1);
    const auto *wDesc = context->GetInputDesc(2);
    const auto *attrs = context->GetAttrs();
    if (!xShape || !zShape || !wShape || !xDesc || !zDesc || !wDesc || !attrs) {
        return ge::GRAPH_FAILED;
    }

    uint32_t xDtype = 0u;
    uint32_t zDtype = 0u;
    uint32_t wDtype = 0u;
    if (!MapActivationDtype(xDesc->GetDataType(), xDtype) || !MapActivationDtype(zDesc->GetDataType(), zDtype) ||
        !MapWeightDtype(wDesc->GetDataType(), wDtype)) {
        return ge::GRAPH_FAILED;
    }

    const auto &xs = xShape->GetStorageShape();
    const auto &zs = zShape->GetStorageShape();
    const auto &ws = wShape->GetStorageShape();
    if (xs.GetDimNum() != 1 || zs.GetDimNum() != 1 || ws.GetDimNum() != 1 ||
        ws.GetDim(0) != static_cast<int64_t>(GDN_NORM_HEAD_DIM)) {
        return ge::GRAPH_FAILED;
    }

    const auto *rowsAttr = attrs->GetAttrPointer<int64_t>(0);
    const auto *headsAttr = attrs->GetAttrPointer<int64_t>(1);
    const auto *xStrideAttr = attrs->GetAttrPointer<int64_t>(2);
    const auto *zStrideAttr = attrs->GetAttrPointer<int64_t>(3);
    const auto *isSigmoidAttr = attrs->GetAttrPointer<bool>(4);
    const auto *epsAttr = attrs->GetAttrPointer<float>(5);
    const auto *inScaleAttr = attrs->GetAttrPointer<float>(6);
    if (!rowsAttr || !headsAttr || !xStrideAttr || !zStrideAttr || !isSigmoidAttr || !epsAttr || !inScaleAttr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rows = *rowsAttr;
    const int64_t numHeads = *headsAttr;
    const int64_t xRowStride = *xStrideAttr;
    const int64_t zRowStride = *zStrideAttr;
    const float eps = *epsAttr;
    const float inScale = *inScaleAttr;

    if (rows <= 0 || rows > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) || numHeads < 2 ||
        numHeads > static_cast<int64_t>(GDN_NORM_MAX_HEADS) || (numHeads & 1) != 0 || !std::isfinite(eps) ||
        eps < 0.0f || !std::isfinite(inScale)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t width = numHeads * static_cast<int64_t>(GDN_NORM_HEAD_DIM);
    if (xRowStride < width || (xRowStride & 15) != 0 || xRowStride > std::numeric_limits<uint32_t>::max() ||
        zRowStride < width || (zRowStride & 15) != 0 || zRowStride > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    const int64_t reqXSpan = (rows - 1) * xRowStride + width;
    const int64_t reqZSpan = (rows - 1) * zRowStride + width;
    if (xs.GetDim(0) < reqXSpan || zs.GetDim(0) < reqZSpan) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint64_t w2BBytes = AlignUp64(static_cast<uint64_t>(width) * 2u, 32u);
    const uint64_t wI8Bytes = AlignUp64(static_cast<uint64_t>(width), 32u);
    const uint64_t wF32Bytes = AlignUp64(static_cast<uint64_t>(width) * 4u, 32u);
    const uint64_t requiredUb = 2u * w2BBytes + 2u * w2BBytes + 2u * wI8Bytes + 64u + 4u * wF32Bytes + 640u + 4096u;
    if (ubSize < requiredUb) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t aivNum = platform.GetCoreNumAiv();
    if (aivNum == 0u) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t blockDim = std::min<uint32_t>(static_cast<uint32_t>(rows), aivNum);

    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(SglFusedGdnRmsnormGatedQuantTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    auto *td = context->GetTilingData<SglFusedGdnRmsnormGatedQuantTilingData>();
    if (!td) {
        return ge::GRAPH_FAILED;
    }
    td->rows = static_cast<uint32_t>(rows);
    td->numHeads = static_cast<uint32_t>(numHeads);
    td->xRowStride = static_cast<uint32_t>(xRowStride);
    td->zRowStride = static_cast<uint32_t>(zRowStride);
    td->xDtype = xDtype;
    td->zDtype = zDtype;
    td->wDtype = wDtype;
    td->isSigmoid = *isSigmoidAttr ? 1u : 0u;
    td->eps = eps;
    td->inScale = inScale;

    raw->SetDataSize(sizeof(SglFusedGdnRmsnormGatedQuantTilingData));
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace
}  // namespace optiling

namespace ops {
namespace {

ge::graphStatus InferShapeFusedGdnRmsnormGatedQuant(gert::InferShapeContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    auto *qShape = context->GetOutputShape(0);
    auto *sShape = context->GetOutputShape(1);
    if (!attrs || !qShape || !sShape) {
        return ge::GRAPH_FAILED;
    }
    const auto *rowsAttr = attrs->GetAttrPointer<int64_t>(0);
    const auto *headsAttr = attrs->GetAttrPointer<int64_t>(1);
    if (!rowsAttr || !headsAttr) {
        return ge::GRAPH_FAILED;
    }
    qShape->SetDimNum(2);
    qShape->SetDim(0, *rowsAttr);
    qShape->SetDim(1, (*headsAttr) * static_cast<int64_t>(optiling::GDN_NORM_HEAD_DIM));
    sShape->SetDimNum(1);
    sShape->SetDim(0, *rowsAttr);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFusedGdnRmsnormGatedQuant(gert::InferDataTypeContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

class SglFusedGdnRmsnormGatedQuant : public OpDef
{
public:
    explicit SglFusedGdnRmsnormGatedQuant(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::Format> formatND = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16,
                       ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Input("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Output("y_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8,
                       ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Output("y_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("num_heads").AttrType(REQUIRED).Int();
        this->Attr("x_row_stride").AttrType(REQUIRED).Int();
        this->Attr("z_row_stride").AttrType(REQUIRED).Int();
        this->Attr("is_sigmoid").AttrType(REQUIRED).Bool();
        this->Attr("eps").AttrType(REQUIRED).Float();
        this->Attr("in_scale").AttrType(REQUIRED).Float();
        this->SetInferShape(InferShapeFusedGdnRmsnormGatedQuant)
            .SetInferDataType(InferDataTypeFusedGdnRmsnormGatedQuant);
        this->AICore().SetTiling(optiling::TilingFusedGdnRmsnormGatedQuant);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};

OP_ADD(SglFusedGdnRmsnormGatedQuant);

}  // namespace ops
