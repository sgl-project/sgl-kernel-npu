// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "../op_kernel/fused_attn_gate_dynamic_quant_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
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

ge::graphStatus TilingFusedAttnGateDynamicQuant(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto *attnShape = context->GetInputShape(0);
    const auto *gateShape = context->GetInputShape(1);
    const auto *attnDesc = context->GetInputDesc(0);
    const auto *gateDesc = context->GetInputDesc(1);
    const auto *attrs = context->GetAttrs();
    if (!attnShape || !gateShape || !attnDesc || !gateDesc || !attrs) {
        return ge::GRAPH_FAILED;
    }

    uint32_t attnDtype = 0u;
    uint32_t gateDtype = 0u;
    if (!MapActivationDtype(attnDesc->GetDataType(), attnDtype) ||
        !MapActivationDtype(gateDesc->GetDataType(), gateDtype)) {
        return ge::GRAPH_FAILED;
    }

    const auto &as = attnShape->GetStorageShape();
    const auto &gs = gateShape->GetStorageShape();
    if (as.GetDimNum() != 2 || gs.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    const auto *rowsAttr = attrs->GetAttrPointer<int64_t>(0);
    const auto *headsAttr = attrs->GetAttrPointer<int64_t>(1);
    const auto *headDimAttr = attrs->GetAttrPointer<int64_t>(2);
    const auto *gateRowStrideAttr = attrs->GetAttrPointer<int64_t>(3);
    const auto *gateHeadStrideAttr = attrs->GetAttrPointer<int64_t>(4);
    if (!rowsAttr || !headsAttr || !headDimAttr || !gateRowStrideAttr || !gateHeadStrideAttr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rows = *rowsAttr;
    const int64_t numHeads = *headsAttr;
    const int64_t headDim = *headDimAttr;
    const int64_t gateRowStride = *gateRowStrideAttr;
    const int64_t gateHeadStride = *gateHeadStrideAttr;
    if (rows <= 0 || rows > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) || numHeads <= 0 ||
        numHeads > static_cast<int64_t>(std::numeric_limits<uint16_t>::max()) || headDim <= 0 || (headDim & 15) != 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t width = numHeads * headDim;
    if (width <= 0 || width > static_cast<int64_t>(ATTN_GATE_MAX_WIDTH) || (width & 31) != 0 || as.GetDim(0) != rows ||
        as.GetDim(1) != width) {
        return ge::GRAPH_FAILED;
    }

    if (gateHeadStride < headDim || (gateHeadStride & 15) != 0 ||
        gateHeadStride > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        ((gateHeadStride - headDim) >> 4) > static_cast<int64_t>(std::numeric_limits<uint16_t>::max())) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rowIntraSpan = (numHeads - 1) * gateHeadStride + headDim;
    if (gateRowStride < rowIntraSpan || (gateRowStride & 15) != 0 ||
        gateRowStride > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }

    const int64_t requiredGateSpan = (rows - 1) * gateRowStride + rowIntraSpan;
    if (gs.GetDim(0) < requiredGateSpan) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint64_t w2BBytes = AlignUp64(static_cast<uint64_t>(width) * 2u, 32u);
    const uint64_t wI8Bytes = AlignUp64(static_cast<uint64_t>(width), 32u);
    const uint64_t wF32Bytes = AlignUp64(static_cast<uint64_t>(width) * 4u, 32u);
    const uint64_t requiredUb = 2u * w2BBytes + 2u * w2BBytes + 2u * wI8Bytes + 64u + 3u * wF32Bytes + 128u + 4096u;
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
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(SglFusedAttnGateDynamicQuantTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    auto *td = context->GetTilingData<SglFusedAttnGateDynamicQuantTilingData>();
    if (!td) {
        return ge::GRAPH_FAILED;
    }
    td->rows = static_cast<uint32_t>(rows);
    td->numHeads = static_cast<uint32_t>(numHeads);
    td->headDim = static_cast<uint32_t>(headDim);
    td->gateRowStride = static_cast<uint32_t>(gateRowStride);
    td->gateHeadStride = static_cast<uint32_t>(gateHeadStride);
    td->attnDtype = attnDtype;
    td->gateDtype = gateDtype;

    raw->SetDataSize(sizeof(SglFusedAttnGateDynamicQuantTilingData));
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace
}  // namespace optiling

namespace ops {
namespace {

ge::graphStatus InferShapeFusedAttnGateDynamicQuant(gert::InferShapeContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    const auto *attnShape = context->GetInputShape(0);
    auto *qShape = context->GetOutputShape(0);
    auto *sShape = context->GetOutputShape(1);
    if (!attnShape || !qShape || !sShape || attnShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    *qShape = *attnShape;
    sShape->SetDimNum(1);
    sShape->SetDim(0, attnShape->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFusedAttnGateDynamicQuant(gert::InferDataTypeContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

class SglFusedAttnGateDynamicQuant : public OpDef
{
public:
    explicit SglFusedAttnGateDynamicQuant(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::Format> formatND = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("attn_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Input("gate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Output("y_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Output("y_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("num_heads").AttrType(REQUIRED).Int();
        this->Attr("head_dim").AttrType(REQUIRED).Int();
        this->Attr("gate_row_stride").AttrType(REQUIRED).Int();
        this->Attr("gate_head_stride").AttrType(REQUIRED).Int();
        this->SetInferShape(InferShapeFusedAttnGateDynamicQuant)
            .SetInferDataType(InferDataTypeFusedAttnGateDynamicQuant);
        this->AICore().SetTiling(optiling::TilingFusedAttnGateDynamicQuant);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};

OP_ADD(SglFusedAttnGateDynamicQuant);

}  // namespace ops
