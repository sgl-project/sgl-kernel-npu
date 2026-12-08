// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "../op_kernel/fused_swiglu_dynamic_quant_tiling.h"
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

uint64_t ComputeSwigluUbBytes(uint32_t halfWidth, uint32_t tile)
{
    const uint64_t t2BBytes = AlignUp64(static_cast<uint64_t>(tile) * 2u, 32u);
    const uint64_t tF32Bytes = AlignUp64(static_cast<uint64_t>(tile) * 4u, 32u);
    const uint64_t actF32Bytes = AlignUp64(static_cast<uint64_t>(halfWidth) * 4u, 32u);
    const uint64_t rowI8Bytes = AlignUp64(static_cast<uint64_t>(halfWidth), 32u);
    const uint64_t rowHalfBytes = AlignUp64(static_cast<uint64_t>(halfWidth) * 2u, 32u);
    const uint64_t guBytes = AlignUp64(2u * static_cast<uint64_t>(tile) * 4u, 32u);
    const uint64_t scratchABytes = std::max(rowHalfBytes, guBytes);
    return 4u * t2BBytes + 2u * rowI8Bytes + 64u + actF32Bytes + scratchABytes + 2u * tF32Bytes + 128u;
}

uint32_t SelectSwigluTile(uint32_t halfWidth, uint64_t ubSize)
{
    constexpr uint32_t kReserveUbBytes = 4096u;
    constexpr uint32_t kCandidates[] = {3584u, 2048u, 1024u, 512u, 256u, 128u};
    for (uint32_t candidate : kCandidates) {
        if (candidate == 3584u && halfWidth > 14336u) {
            continue;
        }
        if (candidate <= halfWidth && (halfWidth % candidate) == 0u) {
            if (ComputeSwigluUbBytes(halfWidth, candidate) + kReserveUbBytes <= ubSize) {
                return candidate;
            }
        }
    }
    return 0u;
}

ge::graphStatus TilingFusedSwigluDynamicQuant(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto *xShape = context->GetInputShape(0);
    const auto *xDesc = context->GetInputDesc(0);
    if (!xShape || !xDesc) {
        return ge::GRAPH_FAILED;
    }

    uint32_t xDtype = 0u;
    if (!MapActivationDtype(xDesc->GetDataType(), xDtype)) {
        return ge::GRAPH_FAILED;
    }

    const auto &xs = xShape->GetStorageShape();
    if (xs.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = xs.GetDim(0);
    const int64_t fullWidth = xs.GetDim(1);
    if (rows <= 0 || rows > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) || fullWidth <= 0 ||
        (fullWidth & 1) != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t halfWidth = fullWidth / 2;
    if (halfWidth < static_cast<int64_t>(SWIGLU_QUANT_MIN_ALIGN) ||
        halfWidth > static_cast<int64_t>(SWIGLU_QUANT_MAX_HALF_WIDTH) ||
        (halfWidth % static_cast<int64_t>(SWIGLU_QUANT_MIN_ALIGN)) != 0) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint32_t tile = SelectSwigluTile(static_cast<uint32_t>(halfWidth), ubSize);
    if (tile == 0u) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t aivNum = platform.GetCoreNumAiv();
    if (aivNum == 0u) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t blockDim = std::min<uint32_t>(static_cast<uint32_t>(rows), aivNum);

    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(SglFusedSwigluDynamicQuantTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    auto *td = context->GetTilingData<SglFusedSwigluDynamicQuantTilingData>();
    if (!td) {
        return ge::GRAPH_FAILED;
    }
    td->rows = static_cast<uint32_t>(rows);
    td->halfWidth = static_cast<uint32_t>(halfWidth);
    td->tile = tile;
    td->xDtype = xDtype;

    raw->SetDataSize(sizeof(SglFusedSwigluDynamicQuantTilingData));
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace
}  // namespace optiling

namespace ops {
namespace {

ge::graphStatus InferShapeFusedSwigluDynamicQuant(gert::InferShapeContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    const auto *xShape = context->GetInputShape(0);
    auto *qShape = context->GetOutputShape(0);
    auto *sShape = context->GetOutputShape(1);
    if (!xShape || !qShape || !sShape || xShape->GetDimNum() != 2 || (xShape->GetDim(1) & 1) != 0) {
        return ge::GRAPH_FAILED;
    }
    qShape->SetDimNum(2);
    qShape->SetDim(0, xShape->GetDim(0));
    qShape->SetDim(1, xShape->GetDim(1) / 2);
    sShape->SetDimNum(1);
    sShape->SetDim(0, xShape->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFusedSwigluDynamicQuant(gert::InferDataTypeContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

class SglFusedSwigluDynamicQuant : public OpDef
{
public:
    explicit SglFusedSwigluDynamicQuant(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::Format> formatND = {ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Output("y_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->Output("y_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format(formatND)
            .UnknownShapeFormat(formatND);
        this->SetInferShape(InferShapeFusedSwigluDynamicQuant).SetInferDataType(InferDataTypeFusedSwigluDynamicQuant);
        this->AICore().SetTiling(optiling::TilingFusedSwigluDynamicQuant);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};

OP_ADD(SglFusedSwigluDynamicQuant);

}  // namespace ops
