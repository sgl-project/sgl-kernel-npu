// SPDX-License-Identifier: Apache-2.0

#include <cstddef>

#include "../op_kernel/o_proj_allreduce_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
enum Input : std::size_t { kX, kPacked, kScale, kOffset, kDeqScale, kQuantBias, kHcclWindow };

ge::graphStatus InferShape(gert::InferShapeContext *ctx)
{
    const auto *x = ctx->GetInputShape(kX);
    const auto *deq = ctx->GetInputShape(kDeqScale);
    const auto *window = ctx->GetInputShape(kHcclWindow);
    auto *windowRef = ctx->GetOutputShape(0);
    auto *out = ctx->GetOutputShape(1);
    if (!x || x->GetDimNum() != 2 || !deq || !window || !windowRef || !out) {
        return ge::GRAPH_FAILED;
    }
    *windowRef = *window;
    out->SetDimNum(2);
    out->SetDim(0, x->GetDim(0));
    out->SetDim(1, deq->GetShapeSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ge::DT_UINT8);
    ctx->SetOutputDataType(1, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingOprojAllreduce(gert::TilingContext *ctx)
{
    const auto *input = ctx->GetInputShape(kX);
    const auto *desc = ctx->GetInputDesc(kX);
    const auto *attrs = ctx->GetAttrs();
    if (!input || !desc || !attrs || input->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto *rank = attrs->GetAttrPointer<int64_t>(0);
    const auto *world = attrs->GetAttrPointer<int64_t>(1);
    const auto *dynamic = attrs->GetAttrPointer<bool>(2);
    if (!rank || !world || !dynamic || !OProj::IsValidTpGroup(*rank, *world)) {
        return ge::GRAPH_FAILED;
    }

    const auto elements = [ctx](std::size_t index) -> int64_t {
        const auto *shape = ctx->GetInputShape(index);
        return shape ? shape->GetStorageShape().GetShapeSize() : -1;
    };
    const int64_t m = input->GetStorageShape().GetDim(0);
    const int64_t k = input->GetStorageShape().GetDim(1);
    const int64_t n = elements(kDeqScale);
    const bool prepared = desc->GetDataType() == ge::DT_INT8;
    if ((!prepared && desc->GetDataType() != ge::DT_BF16) || m <= 0 || m > OProj::kMaxM || k <= 0 || k > OProj::kMaxK ||
        k % 64 != 0 || n <= 0 || n > OProj::kTileN * OProj::kMaxTiles || n % OProj::kTileN != 0 ||
        elements(kPacked) != k * n || elements(kQuantBias) != n || elements(kScale) != (prepared && *dynamic ? m : 1) ||
        elements(kOffset) != 1 || elements(kHcclWindow) != o_proj_workspace_size(*world)) {
        return ge::GRAPH_FAILED;
    }

    auto *raw = ctx->GetRawTilingData();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(OProj::TilingData) || !workspace || !platform) {
        return ge::GRAPH_FAILED;
    }
    // The generated MIX wrapper calls matmul::clearWorkspace before the kernel can use its separate HCCL window.
    workspace[0] = platform->GetLibApiWorkSpaceSize();
    if (workspace[0] == 0) {
        return ge::GRAPH_FAILED;
    }
    auto *data = ctx->GetTilingData<OProj::TilingData>();
    if (!data) {
        return ge::GRAPH_FAILED;
    }
    data->m = static_cast<uint32_t>(m);
    data->n = static_cast<uint32_t>(n);
    data->k = static_cast<uint32_t>(k);
    data->rank = static_cast<uint32_t>(*rank);
    data->rounds = OProj::Rounds(*world);
    data->tileBytes = OProj::TileBytes(*world);
    raw->SetDataSize(sizeof(*data));
    // Each tile's two vector cores wait on their peers. Schedule all tiles together.
    ctx->SetBlockDim(data->n / OProj::kTileN);
    ctx->SetScheduleMode(1);
    ctx->SetTilingKey(*dynamic ? 2 : 1);
    return ge::GRAPH_SUCCESS;
}
}  // namespace
}  // namespace optiling

namespace ops {
class SglOprojAllreduce : public OpDef
{
public:
    explicit SglOprojAllreduce(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("packed_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        for (const auto *tensor : {"scale", "offset", "deq_scale"}) {
            this->Input(tensor)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        this->Input("quant_bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        // Identical names declare an in-place reference. Peer mappings and
        // counters must survive graph replays at the original HCCL address.
        this->Input("hccl_window")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("rank").AttrType(REQUIRED).Int();
        this->Attr("world_size").AttrType(REQUIRED).Int();
        this->Attr("dynamic_quant").AttrType(REQUIRED).Bool();
        this->Output("hccl_window")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingOprojAllreduce);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglOprojAllreduce);
}  // namespace ops
