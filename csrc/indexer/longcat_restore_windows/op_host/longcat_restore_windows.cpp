#include "sgl_operator_config.h"
#include <algorithm>
#include <cstdint>

#include "longcat_restore_windows_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TileWindows(gert::TilingContext *ctx)
{
    const auto &ids = ctx->GetInputShape(0)->GetStorageShape();
    const auto &scores = ctx->GetInputShape(1)->GetStorageShape();
    const auto &visible = ctx->GetInputShape(2)->GetStorageShape();
    if (ids.GetDimNum() != 3 || scores.GetDimNum() != 3 || visible.GetDimNum() != 1 || ids.GetDim(1) != 1 ||
        scores.GetDim(1) != 1 || ids.GetDim(2) != 1024 || scores.GetDim(2) != 1024) {
        return ge::GRAPH_FAILED;
    }
    // The device computes row offsets in uint32_t elements.
    const auto rows = ids.GetDim(0);
    if (rows <= 0 || rows > UINT32_MAX / 2048 || rows != scores.GetDim(0) || rows != visible.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    if (cores == 0) {
        return ge::GRAPH_FAILED;
    }

    LongcatRestoreWindowsTilingData data;
    data.set_rows(static_cast<uint32_t>(rows));
    auto *buffer = ctx->GetRawTilingData();
    if (buffer->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
    buffer->SetDataSize(data.GetDataSize());
    ctx->SetTilingKey(1);
    ctx->SetBlockDim(std::min(cores, static_cast<uint32_t>(rows)));
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferWindowsShape(gert::InferShapeContext *ctx)
{
    const auto *ids = ctx->GetInputShape(0);
    if (ids->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    *ctx->GetOutputShape(0) = gert::Shape({ids->GetDim(0), 2048});
    return GRAPH_SUCCESS;
}

static graphStatus InferWindowsType(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, DT_INT32);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class SglLongcatRestoreWindows : public OpDef
{
public:
    explicit SglLongcatRestoreWindows(const char *name) : OpDef(name)
    {
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scores")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("visible")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferWindowsShape).SetInferDataType(ge::InferWindowsType);
        this->AICore().SetTiling(optiling::TileWindows);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglLongcatRestoreWindows);
}  // namespace ops
