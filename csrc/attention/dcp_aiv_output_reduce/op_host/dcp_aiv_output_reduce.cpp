#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "../op_kernel/dcp_aiv_output_reduce_tiling.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext *context)
{
    auto *data = context->GetTilingData<SglDcpAivOutputReduceTilingData>();
    auto *attrs = context->GetAttrs();
    if (!data || !attrs) return ge::GRAPH_FAILED;
    data->rows = *attrs->GetAttrPointer<int64_t>(0);
    data->peers = *attrs->GetAttrPointer<int64_t>(1);
    if (data->peers < 2) return ge::GRAPH_FAILED;
    data->heads = context->GetInputShape(0)->GetStorageShape().GetDim(1) / data->peers;
    context->GetRawTilingData()->SetDataSize(sizeof(SglDcpAivOutputReduceTilingData));
    context->SetBlockDim(16);
    context->SetScheduleMode(1);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    auto rows = *context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto peers = *context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (peers < 2) return ge::GRAPH_FAILED;
    const auto heads = context->GetInputShape(0)->GetDim(1) / peers;
    *context->GetOutputShape(0) = *context->GetInputShape(4);
    *context->GetOutputShape(1) = gert::Shape({rows, heads, 512});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
class SglDcpAivOutputReduce : public OpDef
{
public:
    explicit SglDcpAivOutputReduce(const char *name) : OpDef(name)
    {
        this->Input("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("maxima")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sums")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("windows")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("peers").AttrType(REQUIRED).Int();
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(optiling::Tiling);
        for (const auto *config : SGL_CANN_CONFIGS)
            this->AICore().AddConfig(config);
    }
};
OP_ADD(SglDcpAivOutputReduce);
}  // namespace ops
