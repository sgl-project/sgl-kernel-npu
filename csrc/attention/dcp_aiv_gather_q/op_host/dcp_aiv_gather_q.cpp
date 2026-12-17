#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "../op_kernel/dcp_aiv_gather_q_tiling.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext *context)
{
    auto *data = context->GetTilingData<SglDcpAivGatherQTilingData>();
    auto *attrs = context->GetAttrs();
    if (!data || !attrs) return ge::GRAPH_FAILED;
    data->rows = *attrs->GetAttrPointer<int64_t>(0);
    data->peers = *attrs->GetAttrPointer<int64_t>(1);
    data->nt = *attrs->GetAttrPointer<int64_t>(2);
    data->nh = *attrs->GetAttrPointer<int64_t>(3);
    data->rt = *attrs->GetAttrPointer<int64_t>(4);
    data->rh = *attrs->GetAttrPointer<int64_t>(5);
    data->heads = *attrs->GetAttrPointer<int64_t>(6);
    context->GetRawTilingData()->SetDataSize(sizeof(SglDcpAivGatherQTilingData));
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
    auto peers = *context->GetAttrs()->GetAttrPointer<int64_t>(1);
    auto heads = *context->GetAttrs()->GetAttrPointer<int64_t>(6);
    *context->GetOutputShape(0) = *context->GetInputShape(3);
    *context->GetOutputShape(1) = gert::Shape({rows, heads * peers, 512});
    *context->GetOutputShape(2) = gert::Shape({rows, heads * peers, 64});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_BF16);
    context->SetOutputDataType(2, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
class SglDcpAivGatherQ : public OpDef
{
public:
    explicit SglDcpAivGatherQ(const char *name) : OpDef(name)
    {
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rope")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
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
        this->Output("nope_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("rope_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("peers").AttrType(REQUIRED).Int();
        this->Attr("nt").AttrType(REQUIRED).Int();
        this->Attr("nh").AttrType(REQUIRED).Int();
        this->Attr("rt").AttrType(REQUIRED).Int();
        this->Attr("rh").AttrType(REQUIRED).Int();
        this->Attr("heads").AttrType(REQUIRED).Int();
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(optiling::Tiling);
        for (const auto *config : SGL_CANN_CONFIGS)
            this->AICore().AddConfig(config);
    }
};
OP_ADD(SglDcpAivGatherQ);
}  // namespace ops
