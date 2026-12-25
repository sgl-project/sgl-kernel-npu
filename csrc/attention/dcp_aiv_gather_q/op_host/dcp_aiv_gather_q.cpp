#include "../../dcp_common/op_def.h"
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
        DcpTensor(Input("q"), {ge::DT_BF16});
        DcpTensor(Input("rope"), {ge::DT_BF16});
        DcpTensor(Input("windows"), {ge::DT_INT64});
        DcpTensor(Input("state"), {ge::DT_INT32});
        DcpTensor(Output("state"), {ge::DT_INT32});
        DcpTensor(Output("nope_out"), {ge::DT_BF16});
        DcpTensor(Output("rope_out"), {ge::DT_BF16});
        Attr("rows").AttrType(REQUIRED).Int();
        Attr("peers").AttrType(REQUIRED).Int();
        Attr("nt").AttrType(REQUIRED).Int();
        Attr("nh").AttrType(REQUIRED).Int();
        Attr("rt").AttrType(REQUIRED).Int();
        Attr("rh").AttrType(REQUIRED).Int();
        Attr("heads").AttrType(REQUIRED).Int();
        SetInferShape(InferShape).SetInferDataType(InferType);
        AICore().SetTiling(optiling::Tiling);
        for (const auto *config : SGL_CANN_CONFIGS)
            AICore().AddConfig(config);
    }
};
OP_ADD(SglDcpAivGatherQ);
}  // namespace ops
