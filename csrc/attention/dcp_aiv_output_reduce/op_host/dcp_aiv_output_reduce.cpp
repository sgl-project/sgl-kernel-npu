#include "../../dcp_common/op_def.h"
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
        DcpTensor(Input("output"), {ge::DT_BF16});
        DcpTensor(Input("maxima"), {ge::DT_FLOAT});
        DcpTensor(Input("sums"), {ge::DT_FLOAT});
        DcpTensor(Input("windows"), {ge::DT_INT64});
        DcpTensor(Input("state"), {ge::DT_INT32});
        DcpTensor(Output("state"), {ge::DT_INT32});
        DcpTensor(Output("result"), {ge::DT_BF16});
        Attr("rows").AttrType(REQUIRED).Int();
        Attr("peers").AttrType(REQUIRED).Int();
        SetInferShape(InferShape).SetInferDataType(InferType);
        AICore().SetTiling(optiling::Tiling);
        for (const auto *config : SGL_CANN_CONFIGS)
            AICore().AddConfig(config);
    }
};
OP_ADD(SglDcpAivOutputReduce);
}  // namespace ops
