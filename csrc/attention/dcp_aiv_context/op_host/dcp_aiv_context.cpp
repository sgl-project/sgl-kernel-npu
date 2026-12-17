#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/hccl/hccl_tiling.h"
#include "../op_kernel/dcp_aiv_context_tiling.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext *context)
{
    auto *data = context->GetTilingData<SglDcpAivContextTilingData>();
    auto *attrs = context->GetAttrs();
    if (!data || !attrs) return ge::GRAPH_FAILED;
    data->rank = *attrs->GetAttrPointer<int64_t>(1);
    data->peers = *attrs->GetAttrPointer<int64_t>(2);
    data->capacity = *attrs->GetAttrPointer<int64_t>(3);
    auto *group = attrs->GetAttrPointer<char>(0);
    AscendC::Mc2CcTilingConfig config(group, 8U, "AlltoAll=level0:fullmesh;level1:pairwise");
    auto engine_rc = config.SetCommEngine(3);
    auto init_rc = config.GetTiling(data->mc2InitTiling);
    auto comm_rc = config.GetTiling(data->mc2CcTiling);
    if (engine_rc || init_rc || comm_rc) return ge::GRAPH_FAILED;
    context->GetRawTilingData()->SetDataSize(sizeof(SglDcpAivContextTilingData));
    context->SetBlockDim(16);
    context->SetScheduleMode(1);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 16777216;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    const auto peers = *context->GetAttrs()->GetAttrPointer<int64_t>(2);
    *context->GetOutputShape(1) = gert::Shape({4 + (peers + 3) / 4 * 4});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}
class SglDcpAivContext : public OpDef
{
public:
    explicit SglDcpAivContext(const char *name) : OpDef(name)
    {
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
        this->Output("windows")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("rank").AttrType(REQUIRED).Int();
        this->Attr("peers").AttrType(REQUIRED).Int();
        this->Attr("capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(optiling::Tiling);
        for (const auto *config : SGL_CANN_CONFIGS)
            this->AICore().AddConfig(config);
        this->MC2().HcclGroup({"group"});
    }
};
OP_ADD(SglDcpAivContext);
}  // namespace ops
