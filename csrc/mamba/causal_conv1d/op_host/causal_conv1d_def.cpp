// Native CANN contract for the independent mamba operator.
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include <initializer_list>
#include <vector>

namespace ops {
class SglCausalConv1d : public OpDef
{
public:
    explicit SglCausalConv1d(const char *name) : OpDef(name)
    {
        // Each data dtype can use either a pair of int64 indices or a pair of int32 indices.
        const std::vector<ge::DataType> dataTypes = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16};
        const std::vector<ge::DataType> indexTypes = {ge::DT_INT64, ge::DT_INT64, ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::Format> formats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        for (const auto *input : {"x", "weight", "conv_states"}) {
            this->Input(input).ParamType(REQUIRED).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);
        }
        this->Input("bias").ParamType(OPTIONAL).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);
        for (const auto *input : {"query_start_loc", "cache_indices"}) {
            this->Input(input).ParamType(OPTIONAL).DataType(indexTypes).Format(formats).UnknownShapeFormat(formats);
        }
        this->Input("has_initial_state")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("num_accepted_tokens")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("y").ParamType(REQUIRED).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);
        // Required same-name Input/Output generates a single ACLNN Ref argument.
        this->Output("conv_states").ParamType(REQUIRED).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);
        this->Attr("activation_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("pad_slot_id").AttrType(OPTIONAL).Int(-1);
        this->Attr("run_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("state_slot_stride").AttrType(OPTIONAL).Int(0);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglCausalConv1d);
}  // namespace ops
