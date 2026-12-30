#include "register/op_def_registry.h"
#include "sgl_operator_config.h"

namespace ops {
class SglMlaPreprocessDsv41 : public OpDef
{
public:
    explicit SglMlaPreprocessDsv41(const char *name) : OpDef(name)
    {
        // BF16 WQB, INT8 WQB with FP32 scales, INT8 WQB with BF16 scales.
        auto input = [this](const char *key, ge::DataType type, bool optional = false) {
            this->Input(key)
                .ParamType(optional ? OPTIONAL : REQUIRED)
                .DataType({type, type, type})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        };
        input("x", ge::DT_BF16);
        input("wqa", ge::DT_BF16);
        this->Input("wqb")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        for (const auto *key : {"q_norm_weight", "kv_norm_weight", "cos", "sin"}) {
            input(key, ge::DT_BF16);
        }
        input("slots", ge::DT_INT64);
        input("swa_cache", ge::DT_BF16);
        input("wkv", ge::DT_BF16, true);
        this->Input("wqb_scale")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // Matching input and output names make swa_cache an ACLNN reference.
        for (const auto *key : {"query", "latent", "current_kv", "swa_cache"}) {
            this->Output(key)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        }
        this->Attr("eps").AttrType(REQUIRED).Float();
        this->Attr("return_kv").AttrType(REQUIRED).Bool();
        this->Attr("nz").AttrType(REQUIRED).Bool();
        this->Attr("dynamic_tiling").AttrType(REQUIRED).Bool();
        this->Attr("nz_first").AttrType(REQUIRED).Bool();
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglMlaPreprocessDsv41);
}  // namespace ops
