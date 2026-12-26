// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include <vector>

namespace {
constexpr size_t kIdxMixedQkv = 0;
constexpr size_t kIdxInitState = 5;
constexpr size_t kIdxDCache = 6;
constexpr size_t kIdxKCache = 7;
constexpr size_t kIdxGCache = 8;

ge::graphStatus InferShape(gert::InferShapeContext *ctx)
{
    const auto *mixQkvShape = ctx->GetInputShape(kIdxMixedQkv);
    const auto *stateShape = ctx->GetInputShape(kIdxInitState);
    const auto *dShape = ctx->GetInputShape(kIdxDCache);
    const auto *kShape = ctx->GetInputShape(kIdxKCache);
    const auto *gShape = ctx->GetInputShape(kIdxGCache);
    auto *outShape = ctx->GetOutputShape(0);
    auto *stateOutShape = ctx->GetOutputShape(1);
    auto *dOutShape = ctx->GetOutputShape(2);
    auto *kOutShape = ctx->GetOutputShape(3);
    auto *gOutShape = ctx->GetOutputShape(4);
    if (!mixQkvShape || !stateShape || !dShape || !kShape || !gShape || !outShape || !stateOutShape || !dOutShape ||
        !kOutShape || !gOutShape) {
        return ge::GRAPH_FAILED;
    }

    outShape->SetDimNum(4);
    outShape->SetDim(0, mixQkvShape->GetDim(0));
    outShape->SetDim(1, 1);
    outShape->SetDim(2, stateShape->GetDim(1));
    outShape->SetDim(3, stateShape->GetDim(2));

    *stateOutShape = *stateShape;
    *dOutShape = *dShape;
    *kOutShape = *kShape;
    *gOutShape = *gShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ctx->GetInputDataType(kIdxMixedQkv));
    ctx->SetOutputDataType(1, ctx->GetInputDataType(kIdxInitState));
    ctx->SetOutputDataType(2, ctx->GetInputDataType(kIdxDCache));
    ctx->SetOutputDataType(3, ctx->GetInputDataType(kIdxKCache));
    ctx->SetOutputDataType(4, ctx->GetInputDataType(kIdxGCache));
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {

class SglFusedLinearReplayssmDecode : public OpDef
{
public:
    explicit SglFusedLinearReplayssmDecode(const char *name) : OpDef(name)
    {
        const std::vector<ge::Format> kNd(6, ge::FORMAT_ND);
        const std::vector<ge::DataType> kBf16(6, ge::DT_BF16);
        const std::vector<ge::DataType> kFp32(6, ge::DT_FLOAT);
        const std::vector<ge::DataType> kInt32(6, ge::DT_INT32);
        const std::vector<ge::DataType> kDtBias = {ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT,
                                                   ge::DT_BF16,  ge::DT_FLOAT, ge::DT_BF16};
        const std::vector<ge::DataType> kState = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                                  ge::DT_FLOAT, ge::DT_BF16,  ge::DT_BF16};
        const std::vector<ge::DataType> kRing = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16,
                                                 ge::DT_BF16,  ge::DT_BF16,  ge::DT_BF16};

        auto addInput = [&](const char *n, const std::vector<ge::DataType> &dt, bool optional = false) -> auto & {
            return this->Input(n)
                .ParamType(optional ? OPTIONAL : REQUIRED)
                .DataType(dt)
                .Format(kNd)
                .UnknownShapeFormat(kNd);
        };
        auto addOutput = [&](const char *n, const std::vector<ge::DataType> &dt) -> auto & {
            return this->Output(n).ParamType(REQUIRED).DataType(dt).Format(kNd).UnknownShapeFormat(kNd);
        };

        addInput("mixed_qkv", kBf16);
        addInput("a", kBf16);
        addInput("b", kBf16);
        addInput("A_log", kFp32);
        addInput("dt_bias", kDtBias);
        addInput("initial_state", kState).IgnoreContiguous();
        addInput("d_cache", kRing);
        addInput("k_cache", kRing);
        addInput("g_cache", kFp32);
        addInput("ssm_state_indices", kInt32);
        addInput("write_pos", kInt32);
        addInput("force_flush", kInt32, /*optional=*/true);

        addOutput("out", kBf16);
        addOutput("initial_state", kState).IgnoreContiguous();
        addOutput("d_cache", kRing);
        addOutput("k_cache", kRing);
        addOutput("g_cache", kFp32);

        this->Attr("scale").AttrType(OPTIONAL).Float(1.0);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("is_kda").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_lower_bound").AttrType(OPTIONAL).Bool(false);
        this->Attr("lower_bound").AttrType(OPTIONAL).Float(0.0);
        this->Attr("state_slot_stride").AttrType(OPTIONAL).Int(0);

        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        for (auto config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};

OP_ADD(SglFusedLinearReplayssmDecode);

}  // namespace ops
