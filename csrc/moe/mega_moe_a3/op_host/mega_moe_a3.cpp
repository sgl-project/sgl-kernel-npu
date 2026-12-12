/**
 * Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
 *
 * \file mega_moe_a3.cpp
 * \brief Operator definition, shape inference and tiling of mega_moe_a3.
 *
 * The tiling is the single place that decides whether a call can run on this
 * kernel. It recomputes the symmetric window layout and the workspace layout
 * with the same pure functions the kernel uses (mega_moe_a3_layout.h), checks
 * that they fit, and fails the tiling for every unsupported shape; the Python
 * wrapper mirrors these checks before calling and falls back to the provider.
 */

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "sgl_operator_config.h"
#include "../op_kernel/mega_moe_a3_tiling_data.h"
#include "../op_kernel/mega_moe_a3_layout.h"

#include <algorithm>
#include <cstring>

using namespace ge;
using AscendC::tiling::TCubeTiling;
using optiling::MegaMoeA3TilingData;

namespace {

constexpr int64_t kSysWorkspace = 16 * 1024 * 1024;
constexpr int64_t kMaxCapacity = 1024;
constexpr int64_t kMaxHidden = 4096;
constexpr int64_t kMaxFullCountsBytes = 64 * 1024;

struct Inputs {
    int64_t cap = 0;
    int64_t hidden = 0;
    int64_t inter = 0;
    int64_t topk = 0;
    int64_t experts = 0;
    int64_t numExperts = 0;
    int64_t epSize = 0;
    int64_t winSize = 0;
    int64_t numMaxTokens = 0;
    int64_t activation = 0;
    float clamp = 0.0f;
    float alpha = 0.0f;
    float beta = 0.0f;
    int64_t timing = 0;
    bool hasMask = false;
};

uint32_t ListLen(gert::TilingContext *ctx, size_t index)
{
    uint32_t len = 0;
    while (ctx->GetDynamicInputTensor(index, len) != nullptr) {
        ++len;
    }
    return len;
}

int64_t TensorBytes(gert::TilingContext *ctx, size_t index, uint32_t item)
{
    const gert::StorageShape *shape = ctx->GetDynamicInputShape(index, item);
    if (shape == nullptr) {
        return -1;
    }
    int64_t elements = 1;
    for (size_t d = 0; d < shape->GetStorageShape().GetDimNum(); ++d) {
        elements *= shape->GetStorageShape().GetDim(d);
    }
    return elements;
}

// Elements of an OPTIONAL (non-list) input; 0 when the input is absent or empty.
int64_t OptionalElements(gert::TilingContext *ctx, size_t index)
{
    const gert::StorageShape *shape = ctx->GetOptionalInputShape(index);
    if (shape == nullptr) {
        return 0;
    }
    int64_t elements = 1;
    for (size_t d = 0; d < shape->GetStorageShape().GetDimNum(); ++d) {
        elements *= shape->GetStorageShape().GetDim(d);
    }
    return elements;
}

bool SameBytes(gert::TilingContext *ctx, size_t index, uint32_t len, int64_t expected)
{
    for (uint32_t item = 0; item < len; ++item) {
        const int64_t bytes = TensorBytes(ctx, index, item);
        if (bytes != expected) {
            return false;
        }
    }
    return true;
}

// Device-side UB footprint; must match MegaMoeA3::InitUbLayout(true).
int64_t VectorUbBytes(const Inputs &in)
{
    auto align = [](int64_t v) { return (v + 511) / 512 * 512; };
    const int64_t maxUnits = mega_moe_a3::MaxUnits(in.experts, in.cap * in.epSize * in.topk);
    int64_t bytes = align(64 * 8) + align(in.numExperts * 4) * 2 + align(in.epSize * in.numExperts * 4) +
                    align(in.numExperts * 4) + align(in.experts * 4) * 2 + align(maxUnits * 16) + align(maxUnits * 4) +
                    align(in.experts * 4) + align(64 * in.topk * 4) * 2 + 4096;
    bytes += align(in.hidden * 2) + align(in.hidden * 4) * 4 + align(in.hidden * 2) + align(in.hidden);
    return bytes;
}

ge::graphStatus TilingMegaMoeA3(gert::TilingContext *ctx)
{
    const auto *attrs = ctx->GetAttrs();
    if (attrs == nullptr || ctx->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    Inputs in;
    const gert::StorageShape *xShape = ctx->GetInputShape(1);
    const gert::StorageShape *idsShape = ctx->GetInputShape(2);
    const gert::StorageShape *ctxShape = ctx->GetInputShape(0);
    if (xShape == nullptr || idsShape == nullptr || ctxShape == nullptr || xShape->GetStorageShape().GetDimNum() < 2 ||
        idsShape->GetStorageShape().GetDimNum() < 2 || xShape->GetStorageShape().GetDim(1) <= 0) {
        return ge::GRAPH_FAILED;
    }
    in.cap = xShape->GetStorageShape().GetDim(0);
    in.hidden = xShape->GetStorageShape().GetDim(1);
    in.topk = idsShape->GetStorageShape().GetDim(1);
    in.numExperts = *attrs->GetInt(0);
    in.epSize = *attrs->GetInt(1);
    in.winSize = *attrs->GetInt(2);
    in.numMaxTokens = *attrs->GetInt(3);
    in.activation = *attrs->GetInt(4);
    in.clamp = *attrs->GetFloat(5);
    in.alpha = *attrs->GetFloat(6);
    in.beta = *attrs->GetFloat(7);
    in.timing = *attrs->GetInt(8);
    in.hasMask = OptionalElements(ctx, 8) > 0;

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const int64_t aicNum = platform.GetCoreNumAic();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (aicNum <= 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    // Weights arrive as raw fractal-NZ byte buffers: one int8 element per byte.
    const uint32_t w1Num = ListLen(ctx, 4);
    const uint32_t w2Num = ListLen(ctx, 5);
    const uint32_t s1Num = ListLen(ctx, 6);
    const uint32_t s2Num = ListLen(ctx, 7);
    in.experts = w1Num;
    const int64_t w1Bytes = TensorBytes(ctx, 4, 0);
    const int64_t w2Bytes = TensorBytes(ctx, 5, 0);
    if (w1Num == 0 || w1Num != w2Num || w1Num != s1Num || w1Num != s2Num || w2Bytes <= 0) {
        return ge::GRAPH_FAILED;
    }
    in.inter = w2Bytes / in.hidden;  // weight2 is NZ of [I, H] with I % 16 == 0

    // alpha is situ's beta or swigluoai's alpha; the swiglu variants do not use it and pass 0.
    const bool activationParamsOk =
        (in.activation == optiling::MEGA_MOE_A3_ACT_SITU || in.activation == optiling::MEGA_MOE_A3_ACT_SWIGLU_OAI)
            ? (in.alpha > 0.0f && in.beta >= 0.0f)
            : true;
    const bool ok =
        in.cap >= 1 && in.cap <= kMaxCapacity && in.cap == in.numMaxTokens && in.hidden >= 256 &&
        in.hidden <= kMaxHidden && in.hidden % mega_moe_a3::kTileN == 0 && in.inter >= 256 &&
        in.inter <= in.hidden &&  // the row buffers of the vector epilogue are sized by hidden
        in.inter % mega_moe_a3::kTileN == 0 && in.topk >= 1 && in.epSize >= 2 && in.experts >= 1 &&
        in.numExperts == in.experts * in.epSize && in.numExperts % 8 == 0 &&
        in.epSize * in.numExperts * 4 <= kMaxFullCountsBytes && in.winSize > 0 &&
        in.activation >= optiling::MEGA_MOE_A3_ACT_SWIGLU && in.activation <= optiling::MEGA_MOE_A3_ACT_SITU &&
        activationParamsOk && ctx->GetInputDesc(1)->GetDataType() == ge::DT_BF16 &&
        ctx->GetInputDesc(2)->GetDataType() == ge::DT_INT32 && ctx->GetDynamicInputDesc(4, 0) != nullptr &&
        ctx->GetDynamicInputDesc(4, 0)->GetDataType() == ge::DT_INT8 && ctx->GetDynamicInputDesc(6, 0) != nullptr &&
        ctx->GetDynamicInputDesc(6, 0)->GetDataType() == ge::DT_FLOAT &&
        ctxShape->GetStorageShape().GetDim(0) >= static_cast<int64_t>(16 + 8 * in.epSize) / 4 &&
        SameBytes(ctx, 4, w1Num, (in.hidden + 15) / 16 * 16 * 2 * in.inter) &&
        SameBytes(ctx, 5, w1Num, (in.inter + 15) / 16 * 16 * in.hidden) &&
        // TensorBytes counts elements, not bytes. int8 weights are one byte
        // per element, but the fp32 scales carry one element per channel.
        SameBytes(ctx, 6, w1Num, 2 * in.inter) && SameBytes(ctx, 7, w1Num, in.hidden) &&
        2 * aicNum <= static_cast<int64_t>(optiling::MEGA_MOE_A3_MAX_AIV);
    if (!ok) {
        return ge::GRAPH_FAILED;
    }
    const mega_moe_a3::WindowLayout win =
        mega_moe_a3::ComputeWindowLayout(in.cap, in.epSize, in.topk, in.hidden, in.numExperts, in.winSize);
    const mega_moe_a3::WorkspaceLayout ws = mega_moe_a3::ComputeWorkspaceLayout(
        in.epSize, in.experts, in.numExperts, in.hidden, in.inter, win.maxRecvRows, optiling::MEGA_MOE_A3_MAX_AIV);
    if (!win.fits || VectorUbBytes(in) > static_cast<int64_t>(ubSize)) {
        return ge::GRAPH_FAILED;
    }

    MegaMoeA3TilingData data{};
    data.cap = static_cast<int32_t>(in.cap);
    data.hidden = static_cast<int32_t>(in.hidden);
    data.inter = static_cast<int32_t>(in.inter);
    data.topk = static_cast<int32_t>(in.topk);
    data.localExperts = static_cast<int32_t>(in.experts);
    data.epSize = static_cast<int32_t>(in.epSize);
    data.numExperts = static_cast<int32_t>(in.numExperts);
    data.hasMask = in.hasMask ? 1 : 0;
    data.activation = static_cast<int32_t>(in.activation);
    data.rowBatch = static_cast<int32_t>(ws.rowBatch);
    data.timing = static_cast<int32_t>(in.timing);
    data.reserved0 = 1;  // L2 warm-up of the first weight blocks during dispatch
    data.clamp = in.clamp;
    data.alpha = in.alpha;  // situ beta
    data.beta = in.beta;    // situ linear_beta: 0 leaves the up branch unchanged
    data.winSize = in.winSize;
    data.maxRecvRows = win.maxRecvRows;
    data.offA = win.offA;
    data.offScaleA = win.offScaleA;
    data.offMetaA = win.offMetaA;
    data.offD = win.offD;
    data.offCounts = win.offCounts;
    data.offFlags = win.offFlags;
    data.wsPart = ws.part;
    data.wsCounts = ws.counts;
    data.wsEpoch = ws.epoch;
    data.wsTime = ws.time;
    data.wsC1 = ws.c1;
    data.wsAct = ws.act;
    data.wsA2 = ws.a2;
    data.wsS2 = ws.s2;
    data.wsC2 = ws.c2;
    data.wsY = ws.y;

    // Matmul tiling for int8 ND x int8 NZ -> int32, one 256-column block per call.
    using namespace matmul_tiling;
    MatmulApiTiling mm(platform);
    mm.SetAType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    mm.SetBType(TPosition::GM, CubeFormat::NZ, matmul_tiling::DataType::DT_INT8);
    mm.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    mm.SetBias(false);
    mm.SetShape(mega_moe_a3::kTileM, mega_moe_a3::kTileN, in.hidden);
    mm.SetFixSplit(mega_moe_a3::kTileM, mega_moe_a3::kTileN, 128);
    mm.SetOrgShape(mega_moe_a3::kTileM, 2 * in.inter, in.hidden);
    mm.SetBufferSpace(-1, -1, -1);
    if (mm.GetTiling(data.mm) == -1) {
        return ge::GRAPH_FAILED;
    }
    data.mm.baseM = mega_moe_a3::kTileM;
    data.mm.baseN = mega_moe_a3::kTileN;
    data.mm.baseK = 128;
    data.mm.stepM = 1;
    data.mm.stepN = 1;
    data.mm.stepKa = 4;
    data.mm.stepKb = 4;
    data.mm.depthA1 = 8;
    data.mm.depthB1 = 8;

    auto *raw = ctx->GetRawTilingData();
    if (raw == nullptr || raw->GetCapacity() < sizeof(data)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &data, sizeof(data));
    raw->SetDataSize(sizeof(data));
    ctx->SetBlockDim(static_cast<uint32_t>(aicNum));
    ctx->SetTilingKey(0);
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(kSysWorkspace + ws.total);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeMegaMoeA3(gert::InferShapeContext *ctx)
{
    const gert::Shape *xShape = ctx->GetInputShape(1);
    if (xShape == nullptr || xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    auto *y = ctx->GetOutputShape(0);
    y->SetDimNum(2);
    y->SetDim(0, xShape->GetDim(0));
    y->SetDim(1, xShape->GetDim(1));
    auto *nums = ctx->GetOutputShape(1);
    nums->SetDimNum(1);
    nums->SetDim(0, *ctx->GetAttrs()->GetInt(0) / std::max<int64_t>(1, *ctx->GetAttrs()->GetInt(1)));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMegaMoeA3(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ge::DT_BF16);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

namespace ops {
class SglMegaMoeA3 : public OpDef
{
public:
    explicit SglMegaMoeA3(const char *name) : OpDef(name)
    {
        this->Input("context").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        this->Input("topk_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("topk_weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        // Raw fractal-NZ bytes of every expert weight; the kernel does the NZ addressing itself.
        this->Input("weight1").ParamType(DYNAMIC).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("weight2").ParamType(DYNAMIC).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("scale1").ParamType(DYNAMIC).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("scale2").ParamType(DYNAMIC).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("x_active_mask").ParamType(OPTIONAL).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("epoch").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("time_out").ParamType(OPTIONAL).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        this->Output("expert_token_nums").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("num_experts").AttrType(REQUIRED).Int();
        this->Attr("ep_world_size").AttrType(REQUIRED).Int();
        this->Attr("ccl_buffer_size").AttrType(REQUIRED).Int();
        this->Attr("num_max_tokens_per_rank").AttrType(REQUIRED).Int();
        this->Attr("activation").AttrType(REQUIRED).Int();
        this->Attr("clamp").AttrType(REQUIRED).Float();
        this->Attr("alpha").AttrType(REQUIRED).Float();  // situ beta
        this->Attr("beta").AttrType(REQUIRED).Float();   // situ linear_beta, 0 = unchanged up branch
        this->Attr("timing").AttrType(REQUIRED).Int();
        this->SetInferShape(InferShapeMegaMoeA3).SetInferDataType(InferDataTypeMegaMoeA3);
        this->AICore().SetTiling(TilingMegaMoeA3);
        for (auto config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglMegaMoeA3);
}  // namespace ops
