// SPDX-License-Identifier: Apache-2.0
#include "../op_kernel/indexer_quant_cache_packed_tiling.h"
#include "../tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static ge::graphStatus TilePackedIndexer(gert::TilingContext *ctx)
{
    const auto *x = ctx->GetInputShape(0);
    const auto *slots = ctx->GetInputShape(1);
    const auto *cache = ctx->GetInputShape(2);
    const auto *attrs = ctx->GetAttrs();
    auto *raw = ctx->GetRawTilingData();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (!x || !slots || !cache || !attrs || !raw || !raw->GetData() || !workspace ||
        !ctx->GetPlatformInfo() || raw->GetCapacity() < sizeof(IndexerQuantCachePackedTilingData)) {
        return ge::GRAPH_FAILED;
    }

    const auto &keys = x->GetStorageShape();
    const auto &indices = slots->GetStorageShape();
    const auto &pages = cache->GetStorageShape();
    const auto *hint = attrs->GetBool(0);
    const auto *policy = attrs->GetInt(1);
    if (!hint || !policy || *policy < 0 || *policy > 2 || keys.GetDimNum() != 2 ||
        keys.GetDim(1) != 128 || keys.GetDim(0) <= 0 || keys.GetDim(0) >= (1LL << 31) ||
        indices.GetDimNum() != 1 || indices.GetDim(0) != keys.GetDim(0) ||
        pages.GetDimNum() != 2 || pages.GetDim(0) <= 0 || pages.GetDim(0) > (1LL << 24)) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const auto soc = platform.GetSocVersion();
    const auto cores = platform.GetCoreNumAiv();
    const auto n = static_cast<uint32_t>(keys.GetDim(0));
    indexer_cache::Plan plan{};
    // CANN 9.2 also reports 910_93 as ASCEND910B here. The Torch adapter
    // separately checks the exact device name before calling ACLNN.
    const bool arch22 = soc == platform_ascendc::SocVersion::ASCEND910B ||
                        soc == platform_ascendc::SocVersion::ASCEND910_93;
    if (arch22 && pages.GetDim(1) == 16640 && *policy == 2) {
        plan = indexer_cache::Int8Tiling(n, cores, *hint);
    } else if (soc == platform_ascendc::SocVersion::ASCEND950 && pages.GetDim(1) == 16896) {
        plan = indexer_cache::Fp8Tiling<indexer_cache::kFp8Group>(n, cores, *hint);
    } else {
        return ge::GRAPH_FAILED;
    }

    auto *data = ctx->GetTilingData<IndexerQuantCachePackedTilingData>();
    if (!data || !plan.blocks) return ge::GRAPH_FAILED;
    *data = {n, static_cast<uint32_t>(pages.GetDim(0)), plan.rows, static_cast<uint32_t>(*policy)};
    raw->SetDataSize(sizeof(*data));
    ctx->SetBlockDim(plan.blocks);
    ctx->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape(gert::InferShapeContext *ctx)
{
    const auto *cache = ctx->GetInputShape(2);
    auto *out = ctx->GetOutputShape(0);
    if (!cache || !out) return ge::GRAPH_FAILED;
    *out = *cache;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferType(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ge::DT_UINT8);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class SglIndexerQuantCachePacked : public OpDef
{
public:
    explicit SglIndexerQuantCachePacked(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slots").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cache").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // Same-name output exposes a single mutable cacheRef in ACLNN.
        this->Output("cache").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("prefer_grouped").AttrType(OPTIONAL).Bool(false);
        this->Attr("policy").AttrType(OPTIONAL).Int(2);
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferType);
        this->AICore().SetTiling(optiling::TilePackedIndexer);
        for (const auto *config : SGL_CANN_CONFIGS) this->AICore().AddConfig(config);
    }
};
OP_ADD(SglIndexerQuantCachePacked);
} // namespace ops
