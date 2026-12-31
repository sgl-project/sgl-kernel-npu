#include "mla_preprocess_dsv41_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstring>

namespace optiling {
static ge::graphStatus TilingMlaPreprocessDsv41(gert::TilingContext *context)
{
    using namespace Dsv41;
    if (!context->GetPlatformInfo() || !context->GetAttrs()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 9; ++i) {
        if (!context->GetInputShape(i) || !context->GetInputDesc(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto *attrs = context->GetAttrs();
    const auto *eps = attrs->GetAttrPointer<float>(0);
    const auto *returnKv = attrs->GetAttrPointer<bool>(1);
    const auto *nz = attrs->GetAttrPointer<bool>(2);
    const auto *dynamic = attrs->GetAttrPointer<bool>(3);
    const auto *nzFirst = attrs->GetAttrPointer<bool>(4);
    if (!eps || !(*eps > 0) || !returnKv || !nz || !dynamic || !nzFirst) {
        return ge::GRAPH_FAILED;
    }

    const auto &x = context->GetInputShape(0)->GetStorageShape();
    const auto &qa = context->GetInputShape(1)->GetStorageShape();
    const auto &qb = context->GetInputShape(2)->GetStorageShape();
    const auto &cache = context->GetInputShape(8)->GetStorageShape();
    const auto *kv = context->GetOptionalInputShape(9);
    const auto *scale = context->GetOptionalInputShape(10);
    const auto *scaleDesc = context->GetOptionalInputDesc(10);
    const bool quant = context->GetInputDesc(2)->GetDataType() == ge::DT_INT8;
    if (x.GetDimNum() != 2 || x.GetDim(1) != Hidden || qa.GetDimNum() != 2 || qa.GetDim(0) != Hidden ||
        qa.GetDim(1) != (kv ? Rank : Rank + Dim) || qb.GetDimNum() != 2 || qb.GetDim(0) != Rank ||
        cache.GetDimNum() != 4 || cache.GetDim(2) != 1 || cache.GetDim(3) != Dim || cache.GetShapeSize() <= 0 ||
        cache.GetShapeSize() / Dim > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = x.GetDim(0);
    const auto width = qb.GetDim(1);
    if (width <= 0 || width > 64 * Dim || width % Dim != 0 || rows <= 0 ||
        rows > UINT32_MAX / std::max<int64_t>(width, Hidden) || (*nz && !quant) || (*nzFirst && !kv) ||
        quant != (scale != nullptr) || (quant && (!scaleDesc || scale->GetStorageShape().GetShapeSize() != width))) {
        return ge::GRAPH_FAILED;
    }
    if (kv) {
        const auto &shape = kv->GetStorageShape();
        if (shape.GetDimNum() != 2 || shape.GetDim(0) != Hidden || shape.GetDim(1) != Dim) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto size = [context](size_t i) { return context->GetInputShape(i)->GetStorageShape().GetShapeSize(); };
    if (size(3) != Rank || size(4) != Dim || size(5) != rows * Rope || size(6) != rows * Rope || size(7) != rows) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto blocks = std::min<uint32_t>(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!blocks || !raw || !raw->GetData() || raw->GetCapacity() < sizeof(CompactConfig) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto heads = static_cast<uint32_t>(width / Dim);
    MlaPreprocessDsv41TilingData data{static_cast<uint32_t>(rows),
                                      heads,
                                      blocks,
                                      static_cast<uint32_t>(cache.GetShapeSize() / Dim),
                                      *eps,
                                      !kv,
                                      quant,
                                      *nz,
                                      quant && scaleDesc->GetDataType() == ge::DT_BF16,
                                      *returnKv,
                                      MakeTiling(rows, heads, blocks, quant, *dynamic, *nz, *nzFirst)};
    const auto packed = PackConfig(data);
    std::memcpy(raw->GetData(), &packed, sizeof(packed));
    raw->SetDataSize(sizeof(packed));
    context->SetBlockDim(blocks);
    context->SetTilingKey(TilingKey(data));
    workspace[0] = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize()) + data.tiling.workspaceBytes;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SglMlaPreprocessDsv41).Tiling(TilingMlaPreprocessDsv41);
}  // namespace optiling
