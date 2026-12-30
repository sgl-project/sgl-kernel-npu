#include "../op_kernel/mla_preprocess_dsv41_tiling_data.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *x = context->GetInputShape(0);
    const auto *wqb = context->GetInputShape(2);
    const auto *cache = context->GetInputShape(8);
    const auto *attrs = context->GetAttrs();
    const auto *returnKv = attrs ? attrs->GetAttrPointer<bool>(1) : nullptr;
    auto *query = context->GetOutputShape(0);
    auto *latent = context->GetOutputShape(1);
    auto *current = context->GetOutputShape(2);
    auto *cacheRef = context->GetOutputShape(3);
    if (!x || !wqb || !cache || !returnKv || !query || !latent || !current || !cacheRef || x->GetDimNum() != 2 ||
        wqb->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = x->GetDim(0);
    const auto width = wqb->GetDim(1);
    query->SetDimNum(3);
    query->SetDim(0, rows);
    query->SetDim(1, width < 0 ? -1 : width / Dsv41::Dim);
    query->SetDim(2, Dsv41::Dim);
    latent->SetDimNum(2);
    latent->SetDim(0, rows);
    latent->SetDim(1, Dsv41::Rank);
    current->SetDimNum(2);
    current->SetDim(0, *returnKv ? rows : 0);
    current->SetDim(1, Dsv41::Dim);
    *cacheRef = *cache;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    for (size_t i = 0; i < 4; ++i) {
        context->SetOutputDataType(i, ge::DT_BF16);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SglMlaPreprocessDsv41).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
