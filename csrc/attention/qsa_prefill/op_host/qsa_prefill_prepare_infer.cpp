// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeQsaPrefillPrepare(gert::InferShapeContext *context)
{
    const auto *blocks = context->GetInputShape(0);
    auto *slots = context->GetOutputShape(0);
    auto *runs = context->GetOutputShape(1);
    auto *counts = context->GetOutputShape(2);
    if (!blocks || !slots || !runs || !counts || blocks->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = blocks->GetDim(0);
    const auto *query = context->GetInputShape(4);
    auto *packed = context->GetOutputShape(3);
    if (!query || !packed) return ge::GRAPH_FAILED;
    const bool compact = query->GetDimNum() == 3;
    const int64_t kOutWidth = compact ? 2112 : 2064;
    if (compact && (query->GetDim(1) != 8 || rows % 16 != 0)) {
        packed->SetDimNum(3);
        packed->SetDim(0, (rows + 15) / 16);
        packed->SetDim(1, query->GetDim(1) * 16);
        packed->SetDim(2, 256);
    } else {
        packed->SetDimNum(1);
        packed->SetDim(0, 1);
    }
    slots->SetDimNum(2);
    slots->SetDim(0, rows);
    slots->SetDim(1, kOutWidth);
    runs->SetDimNum(2);
    runs->SetDim(0, rows);
    runs->SetDim(1, kOutWidth);
    counts->SetDimNum(1);
    counts->SetDim(0, rows * 16);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeQsaPrefillPrepare(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(3, ge::DT_BF16);
    context->SetOutputDataType(2, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SglQsaPrefillPrepare)
    .InferShape(InferShapeQsaPrefillPrepare)
    .InferDataType(InferDataTypeQsaPrefillPrepare);

}  // namespace ops
