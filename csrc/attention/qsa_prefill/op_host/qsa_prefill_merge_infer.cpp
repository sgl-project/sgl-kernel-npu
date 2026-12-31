// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeQsaPrefillMerge(gert::InferShapeContext *context)
{
    const auto *q = context->GetInputShape(0);
    auto *out = context->GetOutputShape(0);
    if (!q || !out || q->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    *out = *q;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeQsaPrefillMerge(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SglQsaPrefillMerge)
    .InferShape(InferShapeQsaPrefillMerge)
    .InferDataType(InferDataTypeQsaPrefillMerge);

}  // namespace ops
