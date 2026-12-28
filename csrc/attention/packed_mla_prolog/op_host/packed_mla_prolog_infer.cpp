/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "register/op_impl_registry.h"

namespace ops
{
static ge::graphStatus InferPackedMlaProlog(gert::InferShapeContext* ctx)
{
    const auto* x = ctx->GetInputShape(0);
    const auto* cache = ctx->GetInputShape(9);
    const auto* gamma = ctx->GetInputShape(5);
    const auto* uk = ctx->GetInputShape(3);
    const auto* qb = ctx->GetInputDesc(2);
    if (!x || !cache || !gamma || !uk || !qb || x->GetDimNum() != 2 || gamma->GetDimNum() != 1 ||
        uk->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const auto rank = gamma->GetDim(0);
    const auto scaleWidth = qb->GetDataType() == ge::DT_FLOAT8_E4M3FN ? (rank < 0 ? rank : rank / 32) : 1;
    *ctx->GetOutputShape(0) = *cache;
    for (int i = 1; i <= 4; ++i) {
        auto* shape = ctx->GetOutputShape(i);
        shape->SetDimNum(i <= 2 ? 3 : 2);
        shape->SetDim(0, x->GetDim(0));
        if (i <= 2) {
            shape->SetDim(1, uk->GetDim(0));
            shape->SetDim(2, i == 1 ? 512 : 64);
        } else {
            shape->SetDim(1, i == 3 ? rank : scaleWidth);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferPackedMlaType(gert::InferDataTypeContext* ctx)
{
    for (int i = 0; i < 3; ++i) {
        ctx->SetOutputDataType(i, ge::DT_BF16);
    }
    const auto qb = ctx->GetInputDataType(2);
    ctx->SetOutputDataType(3, qb);
    ctx->SetOutputDataType(4, qb == ge::DT_FLOAT8_E4M3FN ? ge::DT_FLOAT8_E8M0 : ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(SglPackedMlaProlog).InferShape(InferPackedMlaProlog).InferDataType(InferPackedMlaType);
} // namespace ops
