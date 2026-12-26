/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferPackedMlaDecodeShape(gert::InferShapeContext *context)
{
    auto *output = context->GetOutputShape(0);
    const auto *query = context->GetInputShape(0);
    if (!query || !output) {
        return ge::GRAPH_FAILED;
    }
    // The 64 rotary channels participate in QK but not in PV.
    *output = *query;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferPackedMlaDecodeType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SglPackedMlaDecode)
    .InferShape(InferPackedMlaDecodeShape)
    .InferDataType(InferPackedMlaDecodeType);
}  // namespace ops
