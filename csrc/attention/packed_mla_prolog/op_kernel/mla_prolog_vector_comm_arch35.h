/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

/*!
 * \file mla_prolog_comm.h
 * \brief 存放各种vector的公共组件
 */

#ifndef MLA_PROLOG_VECTOR_COMM_ARCH35_H
#define MLA_PROLOG_VECTOR_COMM_ARCH35_H

#include "vf/vf_dequant.h"

#include "mla_prolog_comm_arch35.h"
namespace PackedMlaProlog
{

struct Rectangle {
    uint32_t row;
    uint32_t col;
    uint32_t stride;
};

struct RmsNormParam {
    float reciprocal;
    float epsilon;
    uint32_t row;
    uint32_t col;
    float scale;
    uint16_t isScaleEnable;
};
template <typename T>
__aicore__ inline void Dequant(const LocalTensor<float>& outputLocal, const LocalTensor<T>& inputLocal,
                               const LocalTensor<float>& scaleLocal, const LocalTensor<float>& scale2Local,
                               const Rectangle& rectangleParams)
{
    DequantVf(outputLocal, inputLocal, scaleLocal, scale2Local, rectangleParams.row, rectangleParams.col,
              rectangleParams.stride);
}

} // namespace PackedMlaProlog
#endif // MLA_PROLOG_VECTOR_COMM_ARCH35_H
