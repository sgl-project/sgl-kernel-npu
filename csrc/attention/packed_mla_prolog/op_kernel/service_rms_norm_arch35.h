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
 * \file service_rms_norm_arch35.h
 * \brief
 */

#ifndef SERVICE_RMS_NORM_ARCH35_H
#define SERVICE_RMS_NORM_ARCH35_H

#include "mla_prolog_comm_arch35.h"
#include "mla_prolog_vector_comm_arch35.h"

#include "vf/vf_rms_norm.h"
#include "vf/vf_dynamic_quant.h"

namespace PackedMlaProlog
{
template <typename T, typename GammaType, typename C, typename O, typename U>
__aicore__ inline void RmsNormNormal(const LocalTensor<O>& outputLocal, const GlobalTensor<T>& inputGm,
                                     const LocalTensor<GammaType>& gammaLocal,
                                     const LocalTensor<float>& dequantScaleWDqLocal,
                                     const LocalTensor<float>& dequantScaleXLocal,
                                     const LocalTensor<uint8_t>& shareTmpUb, RmsNormParam& rmsNormParams)
{
    int64_t cnt = rmsNormParams.row * rmsNormParams.col;
    LocalTensor<C> xFp32Local = shareTmpUb.ReinterpretCast<C>();

    // load input [1, col]
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(rmsNormParams.col * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    DataCopyPad(xFp32Local, inputGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

    if constexpr (std::is_same<C, O>::value) {
        RmsNormVF<C, GammaType, C, C>(outputLocal, xFp32Local, gammaLocal, rmsNormParams);
        PipeBarrier<PIPE_V>();
    } else {
        RmsNormVF<C, GammaType, C, C>(xFp32Local, xFp32Local, gammaLocal, rmsNormParams);
        // Cast xFp32 to outputLocal
        PipeBarrier<PIPE_V>();
        Cast(outputLocal, xFp32Local, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
    }
}
template <typename T, typename GammaType, typename SmoothType, typename C, typename O, typename U>
__aicore__ inline void
RmsNormDynamicQuant(const LocalTensor<O>& outputLocal, const LocalTensor<U>& outputScales,
                    const GlobalTensor<T>& inputGm, const LocalTensor<GammaType>& gammaLocal,
                    const LocalTensor<SmoothType>& smoothLocal, const LocalTensor<float>& dequantScaleWDqLocal,
                    const LocalTensor<float>& dequantScaleXLocal, const LocalTensor<uint8_t>& shareTmpUb,
                    RmsNormParam& rmsNormParams, bool enableSmoothScalesCq = true)
{
    int64_t cnt = rmsNormParams.row * rmsNormParams.col;
    LocalTensor<C> xFp32Local = shareTmpUb.ReinterpretCast<C>();
    RmsNormNormal<T, GammaType, C, C, U>(xFp32Local, inputGm, gammaLocal, dequantScaleWDqLocal, dequantScaleXLocal,
                                         shareTmpUb[rmsNormParams.col * sizeof(C)], rmsNormParams);
    PipeBarrier<PIPE_V>();
    LocalTensor<bfloat16_t> xBf16Local = xFp32Local[cnt].template ReinterpretCast<bfloat16_t>();
    Cast(xBf16Local, xFp32Local, RoundMode::CAST_ROUND, cnt);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint16_t> outputScalesLocal = outputScales.template ReinterpretCast<uint16_t>();
    LocalTensor<int8_t> outLocal = outputLocal.template ReinterpretCast<int8_t>();
    LocalTensor<uint8_t> tmpLocal = xBf16Local[cnt].template ReinterpretCast<uint8_t>();
    DynamicQuantPerBlockMxfp8Vf<bfloat16_t, fp8_e4m3fn_t>(outLocal, outputScalesLocal, xBf16Local, tmpLocal,
                                                          rmsNormParams.row, rmsNormParams.col);
    PipeBarrier<PIPE_V>();
}

} // namespace PackedMlaProlog

#endif
