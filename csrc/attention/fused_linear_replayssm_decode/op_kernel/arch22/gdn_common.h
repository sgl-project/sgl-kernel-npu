// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "common.h"
#include "lib/matmul_intf.h"

namespace gdn_replayssm_arch22_detail {

using namespace AscendC;
using namespace replayssm_kernel_common;

__aicore__ inline void ReduceSumRowsReuseSource(const LocalTensor<float> &dstTensor,
                                                const LocalTensor<float> &srcTensor, uint32_t rows, uint32_t cols)
{
    if (cols == 128U) {
        SetMaskNorm();
        ResetMask();
        Add<float, false>(srcTensor[0], srcTensor[0], srcTensor[64], MASK_PLACEHOLDER,
                          static_cast<uint8_t>(rows), {1U, 1U, 1U, 16U, 16U, 16U});
        PipeBarrier<PIPE_V>();
        DataCopy(srcTensor, srcTensor, {static_cast<uint16_t>(rows), 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
    }
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(rows * 64U);
    BlockReduceSum<float, false>(srcTensor, srcTensor, 1U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    SetVectorMask<float, MaskMode::COUNTER>(rows * kFp32PerBlock);
    BlockReduceSum<float, false>(dstTensor, srcTensor, 1U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline void RowMatVec(const LocalTensor<float> &dstVec, const LocalTensor<float> &mat,
                                 const LocalTensor<float> &vec, const LocalTensor<float> &broadTmpInUb,
                                 uint32_t rows, uint32_t alignK)
{
    const uint8_t rowStride = static_cast<uint8_t>(alignK / kFp32PerBlock);
    SetMaskNorm();
    ResetMask();
    for (uint32_t kOff = 0U; kOff < alignK; kOff += kVecFloat) {
        Mul<float, false>(broadTmpInUb[kOff], mat[kOff], vec[kOff], MASK_PLACEHOLDER,
                          static_cast<uint8_t>(rows), {1U, 1U, 1U, rowStride, rowStride, 0U});
    }
    PipeBarrier<PIPE_V>();
    ReduceSumRowsReuseSource(dstVec, broadTmpInUb, rows, alignK);
}

__aicore__ inline void RowMatVec2(const LocalTensor<float> &dstVec0, const LocalTensor<float> &dstVec1,
                                  const LocalTensor<float> &mat, const LocalTensor<float> &vec0,
                                  const LocalTensor<float> &vec1, const LocalTensor<float> &broadTmpInUb,
                                  uint32_t broadRows, uint32_t rows, uint32_t alignK)
{
    if (2U * rows > broadRows) {
        RowMatVec(dstVec0, mat, vec0, broadTmpInUb, rows, alignK);
        RowMatVec(dstVec1, mat, vec1, broadTmpInUb, rows, alignK);
        return;
    }
    const uint8_t rowStride = static_cast<uint8_t>(alignK / kFp32PerBlock);
    const uint32_t mat2Off = rows * alignK;
    SetMaskNorm();
    ResetMask();
    for (uint32_t kOff = 0U; kOff < alignK; kOff += kVecFloat) {
        Mul<float, false>(broadTmpInUb[kOff], mat[kOff], vec0[kOff], MASK_PLACEHOLDER,
                          static_cast<uint8_t>(rows), {1U, 1U, 1U, rowStride, rowStride, 0U});
        Mul<float, false>(broadTmpInUb[mat2Off + kOff], mat[kOff], vec1[kOff], MASK_PLACEHOLDER,
                          static_cast<uint8_t>(rows), {1U, 1U, 1U, rowStride, rowStride, 0U});
    }
    PipeBarrier<PIPE_V>();
    const uint32_t rows2 = 2U * rows;
    if (alignK == 128U) {
        Add<float, false>(broadTmpInUb[0], broadTmpInUb[0], broadTmpInUb[64], MASK_PLACEHOLDER,
                          static_cast<uint8_t>(rows2), {1U, 1U, 1U, 16U, 16U, 16U});
        PipeBarrier<PIPE_V>();
        DataCopy(broadTmpInUb, broadTmpInUb, {static_cast<uint16_t>(rows2), 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
    }
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(rows2 * 64U);
    BlockReduceSum<float, false>(broadTmpInUb, broadTmpInUb, 1U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    SetVectorMask<float, MaskMode::COUNTER>(rows * kFp32PerBlock);
    BlockReduceSum<float, false>(dstVec0, broadTmpInUb[0], 1U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    BlockReduceSum<float, false>(dstVec1, broadTmpInUb[rows * kFp32PerBlock], 1U, MASK_PLACEHOLDER, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    ResetMask();
}

template <typename T>
__aicore__ inline LoadData3DParamsV2<T> MakeLoad3dParams(uint16_t l1H, uint16_t mExt, uint16_t kExt,
                                                          uint8_t enTranspose)
{
    LoadData3DParamsV2<T> params;
    params.l1H = l1H;
    params.l1W = 16U;
    params.padList[0] = 0U;
    params.padList[1] = 0U;
    params.padList[2] = 0U;
    params.padList[3] = 255U;
    params.mExtension = mExt;
    params.kExtension = kExt;
    params.mStartPt = 0U;
    params.kStartPt = 0U;
    params.strideW = 1U;
    params.strideH = 1U;
    params.filterW = 1U;
    params.filterSizeW = 0U;
    params.filterH = 1U;
    params.filterSizeH = 0U;
    params.dilationFilterW = 1U;
    params.dilationFilterH = 1U;
    params.enTranspose = enTranspose;
    params.fMatrixCtrl = 0U;
    params.channelSize = kExt;
    return params;
}

__aicore__ inline Nd2NzParams MakeNd2NzParams(uint16_t nVal, uint16_t dVal, uint16_t dstC0Stride)
{
    Nd2NzParams params;
    params.ndNum = 1U;
    params.nValue = nVal;
    params.dValue = dVal;
    params.srcDValue = dVal;
    params.dstNzC0Stride = dstC0Stride;
    params.dstNzNStride = 1U;
    params.srcNdMatrixStride = 0U;
    params.dstNzMatrixStride = 0U;
    return params;
}

__aicore__ inline void ComputeGdnBatchGates(
    uint32_t B, uint32_t HV, uint32_t G, uint64_t chunkStart, uint32_t chunkLen,
    const GlobalTensor<bfloat16_t> &aGm, const GlobalTensor<bfloat16_t> &bGm,
    const LocalTensor<float> &dtBiasUb, const LocalTensor<float> &negExpAUb,
    const LocalTensor<bfloat16_t> &aValLocal, const LocalTensor<bfloat16_t> &bValLocal,
    const LocalTensor<float> &aValUb, const LocalTensor<float> &bValUb,
    const LocalTensor<float> &dtTmpUb, const LocalTensor<float> &negATmpUb,
    const LocalTensor<float> &xUb, const LocalTensor<float> &softUb, const LocalTensor<float> &gVecUb,
    event_t evSV, event_t evVS, float *betaArr, float *gCurArr, float *alphaArr)
{
    const uint32_t chunkAlign = AlignUpU32(chunkLen, 16U);
    for (uint32_t k = 0U; k < chunkLen; ++k) {
        uint64_t iN = 0ULL;
        uint32_t iHv = 0U;
        DecodeWorkIdx(chunkStart + k, B, G, iN, iHv);
        const uint64_t abOff = iN * HV + iHv;
        aValLocal.SetValue(k, aGm.GetValue(abOff));
        bValLocal.SetValue(k, bGm.GetValue(abOff));
        dtTmpUb.SetValue(k, dtBiasUb.GetValue(iHv));
        negATmpUb.SetValue(k, negExpAUb.GetValue(iHv));
    }
    for (uint32_t k = chunkLen; k < chunkAlign; ++k) {
        aValLocal.SetValue(k, static_cast<bfloat16_t>(0));
        bValLocal.SetValue(k, static_cast<bfloat16_t>(0));
        dtTmpUb.SetValue(k, 0.0f);
        negATmpUb.SetValue(k, 0.0f);
    }
    SetFlag<HardEvent::S_V>(evSV);
    WaitFlag<HardEvent::S_V>(evSV);

    Cast(aValUb, aValLocal, RoundMode::CAST_NONE, chunkAlign);
    Cast(bValUb, bValLocal, RoundMode::CAST_NONE, chunkAlign);
    PipeBarrier<PIPE_V>();

    Sigmoid<float, false>(bValUb, bValUb, chunkAlign);
    PipeBarrier<PIPE_V>();
    Cast(bValLocal, bValUb, RoundMode::CAST_RINT, chunkAlign);
    PipeBarrier<PIPE_V>();
    Cast(bValUb, bValLocal, RoundMode::CAST_NONE, chunkAlign);

    Add<float>(xUb, aValUb, dtTmpUb, chunkAlign);
    PipeBarrier<PIPE_V>();
    Mins<float>(softUb, xUb, kSoftplusThreshold, chunkAlign);
    PipeBarrier<PIPE_V>();
    Exp<float, false>(softUb, softUb, chunkAlign);
    PipeBarrier<PIPE_V>();
    Adds<float>(softUb, softUb, 1.0f, chunkAlign);
    PipeBarrier<PIPE_V>();
    Ln(softUb, softUb, chunkAlign);
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);

    for (uint32_t k = 0U; k < chunkLen; ++k) {
        betaArr[k] = bValUb.GetValue(k);
        const float x = xUb.GetValue(k);
        const float sp = (x > kSoftplusThreshold) ? x : softUb.GetValue(k);
        const float g = negATmpUb.GetValue(k) * sp;
        gCurArr[k] = g;
        gVecUb.SetValue(k, g);
    }
    SetFlag<HardEvent::S_V>(evSV);
    WaitFlag<HardEvent::S_V>(evSV);
    Exp<float, false>(gVecUb, gVecUb, chunkAlign);
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);
    for (uint32_t k = 0U; k < chunkLen; ++k) {
        alphaArr[k] = gVecUb.GetValue(k);
    }
}

}  // namespace gdn_replayssm_arch22_detail
