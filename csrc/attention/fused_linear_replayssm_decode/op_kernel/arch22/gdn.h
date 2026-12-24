// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tiling_data.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

#pragma once

namespace gdn_replayssm_arch22_detail {

template <typename A, typename B>
struct IsSameType {
    static constexpr bool value = false;
};

template <typename A>
struct IsSameType<A, A> {
    static constexpr bool value = true;
};

constexpr uint32_t kFp32PerBlock = 8U;
constexpr uint32_t kVecFloat = 64U;

__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t align)
{
    return ((x + align - 1U) / align) * align;
}

__aicore__ inline void DecodeWorkIdx(uint64_t workIdx, uint32_t B, uint32_t G, uint64_t &iN, uint32_t &iHv)
{
    const uint64_t groupIdx = workIdx / G;
    const uint32_t g = static_cast<uint32_t>(workIdx % G);
    const uint32_t iH = static_cast<uint32_t>(groupIdx / B);
    iN = groupIdx % B;
    iHv = iH * G + g;
}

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

template <typename StateT, typename RingT>
class FusedLinearReplaySsmDecodeKernel
{
    static constexpr bool kStateIsBf16 = IsSameType<StateT, bfloat16_t>::value;
    static constexpr bool kRingIsBf16 = IsSameType<RingT, bfloat16_t>::value;
    static constexpr uint32_t kBatchChunk = 64U;
    static constexpr float kL2NormEps = 1e-6f;
    static constexpr float kSoftplusThreshold = 20.0f;

public:
    __aicore__ inline FusedLinearReplaySsmDecodeKernel(const optiling::SglFusedLinearReplayssmDecodeTilingData &td)
        : B_(td.b),
          H_(td.h),
          HV_(td.hv),
          G_(td.hv / td.h),
          realK_(td.k),
          realV_(td.v),
          maxCacheLen_(td.maxCacheLen),
          alignK_(td.alignK),
          alignV_(td.alignV),
          alignL_(td.alignL),
          alignHV_(td.alignHV),
          vStep_(td.vStep),
          tokenStrideElems_(2U * td.h * td.k + td.hv * td.v),
          hasForceFlush_(td.hasForceFlush != 0U),
          useQkL2Norm_(td.useQkL2Norm != 0U),
          dtBiasIsBf16_(td.dtBiasIsBf16 != 0U),
          stateSlotStride_(td.stateSlotStride),
          scale_(td.scale),
          blockIdx_(GetBlockIdx()),
          blockNum_(GetBlockNum()),
          cachedN_(UINT64_MAX),
          cachedH_(UINT32_MAX),
          kHistCached_(false),
          kHistCachedN_(UINT64_MAX),
          kHistCachedH_(UINT32_MAX),
          curKq_(0.0f)
    {}

    __aicore__ inline void Init(GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR initialState, GM_ADDR dCache, GM_ADDR kCache, GM_ADDR gCache,
                                GM_ADDR ssmStateIndices, GM_ADDR writePos, GM_ADDR forceFlush, GM_ADDR out,
                                GM_ADDR stateRef, GM_ADDR dCacheRef, GM_ADDR kCacheRef, GM_ADDR gCacheRef,
                                TPipe *pipe)
    {
        pipe_ = pipe;

        mixQkvGm_.SetGlobalBuffer((__gm__ bfloat16_t *)mixedQkv);
        aGm_.SetGlobalBuffer((__gm__ bfloat16_t *)a);
        bGm_.SetGlobalBuffer((__gm__ bfloat16_t *)b);
        aLogGm_.SetGlobalBuffer((__gm__ float *)aLog);
        if (dtBiasIsBf16_) {
            dtBiasBf16Gm_.SetGlobalBuffer((__gm__ bfloat16_t *)dtBias);
        } else {
            dtBiasFp32Gm_.SetGlobalBuffer((__gm__ float *)dtBias);
        }
        initStateGm_.SetGlobalBuffer((__gm__ StateT *)initialState);
        dCacheGm_.SetGlobalBuffer((__gm__ RingT *)dCache);
        kCacheGm_.SetGlobalBuffer((__gm__ RingT *)kCache);
        gCacheGm_.SetGlobalBuffer((__gm__ float *)gCache);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices);
        writePosGm_.SetGlobalBuffer((__gm__ int32_t *)writePos);
        if (hasForceFlush_) {
            forceFlushGm_.SetGlobalBuffer((__gm__ int32_t *)forceFlush);
        }

        attnOutGm_.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        stateRefGm_.SetGlobalBuffer((__gm__ StateT *)stateRef);
        dCacheRefGm_.SetGlobalBuffer((__gm__ RingT *)dCacheRef);
        kCacheRefGm_.SetGlobalBuffer((__gm__ RingT *)kCacheRef);
        gCacheRefGm_.SetGlobalBuffer((__gm__ float *)gCacheRef);

        const uint32_t totalBytes = LayoutBuffers(false);
        pipe_->InitBuffer(mainBuf_, totalBytes);
        LayoutBuffers(true);

        evMte2V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evMte2S_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
        evVS_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
        evSV_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_V>());
        evVMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        evMte3V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
        evVMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
        evMte3Mte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());

        evTileReady_[0] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evTileReady_[1] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evOutReady_[0] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        evOutReady_[1] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        evOutDone_[0] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
        evOutDone_[1] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
    }

    __aicore__ inline void DecodeWorkIdx(uint64_t workIdx, uint64_t &iN, uint32_t &iHv) const
    {
        gdn_replayssm_arch22_detail::DecodeWorkIdx(workIdx, B_, G_, iN, iHv);
    }

    __aicore__ inline void Process()
    {
        const uint64_t totalWork = static_cast<uint64_t>(B_) * HV_;
        if (blockIdx_ >= totalWork || blockNum_ == 0U) {
            return;
        }
        const uint64_t base = totalWork / blockNum_;
        const uint64_t rem = totalWork % blockNum_;
        const uint64_t startIdx = blockIdx_ * base + (blockIdx_ < rem ? blockIdx_ : rem);
        const uint64_t count = base + (blockIdx_ < rem ? 1ULL : 0ULL);
        const uint64_t endIdx = startIdx + count;

        PreloadHeadParams();

        float betaArr[kBatchChunk];
        float gCurArr[kBatchChunk];
        float alphaArr[kBatchChunk];

        for (uint64_t chunkStart = startIdx; chunkStart < endIdx; chunkStart += kBatchChunk) {
            const uint64_t remWork = endIdx - chunkStart;
            const uint32_t chunkLen = (remWork < kBatchChunk) ? static_cast<uint32_t>(remWork) : kBatchChunk;
            ComputeBatchGates(chunkStart, chunkLen, betaArr, gCurArr, alphaArr);

            for (uint32_t localIdx = 0U; localIdx < chunkLen; ++localIdx) {
                const uint64_t workIdx = chunkStart + localIdx;
                uint64_t iN = 0ULL;
                uint32_t iHv = 0U;
                DecodeWorkIdx(workIdx, iN, iHv);
                const uint32_t iH = iHv / G_;

                const int32_t stateIdx = ssmStateIndicesGm_.GetValue(iN);
                if (stateIdx < 0) {
                    WriteZeroOut(iN, iHv);
                    continue;
                }
                const int32_t wpRaw = writePosGm_.GetValue(iN);
                const uint32_t wpU = (wpRaw > 0) ? ((static_cast<uint32_t>(wpRaw) <= maxCacheLen_)
                                                        ? static_cast<uint32_t>(wpRaw)
                                                        : maxCacheLen_)
                                                 : 0U;
                bool isFlush = (wpRaw >= static_cast<int32_t>(maxCacheLen_ - 1U));
                if (hasForceFlush_ && forceFlushGm_.GetValue(iN) != 0) {
                    isFlush = true;
                }
                ProcessValidHead(iN, iHv, iH, static_cast<uint64_t>(stateIdx), wpRaw, wpU, isFlush,
                                 betaArr[localIdx], gCurArr[localIdx], alphaArr[localIdx]);
            }
        }
    }

private:
    template <typename T>
    __aicore__ inline void BindTensor(LocalTensor<T> &tensor, uint32_t elems, uint32_t &byteOffset, bool bind)
    {
        if (bind) {
            tensor = mainBuf_.GetWithOffset<T>(elems, byteOffset);
        }
        byteOffset += ((elems * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    }

    __aicore__ inline uint32_t LayoutBuffers(bool bind)
    {
        uint32_t off = 0U;
        if constexpr (kStateIsBf16) {
            BindTensor(stateInBf16_[0], vStep_ * alignK_, off, bind);
            BindTensor(stateInBf16_[1], vStep_ * alignK_, off, bind);
            BindTensor(stateOutBf16_, vStep_ * alignK_, off, bind);
            BindTensor(stateInUb_, vStep_ * alignK_, off, bind);
        } else {
            BindTensor(stateFloat_[0], vStep_ * alignK_, off, bind);
            BindTensor(stateFloat_[1], vStep_ * alignK_, off, bind);
        }

        const uint32_t broadRows = (vStep_ > alignL_) ? vStep_ : alignL_;
        BindTensor(broadTmpInUb_, broadRows * alignK_, off, bind);
        BindTensor(kHistUb_, alignL_ * alignK_, off, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(kHistInLocal_, alignL_ * alignK_, off, bind);
            BindTensor(dHistUb_, alignL_ * vStep_, off, bind);
            BindTensor(dHistInLocal_[0], alignL_ * vStep_, off, bind);
            BindTensor(dHistInLocal_[1], alignL_ * vStep_, off, bind);
        } else {
            BindTensor(dHistFloat_[0], alignL_ * vStep_, off, bind);
            BindTensor(dHistFloat_[1], alignL_ * vStep_, off, bind);
        }

        BindTensor(qInLocal_, alignK_, off, bind);
        BindTensor(kInLocal_, alignK_, off, bind);
        BindTensor(vInLocal_, alignV_, off, bind);
        BindTensor(attnOutLocal_[0], vStep_, off, bind);
        BindTensor(attnOutLocal_[1], vStep_, off, bind);
        BindTensor(dCurOutLocal_[0], vStep_, off, bind);
        BindTensor(dCurOutLocal_[1], vStep_, off, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(kOutLocal_, alignK_, off, bind);
        }
        BindTensor(gOutLocal_, 16U, off, bind);
        BindTensor(zeroOutLocal_, alignV_, off, bind);

        BindTensor(qUb_, alignK_, off, bind);
        BindTensor(kUb_, alignK_, off, bind);
        BindTensor(qScaledUb_, alignK_, off, bind);
        BindTensor(qH0Ub_, alignK_, off, bind);
        BindTensor(kH0Ub_, alignK_, off, bind);
        BindTensor(vInUb_, alignV_, off, bind);

        BindTensor(gHistUb_, alignL_ + 16U, off, bind);
        BindTensor(wAllUb_, alignL_ + 16U, off, bind);
        BindTensor(wEffUb_, alignL_ + 16U, off, bind);
        BindTensor(rawKqUb_, alignL_ + 16U, off, bind);
        BindTensor(rawKkUb_, alignL_ + 16U, off, bind);
        BindTensor(coefQUb_, alignL_ + 16U, off, bind);
        BindTensor(coefKUb_, alignL_ + 16U, off, bind);

        BindTensor(tmpVecUb_, alignK_, off, bind);
        BindTensor(tmpSumUb_, 32U, off, bind);
        BindTensor(sqUb_, vStep_, off, bind);
        BindTensor(skUb_, vStep_, off, bind);
        BindTensor(prodQUb_, alignL_ * vStep_, off, bind);
        BindTensor(prodKUb_, alignL_ * vStep_, off, bind);
        BindTensor(dCurUb_, vStep_, off, bind);
        BindTensor(attnUb_, vStep_, off, bind);

        BindTensor(aLogUb_, alignHV_, off, bind);
        BindTensor(dtBiasUb_, alignHV_, off, bind);
        BindTensor(dtBiasInLocal_, alignHV_, off, bind);
        BindTensor(negExpAUb_, alignHV_, off, bind);

        BindTensor(aValLocal_, kBatchChunk, off, bind);
        BindTensor(bValLocal_, kBatchChunk, off, bind);
        BindTensor(aValUb_, kBatchChunk, off, bind);
        BindTensor(bValUb_, kBatchChunk, off, bind);
        BindTensor(dtTmpUb_, kBatchChunk, off, bind);
        BindTensor(negATmpUb_, kBatchChunk, off, bind);
        BindTensor(xUb_, kBatchChunk, off, bind);
        BindTensor(softUb_, kBatchChunk, off, bind);
        BindTensor(gVecUb_, kBatchChunk, off, bind);
        return off;
    }

    __aicore__ inline void PreloadHeadParams()
    {
        DataCopyParams aLogParams{1U, static_cast<uint16_t>(HV_ * sizeof(float)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(aLogUb_, aLogGm_, aLogParams, padEmpty);
        if (dtBiasIsBf16_) {
            DataCopyParams dtParams{1U, static_cast<uint16_t>(HV_ * sizeof(bfloat16_t)), 0U, 0U};
            DataCopyPad(dtBiasInLocal_, dtBiasBf16Gm_, dtParams, padEmpty);
        } else {
            DataCopyParams dtParams{1U, static_cast<uint16_t>(HV_ * sizeof(float)), 0U, 0U};
            DataCopyPad(dtBiasUb_, dtBiasFp32Gm_, dtParams, padEmpty);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        Exp<float, false>(negExpAUb_, aLogUb_, alignHV_);
        if (dtBiasIsBf16_) {
            Cast(dtBiasUb_, dtBiasInLocal_, RoundMode::CAST_NONE, alignHV_);
        }
        Duplicate<float>(vInUb_, 0.0f, alignV_);
        PipeBarrier<PIPE_V>();
        Muls<float>(negExpAUb_, negExpAUb_, -1.0f, alignHV_);
        Cast(zeroOutLocal_, vInUb_, RoundMode::CAST_RINT, alignV_);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
    }

    __aicore__ inline void ComputeBatchGates(uint64_t chunkStart, uint32_t chunkLen, float *betaArr, float *gCurArr,
                                             float *alphaArr)
    {
        const uint32_t chunkAlign = AlignUpU32(chunkLen, 16U);
        for (uint32_t k = 0U; k < chunkLen; ++k) {
            uint64_t iN = 0ULL;
            uint32_t iHv = 0U;
            DecodeWorkIdx(chunkStart + k, iN, iHv);
            const uint64_t abOff = iN * HV_ + iHv;
            aValLocal_.SetValue(k, aGm_.GetValue(abOff));
            bValLocal_.SetValue(k, bGm_.GetValue(abOff));
            dtTmpUb_.SetValue(k, dtBiasUb_.GetValue(iHv));
            negATmpUb_.SetValue(k, negExpAUb_.GetValue(iHv));
        }
        for (uint32_t k = chunkLen; k < chunkAlign; ++k) {
            aValLocal_.SetValue(k, static_cast<bfloat16_t>(0));
            bValLocal_.SetValue(k, static_cast<bfloat16_t>(0));
            dtTmpUb_.SetValue(k, 0.0f);
            negATmpUb_.SetValue(k, 0.0f);
        }
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);

        Cast(aValUb_, aValLocal_, RoundMode::CAST_NONE, chunkAlign);
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);
        PipeBarrier<PIPE_V>();

        Sigmoid<float, false>(bValUb_, bValUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValLocal_, bValUb_, RoundMode::CAST_RINT, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);

        Add<float>(xUb_, aValUb_, dtTmpUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Mins<float>(softUb_, xUb_, kSoftplusThreshold, chunkAlign);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(softUb_, softUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Adds<float>(softUb_, softUb_, 1.0f, chunkAlign);
        PipeBarrier<PIPE_V>();
        Ln(softUb_, softUb_, chunkAlign);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);

        for (uint32_t k = 0U; k < chunkLen; ++k) {
            betaArr[k] = bValUb_.GetValue(k);
            const float x = xUb_.GetValue(k);
            const float sp = (x > kSoftplusThreshold) ? x : softUb_.GetValue(k);
            const float g = negATmpUb_.GetValue(k) * sp;
            gCurArr[k] = g;
            gVecUb_.SetValue(k, g);
        }
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);
        Exp<float, false>(gVecUb_, gVecUb_, chunkAlign);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        for (uint32_t k = 0U; k < chunkLen; ++k) {
            alphaArr[k] = gVecUb_.GetValue(k);
        }
    }

    __aicore__ inline void WriteZeroOut(uint64_t iN, uint32_t iHv)
    {
        SetFlag<HardEvent::V_MTE3>(evVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evVMte3_);
        const uint64_t outOff = (iN * HV_ + iHv) * realV_;
        DataCopyParams outParams{1U, static_cast<uint16_t>(realV_ * sizeof(bfloat16_t)), 0U, 0U};
        DataCopyPad(attnOutGm_[outOff], zeroOutLocal_, outParams);
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    __aicore__ inline void RowMatVec(const LocalTensor<float> &dstVec, const LocalTensor<float> &mat,
                                     const LocalTensor<float> &vec, uint32_t rows)
    {
        gdn_replayssm_arch22_detail::RowMatVec(dstVec, mat, vec, broadTmpInUb_, rows, alignK_);
    }

    __aicore__ inline void RowMatVec2(const LocalTensor<float> &dstVec0, const LocalTensor<float> &dstVec1,
                                      const LocalTensor<float> &mat, const LocalTensor<float> &vec0,
                                      const LocalTensor<float> &vec1, uint32_t rows)
    {
        const uint32_t broadRows = (vStep_ > alignL_) ? vStep_ : alignL_;
        gdn_replayssm_arch22_detail::RowMatVec2(dstVec0, dstVec1, mat, vec0, vec1, broadTmpInUb_, broadRows, rows,
                                                alignK_);
    }

    __aicore__ inline void EnsureKeyHeadAndHistPrepared(uint64_t iN, uint32_t iH, uint64_t stateIdx, uint32_t wpU,
                                                        bool isFlush)
    {
        const bool needQK = (cachedN_ != iN || cachedH_ != iH);
        const bool needHist = (wpU > 0U) && !(kHistCached_ && kHistCachedN_ == iN && kHistCachedH_ == iH);
        if (!needQK && !needHist) {
            return;
        }

        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        if (needQK) {
            const uint64_t tokBase = iN * tokenStrideElems_;
            const uint64_t qOff = tokBase + static_cast<uint64_t>(iH) * realK_;
            const uint64_t kOff = tokBase + static_cast<uint64_t>(H_ + iH) * realK_;
            DataCopyExtParams qkParams{1U, static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> qkPad{kPad > 0U, 0U, kPad, static_cast<bfloat16_t>(0)};
            DataCopyPad(qInLocal_, mixQkvGm_[qOff], qkParams, qkPad);
            DataCopyPad(kInLocal_, mixQkvGm_[kOff], qkParams, qkPad);
        }
        if (needHist) {
            const uint64_t kHistOff = (stateIdx * H_ + iH) * maxCacheLen_ * realK_;
            DataCopyExtParams kHistParams{static_cast<uint16_t>(wpU),
                                          static_cast<uint32_t>(realK_ * sizeof(RingT)), 0U, 0U, 0U};
            DataCopyPadExtParams<RingT> kHistPad{kPad > 0U, 0U, kPad, static_cast<RingT>(0)};
            if constexpr (kRingIsBf16) {
                DataCopyPad(kHistInLocal_, kCacheGm_[kHistOff], kHistParams, kHistPad);
            } else {
                DataCopyPad(kHistUb_, kCacheGm_[kHistOff], kHistParams, kHistPad);
            }
        }

        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        if (needQK) {
            Cast(qUb_, qInLocal_, RoundMode::CAST_NONE, alignK_);
            Cast(kUb_, kInLocal_, RoundMode::CAST_NONE, alignK_);
            if constexpr (kRingIsBf16) {
                if (needHist) {
                    Cast(kHistUb_, kHistInLocal_, RoundMode::CAST_NONE, wpU * alignK_);
                }
            }
            PipeBarrier<PIPE_V>();

            if (useQkL2Norm_) {
                Mul<float>(tmpVecUb_, qUb_, qUb_, alignK_);
                PipeBarrier<PIPE_V>();
                ReduceSumRowsReuseSource(tmpSumUb_[0], tmpVecUb_, 1U, alignK_);
                Mul<float>(tmpVecUb_, kUb_, kUb_, alignK_);
                PipeBarrier<PIPE_V>();
                ReduceSumRowsReuseSource(tmpSumUb_[8], tmpVecUb_, 1U, alignK_);
                Adds<float>(tmpSumUb_, tmpSumUb_, kL2NormEps, 16U);
                PipeBarrier<PIPE_V>();
                Rsqrt<float>(tmpSumUb_, tmpSumUb_, 16U);
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                const float invQ = tmpSumUb_.GetValue(0U);
                const float invK = tmpSumUb_.GetValue(8U);
                Muls<float>(qUb_, qUb_, invQ, realK_);
                Muls<float>(kUb_, kUb_, invK, realK_);
                PipeBarrier<PIPE_V>();
            }

            if constexpr (kRingIsBf16) {
                Cast(kOutLocal_, kUb_, RoundMode::CAST_RINT, alignK_);
            }
            Muls<float>(qScaledUb_, qUb_, scale_, alignK_);
            PipeBarrier<PIPE_V>();

            Mul<float>(tmpVecUb_, kUb_, qScaledUb_, alignK_);
            PipeBarrier<PIPE_V>();
            ReduceSumRowsReuseSource(tmpSumUb_, tmpVecUb_, 1U, alignK_);
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            curKq_ = tmpSumUb_.GetValue(0);

            cachedN_ = iN;
            cachedH_ = iH;
            kHistCached_ = false;
        } else if (needHist) {
            if constexpr (kRingIsBf16) {
                Cast(kHistUb_, kHistInLocal_, RoundMode::CAST_NONE, wpU * alignK_);
                PipeBarrier<PIPE_V>();
            }
        }

        if (needHist) {
            if (!isFlush) {
                RowMatVec2(rawKqUb_, rawKkUb_, kHistUb_, qScaledUb_, kUb_, wpU);
            }
            kHistCached_ = true;
            kHistCachedN_ = iN;
            kHistCachedH_ = iH;
        }
    }

    __aicore__ inline void IssueStateAndDCacheLoad(uint32_t buf, uint64_t stateIdx, uint32_t iHv, uint32_t vStart,
                                                   uint32_t curSingleV, uint32_t curAlignV, uint32_t wpU)
    {
        if (wpU > 0U) {
            const uint64_t dOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ * realV_) + vStart;
            const uint32_t dSrcStride = (realV_ - curSingleV) * static_cast<uint32_t>(sizeof(RingT));
            const uint8_t dPadLen = static_cast<uint8_t>(curAlignV - curSingleV);
            DataCopyExtParams dParams{static_cast<uint16_t>(wpU),
                                      static_cast<uint32_t>(curSingleV * sizeof(RingT)), dSrcStride, 0U, 0U};
            DataCopyPadExtParams<RingT> dPad{dPadLen > 0U, 0U, dPadLen, static_cast<RingT>(0)};
            if constexpr (kRingIsBf16) {
                DataCopyPad(dHistInLocal_[buf], dCacheGm_[dOff], dParams, dPad);
            } else {
                DataCopyPad(dHistFloat_[buf], dCacheGm_[dOff], dParams, dPad);
            }
        }

        const uint64_t stOff = stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart) * realK_;
        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        DataCopyExtParams stParams{static_cast<uint16_t>(curSingleV),
                                   static_cast<uint32_t>(realK_ * sizeof(StateT)), 0U, 0U, 0U};
        DataCopyPadExtParams<StateT> stPad{kPad > 0U, 0U, kPad, static_cast<StateT>(0)};
        if constexpr (kStateIsBf16) {
            DataCopyPad(stateInBf16_[buf], initStateGm_[stOff], stParams, stPad);
        } else {
            DataCopyPad(stateFloat_[buf], initStateGm_[stOff], stParams, stPad);
        }
        SetFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
    }

    __aicore__ inline void ProcessValidHead(uint64_t iN, uint32_t iHv, uint32_t iH, uint64_t stateIdx, int32_t wpRaw,
                                            uint32_t wpU, bool isFlush, float betaVal, float gCur, float alphaCur)
    {
        EnsureKeyHeadAndHistPrepared(iN, iH, stateIdx, wpU, isFlush);

        const uint64_t vGlobalOff = iN * tokenStrideElems_ + 2ULL * H_ * realK_ + static_cast<uint64_t>(iHv) * realV_;
        const uint8_t vPad = static_cast<uint8_t>(alignV_ - realV_);
        DataCopyExtParams vParams{1U, static_cast<uint32_t>(realV_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> vPadExt{vPad > 0U, 0U, vPad, static_cast<bfloat16_t>(0)};
        DataCopyPad(vInLocal_, mixQkvGm_[vGlobalOff], vParams, vPadExt);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);

        DataCopyPadParams padEmpty;
        if (wpU > 0U) {
            const uint64_t gHistOff = (stateIdx * HV_ + iHv) * maxCacheLen_;
            DataCopyParams gParams{1U, static_cast<uint16_t>(wpU * sizeof(float)), 0U, 0U};
            DataCopyPad(gHistUb_, gCacheGm_[gHistOff], gParams, padEmpty);
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
        }

        const uint32_t numVTiles = (realV_ + vStep_ - 1U) / vStep_;
        {
            const uint32_t curSingleV0 = (realV_ < vStep_) ? realV_ : vStep_;
            const uint32_t curAlignV0 = AlignUpU32(curSingleV0, 16U);
            IssueStateAndDCacheLoad(0U, stateIdx, iHv, 0U, curSingleV0, curAlignV0, wpU);
        }

        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Cast(vInUb_, vInLocal_, RoundMode::CAST_NONE, alignV_);

        float totalDecay = 1.0f;
        if (wpU > 0U) {
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            float suffix = 0.0f;
            for (int32_t j = static_cast<int32_t>(wpU) - 1; j >= 0; --j) {
                const float gJ = gHistUb_.GetValue(static_cast<uint32_t>(j));
                gHistUb_.SetValue(static_cast<uint32_t>(j), suffix);
                suffix += gJ;
            }
            gHistUb_.SetValue(wpU, suffix);
            SetFlag<HardEvent::S_V>(evSV_);
            WaitFlag<HardEvent::S_V>(evSV_);

            const uint32_t expCount = AlignUpU32(wpU + 1U, 16U);
            Exp<float, false>(wAllUb_, gHistUb_, expCount);
            PipeBarrier<PIPE_V>();
            Muls<float>(wEffUb_, wAllUb_, alphaCur, expCount);
            PipeBarrier<PIPE_V>();
            if (!isFlush) {
                Mul<float>(coefQUb_, wEffUb_, rawKqUb_, wpU);
                Mul<float>(coefKUb_, wEffUb_, rawKkUb_, wpU);
            }
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);

            totalDecay = wAllUb_.GetValue(wpU);
        }

        if (!isFlush) {
            const float qkScale = totalDecay * alphaCur;
            Muls<float>(qH0Ub_, qScaledUb_, qkScale, alignK_);
            Muls<float>(kH0Ub_, kUb_, qkScale, alignK_);
            PipeBarrier<PIPE_V>();
        }

        const bool writeRing = (!isFlush) && (wpRaw >= 0) && (wpU < maxCacheLen_);
        bool wroteKG = false;
        if (writeRing) {
            Duplicate<float>(gOutLocal_, gCur, 8U);
            SetFlag<HardEvent::V_MTE3>(evVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evVMte3_);
            const uint64_t gDstOff = (stateIdx * HV_ + iHv) * maxCacheLen_ + wpU;
            DataCopyPad(gCacheRefGm_[gDstOff], gOutLocal_, {1U, static_cast<uint16_t>(sizeof(float)), 0U, 0U});
            if ((iHv % G_) == 0U) {
                const uint64_t kDstOff = ((stateIdx * H_ + iH) * maxCacheLen_ + wpU) * realK_;
                if constexpr (kRingIsBf16) {
                    DataCopyPad(kCacheRefGm_[kDstOff], kOutLocal_,
                                {1U, static_cast<uint16_t>(realK_ * sizeof(RingT)), 0U, 0U});
                } else {
                    DataCopyPad(kCacheRefGm_[kDstOff], kUb_,
                                {1U, static_cast<uint16_t>(realK_ * sizeof(RingT)), 0U, 0U});
                }
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            wroteKG = true;
        }

        const uint8_t stateRowStride = static_cast<uint8_t>(alignK_ / kFp32PerBlock);
        bool outDonePending[2] = {false, false};

        for (uint32_t t = 0U; t < numVTiles; ++t) {
            const uint32_t buf = t & 1U;
            const uint32_t vStart = t * vStep_;
            const uint32_t remV = realV_ - vStart;
            const uint32_t curSingleV = (remV < vStep_) ? remV : vStep_;
            const uint32_t curAlignV = AlignUpU32(curSingleV, 16U);

            if (t + 1U < numVTiles) {
                const uint32_t nxt = (t + 1U) & 1U;
                const uint32_t nxtStart = (t + 1U) * vStep_;
                const uint32_t nxtRemV = realV_ - nxtStart;
                const uint32_t nxtSingleV = (nxtRemV < vStep_) ? nxtRemV : vStep_;
                const uint32_t nxtAlignV = AlignUpU32(nxtSingleV, 16U);
                if (t >= 1U) {
                    if (outDonePending[nxt]) {
                        WaitFlag<HardEvent::MTE3_V>(evOutDone_[nxt]);
                        outDonePending[nxt] = false;
                    }
                    SetFlag<HardEvent::V_MTE2>(evVMte2_);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2_);
                }
                IssueStateAndDCacheLoad(nxt, stateIdx, iHv, nxtStart, nxtSingleV, nxtAlignV, wpU);
            }

            WaitFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
            LocalTensor<float> curStateUb;
            if constexpr (kStateIsBf16) {
                Cast(stateInUb_, stateInBf16_[buf], RoundMode::CAST_NONE, curSingleV * alignK_);
                curStateUb = stateInUb_;
            } else {
                curStateUb = stateFloat_[buf];
            }

            LocalTensor<float> curDHistUb;
            if constexpr (kRingIsBf16) {
                if (wpU > 0U) {
                    Cast(dHistUb_, dHistInLocal_[buf], RoundMode::CAST_NONE, wpU * curAlignV);
                }
                curDHistUb = dHistUb_;
            } else {
                curDHistUb = dHistFloat_[buf];
            }
            PipeBarrier<PIPE_V>();

            if (!isFlush) {
                RowMatVec(skUb_, curStateUb, kH0Ub_, curSingleV);
                RowMatVec(sqUb_, curStateUb, qH0Ub_, curSingleV);

                if (wpU > 0U) {
                    const uint8_t brcbRepeats = static_cast<uint8_t>(AlignUpU32(wpU, kFp32PerBlock) / kFp32PerBlock);
                    const uint32_t broadKOff = alignL_ * kFp32PerBlock;
                    const uint8_t vRowStride = static_cast<uint8_t>(curAlignV / kFp32PerBlock);
                    const uint64_t vMask = (curAlignV == 64U) ? ~0ULL : ((1ULL << curAlignV) - 1ULL);
                    Brcb(broadTmpInUb_[0], coefQUb_, brcbRepeats, {1U, 8U});
                    Brcb(broadTmpInUb_[broadKOff], coefKUb_, brcbRepeats, {1U, 8U});
                    PipeBarrier<PIPE_V>();

                    SetMaskNorm();
                    SetVectorMask<float, MaskMode::NORMAL>(0ULL, vMask);
                    Mul<float, false>(prodQUb_, curDHistUb, broadTmpInUb_[0], MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(wpU), {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                    Mul<float, false>(prodKUb_, curDHistUb, broadTmpInUb_[broadKOff], MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(wpU), {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                    ResetMask();
                    PipeBarrier<PIPE_V>();

                    uint32_t remRows = wpU;
                    while (remRows > 1U) {
                        const uint32_t half = remRows >> 1U;
                        const uint32_t hiStart = remRows - half;
                        Add<float>(prodQUb_[0], prodQUb_[0], prodQUb_[hiStart * curAlignV], half * curAlignV);
                        Add<float>(prodKUb_[0], prodKUb_[0], prodKUb_[hiStart * curAlignV], half * curAlignV);
                        PipeBarrier<PIPE_V>();
                        remRows = hiStart;
                    }
                    Add<float>(sqUb_, sqUb_, prodQUb_[0], curSingleV);
                    Add<float>(skUb_, skUb_, prodKUb_[0], curSingleV);
                    PipeBarrier<PIPE_V>();
                }

                Sub<float>(dCurUb_, vInUb_[vStart], skUb_, curSingleV);
                PipeBarrier<PIPE_V>();
                Muls<float>(dCurUb_, dCurUb_, betaVal, curSingleV);
                PipeBarrier<PIPE_V>();
                Axpy<float, float>(sqUb_, dCurUb_, curKq_, curSingleV);
                PipeBarrier<PIPE_V>();

                if (outDonePending[buf]) {
                    WaitFlag<HardEvent::MTE3_V>(evOutDone_[buf]);
                    outDonePending[buf] = false;
                }
                Cast(attnOutLocal_[buf], sqUb_, RoundMode::CAST_RINT, curSingleV);
                if constexpr (kRingIsBf16) {
                    Cast(dCurOutLocal_[buf], dCurUb_, RoundMode::CAST_RINT, curSingleV);
                } else {
                    Adds<float>(dCurOutLocal_[buf], dCurUb_, 0.0f, curSingleV);
                }

                SetFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                WaitFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                const uint64_t outOff = (iN * HV_ + iHv) * realV_ + vStart;
                DataCopyPad(attnOutGm_[outOff], attnOutLocal_[buf],
                            {1U, static_cast<uint16_t>(curSingleV * sizeof(bfloat16_t)), 0U, 0U});
                if (writeRing) {
                    const uint64_t dDstOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ + wpU) * realV_ + vStart;
                    DataCopyPad(dCacheRefGm_[dDstOff], dCurOutLocal_[buf],
                                {1U, static_cast<uint16_t>(curSingleV * sizeof(RingT)), 0U, 0U});
                }
                SetFlag<HardEvent::MTE3_V>(evOutDone_[buf]);
                outDonePending[buf] = true;
            } else {
                const float stateDecay = (wpU > 0U) ? (totalDecay * alphaCur) : alphaCur;
                Muls<float>(curStateUb, curStateUb, stateDecay, curSingleV * alignK_);
                if (wpU > 0U) {
                    const uint8_t brcbRepeats = static_cast<uint8_t>(AlignUpU32(wpU, kFp32PerBlock) / kFp32PerBlock);
                    Brcb(broadTmpInUb_, wEffUb_, brcbRepeats, {1U, 8U});
                }
                PipeBarrier<PIPE_V>();

                if (wpU > 0U) {
                    const uint8_t vRowStride = static_cast<uint8_t>(curAlignV / kFp32PerBlock);
                    const uint64_t vMask = (curAlignV == 64U) ? ~0ULL : ((1ULL << curAlignV) - 1ULL);
                    SetMaskNorm();
                    SetVectorMask<float, MaskMode::NORMAL>(0ULL, vMask);
                    Mul<float, false>(curDHistUb, curDHistUb, broadTmpInUb_, MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(wpU), {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                    ResetMask();
                    PipeBarrier<PIPE_V>();
                }

                if (wpU > 0U) {
                    const uint32_t brcbStride = curAlignV * kFp32PerBlock;
                    const uint32_t brcbChunk = alignK_ / kFp32PerBlock;
                    SetMaskNorm();
                    ResetMask();
                    for (uint32_t jBase = 0U; jBase < wpU; jBase += brcbChunk) {
                        const uint32_t jEnd = (jBase + brcbChunk < wpU) ? (jBase + brcbChunk) : wpU;
                        for (uint32_t j = jBase; j < jEnd; ++j) {
                            const uint32_t dRowOff = j * curAlignV;
                            const uint32_t bOff = (j - jBase) * brcbStride;
                            Brcb(broadTmpInUb_[bOff], curDHistUb[dRowOff], curAlignV / kFp32PerBlock, {1U, 8U});
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t j = jBase; j < jEnd; ++j) {
                            const uint32_t kRowOff = j * alignK_;
                            const uint32_t bOff = (j - jBase) * brcbStride;
                            for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
                                MulAddDst<float, float, false>(curStateUb[kOff], broadTmpInUb_[bOff],
                                                               kHistUb_[kRowOff + kOff], MASK_PLACEHOLDER,
                                                               static_cast<uint8_t>(curSingleV),
                                                               {1U, 0U, 1U, stateRowStride, 1U, 0U});
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }

                RowMatVec(skUb_, curStateUb, kUb_, curSingleV);
                Sub<float>(dCurUb_, vInUb_[vStart], skUb_, curSingleV);
                PipeBarrier<PIPE_V>();
                Muls<float>(dCurUb_, dCurUb_, betaVal, curSingleV);
                PipeBarrier<PIPE_V>();

                Brcb(broadTmpInUb_, dCurUb_, curAlignV / kFp32PerBlock, {1U, 8U});
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                ResetMask();
                for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
                    MulAddDst<float, float, false>(curStateUb[kOff], broadTmpInUb_, kUb_[kOff], MASK_PLACEHOLDER,
                                                   static_cast<uint8_t>(curSingleV),
                                                   {1U, 0U, 1U, stateRowStride, 1U, 0U});
                }
                PipeBarrier<PIPE_V>();

                RowMatVec(attnUb_, curStateUb, qScaledUb_, curSingleV);
                if (outDonePending[buf]) {
                    WaitFlag<HardEvent::MTE3_V>(evOutDone_[buf]);
                    outDonePending[buf] = false;
                }
                Cast(attnOutLocal_[buf], attnUb_, RoundMode::CAST_RINT, curSingleV);

                if constexpr (kStateIsBf16) {
                    const uint32_t prevBuf = (t - 1U) & 1U;
                    if (t > 0U && outDonePending[prevBuf]) {
                        WaitFlag<HardEvent::MTE3_V>(evOutDone_[prevBuf]);
                        outDonePending[prevBuf] = false;
                    }
                    Cast(stateOutBf16_, curStateUb, RoundMode::CAST_RINT, curSingleV * alignK_);
                }
                SetFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                WaitFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                const uint64_t stOutOff =
                    stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart) * realK_;
                if constexpr (kStateIsBf16) {
                    DataCopyPad(stateRefGm_[stOutOff], stateOutBf16_,
                                {static_cast<uint16_t>(curSingleV),
                                 static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
                } else {
                    DataCopyPad(stateRefGm_[stOutOff], curStateUb,
                                {static_cast<uint16_t>(curSingleV),
                                 static_cast<uint16_t>(realK_ * sizeof(float)), 0U, 0U});
                }
                const uint64_t outOff = (iN * HV_ + iHv) * realV_ + vStart;
                DataCopyPad(attnOutGm_[outOff], attnOutLocal_[buf],
                            {1U, static_cast<uint16_t>(curSingleV * sizeof(bfloat16_t)), 0U, 0U});
                SetFlag<HardEvent::MTE3_V>(evOutDone_[buf]);
                outDonePending[buf] = true;
            }
        }

        if (wroteKG) {
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        for (uint32_t w = 0U; w < 2U; ++w) {
            if (outDonePending[w]) {
                WaitFlag<HardEvent::MTE3_V>(evOutDone_[w]);
            }
        }
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
    }

private:
    GlobalTensor<bfloat16_t> mixQkvGm_;
    GlobalTensor<bfloat16_t> aGm_;
    GlobalTensor<bfloat16_t> bGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<bfloat16_t> dtBiasBf16Gm_;
    GlobalTensor<float> dtBiasFp32Gm_;
    GlobalTensor<StateT> initStateGm_;
    GlobalTensor<RingT> dCacheGm_;
    GlobalTensor<RingT> kCacheGm_;
    GlobalTensor<float> gCacheGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<int32_t> writePosGm_;
    GlobalTensor<int32_t> forceFlushGm_;

    GlobalTensor<bfloat16_t> attnOutGm_;
    GlobalTensor<StateT> stateRefGm_;
    GlobalTensor<RingT> dCacheRefGm_;
    GlobalTensor<RingT> kCacheRefGm_;
    GlobalTensor<float> gCacheRefGm_;

    TPipe *pipe_ = nullptr;
    TBuf<TPosition::VECCALC> mainBuf_;

    LocalTensor<bfloat16_t> stateInBf16_[2];
    LocalTensor<bfloat16_t> stateOutBf16_;
    LocalTensor<float> stateInUb_;
    LocalTensor<float> stateFloat_[2];

    LocalTensor<float> broadTmpInUb_;
    LocalTensor<float> kHistUb_;
    LocalTensor<bfloat16_t> kHistInLocal_;
    LocalTensor<float> dHistUb_;
    LocalTensor<bfloat16_t> dHistInLocal_[2];
    LocalTensor<float> dHistFloat_[2];

    LocalTensor<bfloat16_t> qInLocal_;
    LocalTensor<bfloat16_t> kInLocal_;
    LocalTensor<bfloat16_t> vInLocal_;
    LocalTensor<bfloat16_t> attnOutLocal_[2];
    LocalTensor<RingT> dCurOutLocal_[2];
    LocalTensor<bfloat16_t> kOutLocal_;
    LocalTensor<float> gOutLocal_;
    LocalTensor<bfloat16_t> zeroOutLocal_;

    LocalTensor<float> qUb_;
    LocalTensor<float> kUb_;
    LocalTensor<float> qScaledUb_;
    LocalTensor<float> qH0Ub_;
    LocalTensor<float> kH0Ub_;
    LocalTensor<float> vInUb_;

    LocalTensor<float> gHistUb_;
    LocalTensor<float> wAllUb_;
    LocalTensor<float> wEffUb_;
    LocalTensor<float> rawKqUb_;
    LocalTensor<float> rawKkUb_;
    LocalTensor<float> coefQUb_;
    LocalTensor<float> coefKUb_;

    LocalTensor<float> tmpVecUb_;
    LocalTensor<float> tmpSumUb_;
    LocalTensor<float> sqUb_;
    LocalTensor<float> skUb_;
    LocalTensor<float> prodQUb_;
    LocalTensor<float> prodKUb_;
    LocalTensor<float> dCurUb_;
    LocalTensor<float> attnUb_;

    LocalTensor<float> aLogUb_;
    LocalTensor<float> dtBiasUb_;
    LocalTensor<bfloat16_t> dtBiasInLocal_;
    LocalTensor<float> negExpAUb_;

    LocalTensor<bfloat16_t> aValLocal_;
    LocalTensor<bfloat16_t> bValLocal_;
    LocalTensor<float> aValUb_;
    LocalTensor<float> bValUb_;
    LocalTensor<float> dtTmpUb_;
    LocalTensor<float> negATmpUb_;
    LocalTensor<float> xUb_;
    LocalTensor<float> softUb_;
    LocalTensor<float> gVecUb_;

    event_t evMte2V_{};
    event_t evMte2S_{};
    event_t evVS_{};
    event_t evSV_{};
    event_t evVMte3_{};
    event_t evMte3V_{};
    event_t evVMte2_{};
    event_t evMte3Mte2_{};

    event_t evTileReady_[2]{};
    event_t evOutReady_[2]{};
    event_t evOutDone_[2]{};

    uint32_t B_;
    uint32_t H_;
    uint32_t HV_;
    uint32_t G_;
    uint32_t realK_;
    uint32_t realV_;
    uint32_t maxCacheLen_;
    uint32_t alignK_;
    uint32_t alignV_;
    uint32_t alignL_;
    uint32_t alignHV_;
    uint32_t vStep_;
    uint32_t tokenStrideElems_;
    bool hasForceFlush_;
    bool useQkL2Norm_;
    bool dtBiasIsBf16_;
    uint64_t stateSlotStride_;
    float scale_;

    uint64_t blockIdx_;
    uint64_t blockNum_;
    uint64_t cachedN_;
    uint32_t cachedH_;
    bool kHistCached_;
    uint64_t kHistCachedN_;
    uint32_t kHistCachedH_;
    float curKq_;
};

template <typename StateT, typename RingT>
class FusedLinearReplaySsmDecodeCubeMixKernel
{
    static constexpr bool kStateIsBf16 = IsSameType<StateT, bfloat16_t>::value;
    static constexpr bool kRingIsBf16 = IsSameType<RingT, bfloat16_t>::value;
    static constexpr uint32_t kC0 = kStateIsBf16 ? 16U : 8U;
    static constexpr uint32_t kBatchChunk = 64U;
    static constexpr uint32_t kCubeBatch = 16U;
    static constexpr uint32_t kFlushBatch = 8U;
    static constexpr uint32_t kMaxFlushKPad = 48U;
    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};

    // Workspace layout inside each AIC core's slice (832 KB for BF16 state, 1280 KB for FP32 state):
    // wsQkBatchGm_[2] : 2 * (16 * 2 * 128 * sizeof(StateT)) <= 128 KB ([0, 128 KB))
    // wsSqkBatchGm_[2]: 2 * (16 * 2 * 128 * 4)              <= 256 KB ([128 KB, 384 KB))
    // wsDFlushBatchGm_:  8 * 48 * 128 * sizeof(StateT)      = 96 KB (bf16) / 192 KB (fp32)
    // wsKFlushBatchGm_:  8 * 48 * 128 * sizeof(StateT)      = 96 KB (bf16) / 192 KB (fp32)
    // wsDeltaHBatchGm_:  8 * 128 * 128 * sizeof(StateT)     = 256 KB (bf16) / 512 KB (fp32)
    static constexpr uint64_t kWsQkOff0 = 0ULL;
    static constexpr uint64_t kWsQkOff1 = 64ULL * 1024ULL;
    static constexpr uint64_t kWsSqkOff0 = 128ULL * 1024ULL;
    static constexpr uint64_t kWsSqkOff1 = 256ULL * 1024ULL;
    static constexpr uint64_t kWsDFlushOff = 384ULL * 1024ULL;
    static constexpr uint64_t kWsKFlushOff = kStateIsBf16 ? (480ULL * 1024ULL) : (576ULL * 1024ULL);
    static constexpr uint64_t kWsDeltaHOff = kStateIsBf16 ? (576ULL * 1024ULL) : (768ULL * 1024ULL);

    static constexpr uint32_t kL1ASlotElems = kMaxFlushKPad * 128U;  // 12 KB bf16 / 24 KB fp32
    static constexpr uint32_t kL1BSlotElems = 128U * 128U;           // 32 KB bf16 / 64 KB fp32
    static constexpr uint32_t kL0ASlotElems = 128U * kMaxFlushKPad;  // 12 KB bf16 / 24 KB fp32
    static constexpr uint32_t kL0BSlotElems = 128U * 128U;           // 32 KB bf16 / 64 KB fp32 (single-buf Cube1)
    static constexpr uint32_t kL0CSlotElems = 128U * 128U;           // 64 KB per slot (fp32)

    static constexpr float kL2NormEps = 1e-6f;
    static constexpr float kSoftplusThreshold = 20.0f;

    struct BatchMeta {
        uint32_t validCnt;
        uint32_t flushTotal;
        uint64_t iNArr[kCubeBatch];
        uint32_t iHvArr[kCubeBatch];
        uint32_t iHArr[kCubeBatch];
        uint64_t stateIdxArr[kCubeBatch];
        int32_t wpRawArr[kCubeBatch];
        uint32_t wpUArr[kCubeBatch];
        bool isFlushArr[kCubeBatch];
        uint32_t flushSlotIdx[kCubeBatch];
        float betaSlotArr[kCubeBatch];
        float gCurSlotArr[kCubeBatch];
        float alphaSlotArr[kCubeBatch];
        float curKqSlotArr[kCubeBatch];
        float h0DecaySlotArr[kCubeBatch];
    };

public:
    __aicore__ inline FusedLinearReplaySsmDecodeCubeMixKernel(
        const optiling::SglFusedLinearReplayssmDecodeTilingData &td)
        : B_(td.b),
          H_(td.h),
          HV_(td.hv),
          G_(td.hv / td.h),
          realK_(td.k),
          realV_(td.v),
          maxCacheLen_(td.maxCacheLen),
          alignK_(td.alignK),
          kAligned16_(AlignUpU32(td.k, 16U)),
          alignV_(td.alignV),
          alignL_(td.alignL),
          alignHV_(td.alignHV),
          usedAicCores_(td.usedAicCores),
          aicWsStrideBytes_(td.aicWsStrideBytes),
          tokenStrideElems_(2U * td.h * td.k + td.hv * td.v),
          hasForceFlush_(td.hasForceFlush != 0U),
          useQkL2Norm_(td.useQkL2Norm != 0U),
          dtBiasIsBf16_(td.dtBiasIsBf16 != 0U),
          stateSlotStride_(td.stateSlotStride),
          scale_(td.scale)
    {
        if ASCEND_IS_AIC {
            aicId_ = static_cast<uint64_t>(GetBlockIdx());
            subIdx_ = 0U;
        } else {
            aicId_ = static_cast<uint64_t>(GetBlockIdx() / 2U);
            subIdx_ = static_cast<uint32_t>(GetSubBlockIdx());
        }
        const uint32_t vHalf0 = (realV_ <= 64U) ? realV_ : 64U;
        if (subIdx_ == 0U) {
            vStart_ = 0U;
            curSingleV_ = vHalf0;
        } else {
            vStart_ = vHalf0;
            curSingleV_ = (realV_ > vHalf0) ? (realV_ - vHalf0) : 0U;
        }
        curAlignV_ = AlignUpU32((curSingleV_ > 0U) ? curSingleV_ : 16U, 16U);
    }

    __aicore__ inline void Init(GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR initialState, GM_ADDR dCache, GM_ADDR kCache, GM_ADDR gCache,
                                GM_ADDR ssmStateIndices, GM_ADDR writePos, GM_ADDR forceFlush, GM_ADDR out,
                                GM_ADDR stateRef, GM_ADDR dCacheRef, GM_ADDR kCacheRef, GM_ADDR gCacheRef,
                                __gm__ uint8_t *userWs, TPipe *pipe)
    {
        pipe_ = pipe;

        initStateGm_.SetGlobalBuffer((__gm__ StateT *)initialState);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices);
        writePosGm_.SetGlobalBuffer((__gm__ int32_t *)writePos);
        if (hasForceFlush_) {
            forceFlushGm_.SetGlobalBuffer((__gm__ int32_t *)forceFlush);
        }

        __gm__ uint8_t *wsBase = userWs + aicId_ * aicWsStrideBytes_;
        wsQkBatchGm_[0].SetGlobalBuffer((__gm__ StateT *)(wsBase + kWsQkOff0));
        wsQkBatchGm_[1].SetGlobalBuffer((__gm__ StateT *)(wsBase + kWsQkOff1));
        wsSqkBatchGm_[0].SetGlobalBuffer((__gm__ float *)(wsBase + kWsSqkOff0));
        wsSqkBatchGm_[1].SetGlobalBuffer((__gm__ float *)(wsBase + kWsSqkOff1));
        wsDFlushBatchGm_.SetGlobalBuffer((__gm__ StateT *)(wsBase + kWsDFlushOff));
        wsKFlushBatchGm_.SetGlobalBuffer((__gm__ StateT *)(wsBase + kWsKFlushOff));
        wsDeltaHBatchGm_.SetGlobalBuffer((__gm__ StateT *)(wsBase + kWsDeltaHOff));

        if ASCEND_IS_AIC {
            const uint32_t l0BBytes = kStateIsBf16 ? (2U * kL0BSlotElems * static_cast<uint32_t>(sizeof(StateT)))
                                                   : (kL0BSlotElems * static_cast<uint32_t>(sizeof(StateT)));
            pipe_->InitBuffer(bufL1A_, 2U * kL1ASlotElems * sizeof(StateT));
            pipe_->InitBuffer(bufL1B_, 2U * kL1BSlotElems * sizeof(StateT));
            pipe_->InitBuffer(bufL0A_, 2U * kL0ASlotElems * sizeof(StateT));
            pipe_->InitBuffer(bufL0B_, l0BBytes);
            pipe_->InitBuffer(bufL0C_, 2U * kL0CSlotElems * sizeof(float));

            l1A_ = bufL1A_.Get<StateT>();
            l1B_ = bufL1B_.Get<StateT>();
            l0A_ = bufL0A_.Get<StateT>();
            l0B_ = bufL0B_.Get<StateT>();
            l0C_ = bufL0C_.Get<float>();

            for (uint32_t s = 0U; s < 2U; ++s) {
                evMte2Mte1_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_MTE1>());
                evMte1Mte2_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE1_MTE2>());
                evMte1M_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE1_M>());
                evMMte1_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::M_MTE1>());
                evMFix_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::M_FIX>());
                evFixM_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::FIX_M>());
            }
            return;
        }

        mixQkvGm_.SetGlobalBuffer((__gm__ bfloat16_t *)mixedQkv);
        aGm_.SetGlobalBuffer((__gm__ bfloat16_t *)a);
        bGm_.SetGlobalBuffer((__gm__ bfloat16_t *)b);
        aLogGm_.SetGlobalBuffer((__gm__ float *)aLog);
        if (dtBiasIsBf16_) {
            dtBiasBf16Gm_.SetGlobalBuffer((__gm__ bfloat16_t *)dtBias);
        } else {
            dtBiasFp32Gm_.SetGlobalBuffer((__gm__ float *)dtBias);
        }
        dCacheGm_.SetGlobalBuffer((__gm__ RingT *)dCache);
        kCacheGm_.SetGlobalBuffer((__gm__ RingT *)kCache);
        gCacheGm_.SetGlobalBuffer((__gm__ float *)gCache);

        attnOutGm_.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        stateRefGm_.SetGlobalBuffer((__gm__ StateT *)stateRef);
        dCacheRefGm_.SetGlobalBuffer((__gm__ RingT *)dCacheRef);
        kCacheRefGm_.SetGlobalBuffer((__gm__ RingT *)kCacheRef);
        gCacheRefGm_.SetGlobalBuffer((__gm__ float *)gCacheRef);

        const uint32_t totalBytes = LayoutAivBuffers(false);
        pipe_->InitBuffer(mainBuf_, totalBytes);
        LayoutAivBuffers(true);

        evMte2V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evVS_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
        evSV_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_V>());
        evVMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        evMte3V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
        evMte3Mte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());
        evVMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());

        for (uint32_t s = 0U; s < 2U; ++s) {
            evTileReady_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
            evGReady_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
            evTileDone_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
            evFlushOutReady_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
            evFlushDOut_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
            evFlushKOut_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());
        }

        PreloadAivHeadParams();
    }

    __aicore__ inline void DecodeWorkIdx(uint64_t workIdx, uint64_t &iN, uint32_t &iHv) const
    {
        gdn_replayssm_arch22_detail::DecodeWorkIdx(workIdx, B_, G_, iN, iHv);
    }

    __aicore__ inline void LoadBatchMetaAic(uint64_t batchStart, uint32_t batchLen, BatchMeta &meta)
    {
        meta.validCnt = 0U;
        meta.flushTotal = 0U;
        for (uint32_t idx = 0U; idx < batchLen; ++idx) {
            const uint64_t workIdx = batchStart + idx;
            uint64_t iN = 0ULL;
            uint32_t iHv = 0U;
            DecodeWorkIdx(workIdx, iN, iHv);
            const int32_t stateIdx = ssmStateIndicesGm_.GetValue(iN);
            if (stateIdx < 0) {
                continue;
            }
            const int32_t wpRaw = writePosGm_.GetValue(iN);
            const uint32_t wpU = (wpRaw > 0) ? ((static_cast<uint32_t>(wpRaw) <= maxCacheLen_)
                                                    ? static_cast<uint32_t>(wpRaw)
                                                    : maxCacheLen_)
                                             : 0U;
            bool isFlush = (wpRaw >= static_cast<int32_t>(maxCacheLen_ - 1U));
            if (hasForceFlush_ && forceFlushGm_.GetValue(iN) != 0) {
                isFlush = true;
            }
            const uint32_t p = meta.validCnt++;
            meta.stateIdxArr[p] = static_cast<uint64_t>(stateIdx);
            meta.iHvArr[p] = iHv;
            meta.wpUArr[p] = wpU;
            meta.isFlushArr[p] = isFlush;
            if (isFlush && wpU > 0U) {
                meta.flushSlotIdx[meta.flushTotal++] = p;
            }
        }
    }

    __aicore__ inline void LoadBatchMetaAiv(uint64_t batchStart, uint32_t batchLen, const float *betaArr,
                                            const float *gCurArr, const float *alphaArr, BatchMeta &meta)
    {
        meta.validCnt = 0U;
        meta.flushTotal = 0U;
        for (uint32_t idx = 0U; idx < batchLen; ++idx) {
            const uint64_t workIdx = batchStart + idx;
            uint64_t iN = 0ULL;
            uint32_t iHv = 0U;
            DecodeWorkIdx(workIdx, iN, iHv);
            const int32_t stateIdx = ssmStateIndicesGm_.GetValue(iN);
            if (stateIdx < 0) {
                if (curSingleV_ > 0U) {
                    WriteZeroOutSlice(iN, iHv);
                }
                continue;
            }
            const int32_t wpRaw = writePosGm_.GetValue(iN);
            const uint32_t wpU = (wpRaw > 0) ? ((static_cast<uint32_t>(wpRaw) <= maxCacheLen_)
                                                    ? static_cast<uint32_t>(wpRaw)
                                                    : maxCacheLen_)
                                             : 0U;
            bool isFlush = (wpRaw >= static_cast<int32_t>(maxCacheLen_ - 1U));
            if (hasForceFlush_ && forceFlushGm_.GetValue(iN) != 0) {
                isFlush = true;
            }
            const uint32_t p = meta.validCnt++;
            meta.iNArr[p] = iN;
            meta.iHvArr[p] = iHv;
            meta.iHArr[p] = iHv / G_;
            meta.stateIdxArr[p] = static_cast<uint64_t>(stateIdx);
            meta.wpRawArr[p] = wpRaw;
            meta.wpUArr[p] = wpU;
            meta.isFlushArr[p] = isFlush;
            meta.betaSlotArr[p] = betaArr[idx];
            meta.gCurSlotArr[p] = gCurArr[idx];
            meta.alphaSlotArr[p] = alphaArr[idx];
            if (isFlush && wpU > 0U) {
                meta.flushSlotIdx[meta.flushTotal++] = p;
            }
        }
    }

    __aicore__ inline void Process()
    {
        const uint64_t totalWork = static_cast<uint64_t>(B_) * HV_;
        if (aicId_ >= totalWork || usedAicCores_ == 0U) {
            return;
        }
        const uint64_t base = totalWork / usedAicCores_;
        const uint64_t rem = totalWork % usedAicCores_;
        const uint64_t startIdx = aicId_ * base + (aicId_ < rem ? aicId_ : rem);
        const uint64_t count = base + (aicId_ < rem ? 1ULL : 0ULL);
        const uint64_t endIdx = startIdx + count;
        const uint64_t numBatches = (count + kCubeBatch - 1ULL) / kCubeBatch;
        if (numBatches == 0ULL) {
            return;
        }

        if ASCEND_IS_AIC {
            BatchMeta metaBuf[2];
            bool metaReady[2] = {false, false};
            bool cube1Launched = false;

            for (uint64_t b = 0ULL; b < numBatches; ++b) {
                const uint32_t curSlot = static_cast<uint32_t>(b & 1ULL);
                if (!metaReady[curSlot]) {
                    const uint64_t bStart = startIdx + b * kCubeBatch;
                    const uint64_t remB = endIdx - bStart;
                    const uint32_t bLen = (remB < kCubeBatch) ? static_cast<uint32_t>(remB) : kCubeBatch;
                    LoadBatchMetaAic(bStart, bLen, metaBuf[curSlot]);
                    metaReady[curSlot] = true;
                }
                BatchMeta &curMeta = metaBuf[curSlot];
                metaReady[curSlot] = false;

                if (!cube1Launched && curMeta.validCnt > 0U) {
                    const uint16_t qkFlag = curSlot ? 0x6U : 0x2U;
                    const uint16_t sqkFlag = curSlot ? 0x7U : 0x3U;
                    CrossCoreWaitFlag(qkFlag);
                    RunCube1Batch(curSlot, curMeta.validCnt, curMeta.stateIdxArr, curMeta.iHvArr);
                    CrossCoreSetFlag<0x2, PIPE_FIX>(sqkFlag);
                    cube1Launched = true;
                }
                if (curMeta.validCnt == 0U) {
                    continue;
                }

                cube1Launched = false;
                for (uint32_t fBase = 0U; fBase < curMeta.flushTotal; fBase += kFlushBatch) {
                    const uint32_t fCnt = (fBase + kFlushBatch < curMeta.flushTotal)
                                              ? kFlushBatch
                                              : (curMeta.flushTotal - fBase);
                    uint32_t kPadArr[kFlushBatch];
                    for (uint32_t f = 0U; f < fCnt; ++f) {
                        kPadArr[f] = AlignUpU32(curMeta.wpUArr[curMeta.flushSlotIdx[fBase + f]] + 1U, 16U);
                    }
                    CrossCoreWaitFlag(0x4);
                    RunCube2Batch(fCnt, kPadArr);
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0x5);
                }
                if (b + 1ULL < numBatches) {
                    const uint32_t nxtSlot = static_cast<uint32_t>((b + 1ULL) & 1ULL);
                    const uint64_t nbStart = startIdx + (b + 1ULL) * kCubeBatch;
                    const uint64_t nRemB = endIdx - nbStart;
                    const uint32_t nbLen = (nRemB < kCubeBatch) ? static_cast<uint32_t>(nRemB) : kCubeBatch;
                    LoadBatchMetaAic(nbStart, nbLen, metaBuf[nxtSlot]);
                    metaReady[nxtSlot] = true;
                    if (metaBuf[nxtSlot].validCnt > 0U) {
                        CrossCoreWaitFlag(nxtSlot ? 0x6U : 0x2U);
                        RunCube1Batch(nxtSlot, metaBuf[nxtSlot].validCnt, metaBuf[nxtSlot].stateIdxArr,
                                      metaBuf[nxtSlot].iHvArr);
                        CrossCoreSetFlag<0x2, PIPE_FIX>(nxtSlot ? 0x7U : 0x3U);
                        cube1Launched = true;
                    }
                }
            }
            return;
        }

        float betaArr[kBatchChunk];
        float gCurArr[kBatchChunk];
        float alphaArr[kBatchChunk];
        uint64_t cachedGateChunk = UINT64_MAX;

        BatchMeta metaBuf[2];
        bool metaReady[2] = {false, false};
        bool cube1Launched = false;

        for (uint64_t b = 0ULL; b < numBatches; ++b) {
            const uint32_t curSlot = static_cast<uint32_t>(b & 1ULL);
            if (!metaReady[curSlot]) {
                const uint64_t bStart = startIdx + b * kCubeBatch;
                const uint64_t remB = endIdx - bStart;
                const uint32_t bLen = (remB < kCubeBatch) ? static_cast<uint32_t>(remB) : kCubeBatch;
                const uint32_t gOff = EnsureGates(startIdx, endIdx, bStart, cachedGateChunk, betaArr, gCurArr, alphaArr);
                LoadBatchMetaAiv(bStart, bLen, &betaArr[gOff], &gCurArr[gOff], &alphaArr[gOff], metaBuf[curSlot]);
                metaReady[curSlot] = true;
            }
            BatchMeta &curMeta = metaBuf[curSlot];
            metaReady[curSlot] = false;

            if (!cube1Launched && curMeta.validCnt > 0U) {
                PrepareStage1Aiv(curSlot, curMeta);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(curSlot ? 0x6U : 0x2U);
                cube1Launched = true;
            }
            if (curMeta.validCnt == 0U) {
                continue;
            }

            RunStage2Aiv(curSlot, curMeta);
            CrossCoreWaitFlag(curSlot ? 0x7U : 0x3U);

            if (curMeta.flushTotal == 0U) {
                cube1Launched = (b + 1ULL < numBatches) &&
                                PrefetchNextBatchAiv(startIdx, endIdx, b + 1ULL, cachedGateChunk, betaArr, gCurArr,
                                                     alphaArr, metaBuf, metaReady);
                RunStage3Pass3A(curSlot, curMeta);
                RunStage3Pass3B(curSlot, curMeta);
            } else {
                cube1Launched = false;
                RunStage3Pass3A(curSlot, curMeta);
                RunStage3Pass3B(curSlot, curMeta);
                for (uint32_t fBase = 0U; fBase < curMeta.flushTotal; fBase += kFlushBatch) {
                    const uint32_t fCnt = (fBase + kFlushBatch < curMeta.flushTotal)
                                              ? kFlushBatch
                                              : (curMeta.flushTotal - fBase);
                    RunStage4PrepChunk(curSlot, curMeta, fBase, fCnt);
                    if ((fBase + kFlushBatch >= curMeta.flushTotal) && (b + 1ULL < numBatches)) {
                        cube1Launched = PrefetchNextBatchAiv(startIdx, endIdx, b + 1ULL, cachedGateChunk, betaArr,
                                                             gCurArr, alphaArr, metaBuf, metaReady);
                    }
                    CrossCoreWaitFlag(0x5);
                    RunStage4ApplyChunk(curMeta, fBase, fCnt);
                }
            }
        }
    }

private:
    __aicore__ inline bool PrefetchNextBatchAiv(uint64_t startIdx, uint64_t endIdx, uint64_t nextBatchIdx,
                                                uint64_t &cachedGateChunk, float *betaArr, float *gCurArr,
                                                float *alphaArr, BatchMeta *metaBuf, bool *metaReady)
    {
        const uint32_t nxtSlot = static_cast<uint32_t>(nextBatchIdx & 1ULL);
        const uint64_t nbStart = startIdx + nextBatchIdx * kCubeBatch;
        const uint64_t nRemB = endIdx - nbStart;
        const uint32_t nbLen = (nRemB < kCubeBatch) ? static_cast<uint32_t>(nRemB) : kCubeBatch;
        const uint32_t ngOff = EnsureGates(startIdx, endIdx, nbStart, cachedGateChunk, betaArr, gCurArr, alphaArr);
        LoadBatchMetaAiv(nbStart, nbLen, &betaArr[ngOff], &gCurArr[ngOff], &alphaArr[ngOff], metaBuf[nxtSlot]);
        metaReady[nxtSlot] = true;
        if (metaBuf[nxtSlot].validCnt > 0U) {
            PrepareStage1Aiv(nxtSlot, metaBuf[nxtSlot]);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(nxtSlot ? 0x6U : 0x2U);
            return true;
        }
        return false;
    }
    __aicore__ inline uint32_t EnsureGates(uint64_t startIdx, uint64_t endIdx, uint64_t bStart,
                                           uint64_t &cachedGateChunk, float *betaArr, float *gCurArr, float *alphaArr)
    {
        const uint64_t rel = bStart - startIdx;
        const uint64_t chunkIdx = rel / kBatchChunk;
        if (chunkIdx != cachedGateChunk) {
            const uint64_t cStart = startIdx + chunkIdx * kBatchChunk;
            const uint64_t remW = endIdx - cStart;
            const uint32_t chunkLen = (remW < kBatchChunk) ? static_cast<uint32_t>(remW) : kBatchChunk;
            ComputeBatchGates(cStart, chunkLen, betaArr, gCurArr, alphaArr);
            cachedGateChunk = chunkIdx;
        }
        return static_cast<uint32_t>(rel % kBatchChunk);
    }

    __aicore__ inline void RunCube1Batch(uint32_t wsSlot, uint32_t validCnt, const uint64_t *stateIdxArr,
                                         const uint32_t *iHvArr)
    {
        for (uint32_t s = 0U; s < 2U; ++s) {
            SetFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[s]);
            SetFlag<HardEvent::FIX_M>(evFixM_[s]);
        }
        const uint32_t l0bSlots = kStateIsBf16 ? 2U : 1U;
        for (uint32_t s = 0U; s < l0bSlots; ++s) {
            SetFlag<HardEvent::M_MTE1>(evMMte1_[s]);
        }

        const uint32_t qkSlotStride = 2U * kAligned16_;
        const uint32_t sqkSlotStride = 2U * alignV_;
        const uint16_t bRepeats = static_cast<uint16_t>((alignV_ / 16U) * (kAligned16_ / kC0));
        const uint32_t mnTiles = alignV_ / 16U;

        Nd2NzParams aNd2Nz;
        aNd2Nz.ndNum = 1U;
        aNd2Nz.nValue = 2U;
        aNd2Nz.dValue = static_cast<uint16_t>(kAligned16_);
        aNd2Nz.srcDValue = static_cast<uint16_t>(kAligned16_);
        aNd2Nz.dstNzC0Stride = 16U;
        aNd2Nz.dstNzNStride = 1U;
        aNd2Nz.srcNdMatrixStride = 0U;
        aNd2Nz.dstNzMatrixStride = 0U;

        Nd2NzParams bNd2Nz;
        bNd2Nz.ndNum = 1U;
        bNd2Nz.nValue = static_cast<uint16_t>(realV_);
        bNd2Nz.dValue = static_cast<uint16_t>(realK_);
        bNd2Nz.srcDValue = static_cast<uint16_t>(realK_);
        bNd2Nz.dstNzC0Stride = static_cast<uint16_t>(alignV_);
        bNd2Nz.dstNzNStride = 1U;
        bNd2Nz.srcNdMatrixStride = 0U;
        bNd2Nz.dstNzMatrixStride = 0U;

        const LoadData3DParamsV2<StateT> aLoad3d =
            MakeLoad3dParams<StateT>(1U, 16U, static_cast<uint16_t>(kAligned16_), 0U);

        LoadData2DParams bLoad2d;
        bLoad2d.startIndex = 0U;
        bLoad2d.repeatTimes = bRepeats;
        bLoad2d.srcStride = 1U;
        bLoad2d.dstGap = 0U;
        bLoad2d.ifTranspose = false;

        MmadParams mmadParams;
        mmadParams.m = 16U;
        mmadParams.n = static_cast<uint16_t>(alignV_);
        mmadParams.k = static_cast<uint16_t>(kAligned16_);
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        mmadParams.unitFlag = 0U;

        FixpipeParamsV220 fixParams;
        fixParams.nSize = static_cast<uint16_t>(alignV_);
        fixParams.mSize = 2U;
        fixParams.srcStride = 16U;
        fixParams.dstStride = alignV_;
        fixParams.unitFlag = 0U;
        fixParams.ndNum = 1U;

        for (uint32_t p = 0U; p < validCnt; ++p) {
            const uint32_t pp = p & 1U;
            const uint32_t l0bEvt = kStateIsBf16 ? pp : 0U;
            const LocalTensor<StateT> l1ASlot = l1A_[pp * kL1ASlotElems];
            const LocalTensor<StateT> l1BSlot = l1B_[pp * kL1BSlotElems];
            const LocalTensor<StateT> l0ASlot = l0A_[pp * kL0ASlotElems];
            const LocalTensor<StateT> l0BSlot = l0B_[kStateIsBf16 ? (pp * kL0BSlotElems) : 0U];
            const LocalTensor<float> l0CSlot = l0C_[pp * kL0CSlotElems];
            const uint64_t stOff =
                stateIdxArr[p] * stateSlotStride_ + static_cast<uint64_t>(iHvArr[p]) * realV_ * realK_;

            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[pp]);
            DataCopy(l1ASlot, wsQkBatchGm_[wsSlot][p * qkSlotStride], aNd2Nz);
            DataCopy(l1BSlot, initStateGm_[stOff], bNd2Nz);
            SetFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);

            WaitFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[l0bEvt]);
            LoadData<StateT, LOAD3DV2_CONFIG>(l0ASlot, l1ASlot, aLoad3d);
            LoadData(l0BSlot, l1BSlot, bLoad2d);
            SetFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[pp]);
            SetFlag<HardEvent::MTE1_M>(evMte1M_[pp]);

            WaitFlag<HardEvent::MTE1_M>(evMte1M_[pp]);
            WaitFlag<HardEvent::FIX_M>(evFixM_[pp]);
            Mmad(l0CSlot, l0ASlot, l0BSlot, mmadParams);
            if (mnTiles < 10U) {
                PipeBarrier<PIPE_M>();
            }
            SetFlag<HardEvent::M_MTE1>(evMMte1_[l0bEvt]);
            SetFlag<HardEvent::M_FIX>(evMFix_[pp]);

            WaitFlag<HardEvent::M_FIX>(evMFix_[pp]);
            Fixpipe(wsSqkBatchGm_[wsSlot][p * sqkSlotStride], l0CSlot, fixParams);
            SetFlag<HardEvent::FIX_M>(evFixM_[pp]);
        }

        for (uint32_t s = 0U; s < 2U; ++s) {
            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[s]);
            WaitFlag<HardEvent::FIX_M>(evFixM_[s]);
        }
        for (uint32_t s = 0U; s < l0bSlots; ++s) {
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[s]);
        }
    }

    __aicore__ inline void RunCube2Batch(uint32_t fCnt, const uint32_t *kPadArr)
    {
        for (uint32_t s = 0U; s < 2U; ++s) {
            SetFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[s]);
            SetFlag<HardEvent::M_MTE1>(evMMte1_[s]);
            SetFlag<HardEvent::FIX_M>(evFixM_[s]);
        }

        const uint32_t dSlotStride = kMaxFlushKPad * alignV_;
        const uint32_t kSlotStride = kMaxFlushKPad * kAligned16_;
        const uint32_t outSlotStride = alignV_ * kAligned16_;
        const uint32_t l0BSlotStride = kStateIsBf16 ? kL0BSlotElems : (kMaxFlushKPad * 128U);
        const uint32_t mnTiles = (alignV_ / 16U) * (kAligned16_ / 16U);

        for (uint32_t f = 0U; f < fCnt; ++f) {
            const uint32_t pp = f & 1U;
            const uint32_t kPad = kPadArr[f];
            const LocalTensor<StateT> l1ASlot = l1A_[pp * kL1ASlotElems];
            const LocalTensor<StateT> l1BSlot = l1B_[pp * kL1BSlotElems];
            const LocalTensor<StateT> l0ASlot = l0A_[pp * kL0ASlotElems];
            const LocalTensor<StateT> l0BSlot = l0B_[pp * l0BSlotStride];
            const LocalTensor<float> l0CSlot = l0C_[pp * kL0CSlotElems];

            Nd2NzParams aNd2Nz;
            aNd2Nz.ndNum = 1U;
            aNd2Nz.nValue = static_cast<uint16_t>(kPad);
            aNd2Nz.dValue = static_cast<uint16_t>(alignV_);
            aNd2Nz.srcDValue = static_cast<uint16_t>(alignV_);
            aNd2Nz.dstNzC0Stride = static_cast<uint16_t>(kPad);
            aNd2Nz.dstNzNStride = 1U;
            aNd2Nz.srcNdMatrixStride = 0U;
            aNd2Nz.dstNzMatrixStride = 0U;

            Nd2NzParams bNd2Nz;
            bNd2Nz.ndNum = 1U;
            bNd2Nz.nValue = static_cast<uint16_t>(kPad);
            bNd2Nz.dValue = static_cast<uint16_t>(kAligned16_);
            bNd2Nz.srcDValue = static_cast<uint16_t>(kAligned16_);
            bNd2Nz.dstNzC0Stride = static_cast<uint16_t>(kPad);
            bNd2Nz.dstNzNStride = 1U;
            bNd2Nz.srcNdMatrixStride = 0U;
            bNd2Nz.dstNzMatrixStride = 0U;

            MmadParams mmadParams;
            mmadParams.m = static_cast<uint16_t>(alignV_);
            mmadParams.n = static_cast<uint16_t>(kAligned16_);
            mmadParams.k = static_cast<uint16_t>(kPad);
            mmadParams.cmatrixInitVal = true;
            mmadParams.cmatrixSource = false;
            mmadParams.unitFlag = 0U;

            FixpipeParamsV220 fixParams;
            fixParams.nSize = static_cast<uint16_t>(kAligned16_);
            fixParams.mSize = static_cast<uint16_t>(alignV_);
            fixParams.srcStride = static_cast<uint16_t>(alignV_);
            fixParams.dstStride = kAligned16_;
            if constexpr (kStateIsBf16) {
                fixParams.quantPre = QuantMode_t::F322BF16;
            }
            fixParams.unitFlag = 0U;
            fixParams.ndNum = 1U;

            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[pp]);
            DataCopy(l1ASlot, wsDFlushBatchGm_[f * dSlotStride], aNd2Nz);
            DataCopy(l1BSlot, wsKFlushBatchGm_[f * kSlotStride], bNd2Nz);
            SetFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);

            WaitFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[pp]);
            if constexpr (kStateIsBf16) {
                LoadData2DParams aLoad2d;
                aLoad2d.startIndex = 0U;
                aLoad2d.repeatTimes = static_cast<uint16_t>((alignV_ / 16U) * (kPad / 16U));
                aLoad2d.srcStride = 1U;
                aLoad2d.dstGap = 0U;
                aLoad2d.ifTranspose = true;

                const LoadData3DParamsV2<bfloat16_t> bLoad3d = MakeLoad3dParams<bfloat16_t>(
                    static_cast<uint16_t>(kPad / 16U), static_cast<uint16_t>(kPad),
                    static_cast<uint16_t>(kAligned16_), 1U);

                LoadData(l0ASlot, l1ASlot, aLoad2d);
                LoadData<bfloat16_t, LOAD3DV2_CONFIG>(l0BSlot, l1BSlot, bLoad3d);
            } else {
                const LoadData3DParamsV2<float> aLoad3d = MakeLoad3dParams<float>(
                    static_cast<uint16_t>(kPad / 16U), static_cast<uint16_t>(kPad), static_cast<uint16_t>(alignV_),
                    1U);
                const LoadData3DParamsV2<float> bLoad3d = MakeLoad3dParams<float>(
                    static_cast<uint16_t>(kPad / 16U), static_cast<uint16_t>(kPad),
                    static_cast<uint16_t>(kAligned16_), 0U);

                LoadData<float, LOAD3DV2_CONFIG>(l0ASlot, l1ASlot, aLoad3d);
                LoadData<float, LOAD3DV2_CONFIG>(l0BSlot, l1BSlot, bLoad3d);
            }
            SetFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[pp]);
            SetFlag<HardEvent::MTE1_M>(evMte1M_[pp]);

            WaitFlag<HardEvent::MTE1_M>(evMte1M_[pp]);
            WaitFlag<HardEvent::FIX_M>(evFixM_[pp]);
            Mmad(l0CSlot, l0ASlot, l0BSlot, mmadParams);
            if (mnTiles < 10U) {
                PipeBarrier<PIPE_M>();
            }
            SetFlag<HardEvent::M_MTE1>(evMMte1_[pp]);
            SetFlag<HardEvent::M_FIX>(evMFix_[pp]);

            WaitFlag<HardEvent::M_FIX>(evMFix_[pp]);
            Fixpipe(wsDeltaHBatchGm_[f * outSlotStride], l0CSlot, fixParams);
            SetFlag<HardEvent::FIX_M>(evFixM_[pp]);
        }

        for (uint32_t s = 0U; s < 2U; ++s) {
            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[s]);
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[s]);
            WaitFlag<HardEvent::FIX_M>(evFixM_[s]);
        }
    }

    template <typename T>
    __aicore__ inline void BindTensor(LocalTensor<T> &tensor, uint32_t elems, uint32_t &byteOffset, bool bind)
    {
        if (bind) {
            tensor = mainBuf_.GetWithOffset<T>(elems, byteOffset);
        }
        byteOffset += ((elems * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    }

    __aicore__ inline uint32_t LayoutAivBuffers(bool bind)
    {
        uint32_t off = 0U;
        // Permanent cross-stage buffers
        const uint32_t broadRows = (curAlignV_ > alignL_) ? curAlignV_ : alignL_;
        BindTensor(broadTmpInUb_, broadRows * alignK_, off, bind);
        BindTensor(kBatchOutLocal_[0], kCubeBatch * alignK_, off, bind);
        BindTensor(kBatchOutLocal_[1], kCubeBatch * alignK_, off, bind);
        BindTensor(qBatchOutLocal_[0], kCubeBatch * alignK_, off, bind);
        BindTensor(qBatchOutLocal_[1], kCubeBatch * alignK_, off, bind);

        BindTensor(vBatchUb_, kCubeBatch * curAlignV_, off, bind);
        BindTensor(dqBatchUb_, kCubeBatch * curAlignV_, off, bind);
        BindTensor(dkBatchUb_, kCubeBatch * curAlignV_, off, bind);
        BindTensor(dCurBatchUb_, kCubeBatch * curAlignV_, off, bind);

        const uint32_t gStride = alignL_ + 16U;
        const uint32_t maxFlushKPad = AlignUpU32(maxCacheLen_ + 1U, 16U);
        BindTensor(wEffBatchUb_, kCubeBatch * gStride, off, bind);

        // Shared phase scratch: Phase B (stateRef updates) vs Phase A (Stage 1/2/3A/4A)
        const uint32_t sharedStart = off;
        uint32_t phaseBOff = sharedStart;
        if constexpr (kStateIsBf16) {
            BindTensor(stateInBf16_, curAlignV_ * alignK_, phaseBOff, bind);
            BindTensor(stateOutBf16_, curAlignV_ * alignK_, phaseBOff, bind);
            BindTensor(stateInUb_, curAlignV_ * alignK_, phaseBOff, bind);
            BindTensor(dhInBf16_, curAlignV_ * alignK_, phaseBOff, bind);
        } else {
            BindTensor(stateInUb_, curAlignV_ * alignK_, phaseBOff, bind);
            BindTensor(stateOutUb_, curAlignV_ * alignK_, phaseBOff, bind);
        }

        uint32_t phaseASubStart = sharedStart;

        uint32_t pA1 = phaseASubStart;
        BindTensor(qInBatchLocal_, kCubeBatch * alignK_, pA1, bind);
        BindTensor(kInBatchLocal_, kCubeBatch * alignK_, pA1, bind);
        BindTensor(qBatchUb_, kCubeBatch * alignK_, pA1, bind);
        BindTensor(kBatchUb_, kCubeBatch * alignK_, pA1, bind);

        uint32_t pA24 = phaseASubStart;
        BindTensor(kHistInLocal_[0], alignL_ * alignK_, pA24, bind);
        BindTensor(kHistInLocal_[1], alignL_ * alignK_, pA24, bind);
        BindTensor(dHistInLocal_[0], alignL_ * curAlignV_, pA24, bind);
        BindTensor(dHistInLocal_[1], alignL_ * curAlignV_, pA24, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(dHistUb_, alignL_ * curAlignV_, pA24, bind);
        }

        uint32_t pA2 = pA24;
        if constexpr (kRingIsBf16) {
            BindTensor(kHistUb_, alignL_ * alignK_, pA2, bind);
        }
        BindTensor(vBatchInLocal_, kCubeBatch * curAlignV_, pA2, bind);
        BindTensor(prodQUb_, alignL_ * curAlignV_, pA2, bind);
        BindTensor(prodKUb_, alignL_ * curAlignV_, pA2, bind);

        uint32_t pA3 = phaseASubStart;
        BindTensor(sqkBatchUb_, kCubeBatch * 2U * curAlignV_, pA3, bind);
        BindTensor(attnOutBatch_, kCubeBatch * curAlignV_, pA3, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(dCurOutBatch_, kCubeBatch * curAlignV_, pA3, bind);
        }
        BindTensor(gOutBatch_, kCubeBatch * 8U, pA3, bind);
        if constexpr (!kStateIsBf16 && kRingIsBf16) {
            BindTensor(kRingOutBatch_, kCubeBatch * alignK_, pA3, bind);
        }

        uint32_t pA4 = pA24;
        BindTensor(dFlushOut_[0], maxFlushKPad * curAlignV_, pA4, bind);
        BindTensor(dFlushOut_[1], maxFlushKPad * curAlignV_, pA4, bind);
        if constexpr (!kStateIsBf16 && kRingIsBf16) {
            BindTensor(kFlushOutTmp_, alignL_ * alignK_, pA4, bind);
        }

        uint32_t maxPA = (pA1 > pA2) ? pA1 : pA2;
        maxPA = (maxPA > pA3) ? maxPA : pA3;
        maxPA = (maxPA > pA4) ? maxPA : pA4;
        off = (phaseBOff > maxPA) ? phaseBOff : maxPA;

        // Remaining permanent small scratch
        BindTensor(zeroKFlushLocal_, 16U * alignK_, off, bind);
        BindTensor(zeroOutLocal_, curAlignV_, off, bind);

        if constexpr (kStateIsBf16) {
            BindTensor(qUb_, alignK_, off, bind);
            BindTensor(kUb_, alignK_, off, bind);
            BindTensor(tmpRowUb_, curAlignV_, off, bind);
        }
        BindTensor(qScaledUb_, alignK_, off, bind);

        BindTensor(gHistUb_[0], gStride, off, bind);
        BindTensor(gHistUb_[1], gStride, off, bind);
        BindTensor(wAllUb_, gStride, off, bind);
        BindTensor(rawKqUb_, gStride, off, bind);
        BindTensor(rawKkUb_, gStride, off, bind);
        BindTensor(coefQUb_, gStride, off, bind);
        BindTensor(coefKUb_, gStride, off, bind);

        BindTensor(tmpSumUb_, 64U, off, bind);

        BindTensor(aLogUb_, alignHV_, off, bind);
        BindTensor(dtBiasUb_, alignHV_, off, bind);
        BindTensor(dtBiasInLocal_, alignHV_, off, bind);
        BindTensor(negExpAUb_, alignHV_, off, bind);

        BindTensor(aValLocal_, kBatchChunk, off, bind);
        BindTensor(bValLocal_, kBatchChunk, off, bind);
        BindTensor(aValUb_, kBatchChunk, off, bind);
        BindTensor(bValUb_, kBatchChunk, off, bind);
        BindTensor(dtTmpUb_, kBatchChunk, off, bind);
        BindTensor(negATmpUb_, kBatchChunk, off, bind);
        BindTensor(xUb_, kBatchChunk, off, bind);
        BindTensor(softUb_, kBatchChunk, off, bind);
        BindTensor(gVecUb_, kBatchChunk, off, bind);
        return off;
    }

    __aicore__ inline void PreloadAivHeadParams()
    {
        DataCopyParams aLogParams{1U, static_cast<uint16_t>(HV_ * sizeof(float)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(aLogUb_, aLogGm_, aLogParams, padEmpty);
        if (dtBiasIsBf16_) {
            DataCopyParams dtParams{1U, static_cast<uint16_t>(HV_ * sizeof(bfloat16_t)), 0U, 0U};
            DataCopyPad(dtBiasInLocal_, dtBiasBf16Gm_, dtParams, padEmpty);
        } else {
            DataCopyParams dtParams{1U, static_cast<uint16_t>(HV_ * sizeof(float)), 0U, 0U};
            DataCopyPad(dtBiasUb_, dtBiasFp32Gm_, dtParams, padEmpty);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        Exp<float, false>(negExpAUb_, aLogUb_, alignHV_);
        if (dtBiasIsBf16_) {
            Cast(dtBiasUb_, dtBiasInLocal_, RoundMode::CAST_NONE, alignHV_);
        }
        Duplicate<float>(stateInUb_, 0.0f, 16U * alignK_);
        PipeBarrier<PIPE_V>();
        Muls<float>(negExpAUb_, negExpAUb_, -1.0f, alignHV_);
        Cast(zeroOutLocal_, stateInUb_, RoundMode::CAST_RINT, curAlignV_);
        if constexpr (kStateIsBf16) {
            Cast(zeroKFlushLocal_, stateInUb_, RoundMode::CAST_RINT, 16U * alignK_);
        } else {
            Duplicate<float>(zeroKFlushLocal_, 0.0f, 16U * alignK_);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
    }

    __aicore__ inline void ComputeBatchGates(uint64_t chunkStart, uint32_t chunkLen, float *betaArr, float *gCurArr,
                                             float *alphaArr)
    {
        const uint32_t chunkAlign = AlignUpU32(chunkLen, 16U);
        for (uint32_t k = 0U; k < chunkLen; ++k) {
            uint64_t iN = 0ULL;
            uint32_t iHv = 0U;
            DecodeWorkIdx(chunkStart + k, iN, iHv);
            const uint64_t abOff = iN * HV_ + iHv;
            aValLocal_.SetValue(k, aGm_.GetValue(abOff));
            bValLocal_.SetValue(k, bGm_.GetValue(abOff));
            dtTmpUb_.SetValue(k, dtBiasUb_.GetValue(iHv));
            negATmpUb_.SetValue(k, negExpAUb_.GetValue(iHv));
        }
        for (uint32_t k = chunkLen; k < chunkAlign; ++k) {
            aValLocal_.SetValue(k, static_cast<bfloat16_t>(0));
            bValLocal_.SetValue(k, static_cast<bfloat16_t>(0));
            dtTmpUb_.SetValue(k, 0.0f);
            negATmpUb_.SetValue(k, 0.0f);
        }
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);

        Cast(aValUb_, aValLocal_, RoundMode::CAST_NONE, chunkAlign);
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);
        PipeBarrier<PIPE_V>();

        Sigmoid<float, false>(bValUb_, bValUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValLocal_, bValUb_, RoundMode::CAST_RINT, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);

        Add<float>(xUb_, aValUb_, dtTmpUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Mins<float>(softUb_, xUb_, kSoftplusThreshold, chunkAlign);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(softUb_, softUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Adds<float>(softUb_, softUb_, 1.0f, chunkAlign);
        PipeBarrier<PIPE_V>();
        Ln(softUb_, softUb_, chunkAlign);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);

        for (uint32_t k = 0U; k < chunkLen; ++k) {
            betaArr[k] = bValUb_.GetValue(k);
            const float x = xUb_.GetValue(k);
            const float sp = (x > kSoftplusThreshold) ? x : softUb_.GetValue(k);
            const float g = negATmpUb_.GetValue(k) * sp;
            gCurArr[k] = g;
            gVecUb_.SetValue(k, g);
        }
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);
        Exp<float, false>(gVecUb_, gVecUb_, chunkAlign);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        for (uint32_t k = 0U; k < chunkLen; ++k) {
            alphaArr[k] = gVecUb_.GetValue(k);
        }
    }

    __aicore__ inline void WriteZeroOutSlice(uint64_t iN, uint32_t iHv)
    {
        SetFlag<HardEvent::V_MTE3>(evVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evVMte3_);
        const uint64_t outOff = (iN * HV_ + iHv) * realV_ + vStart_;
        DataCopyParams outParams{1U, static_cast<uint16_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, 0U};
        DataCopyPad(attnOutGm_[outOff], zeroOutLocal_, outParams);
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    __aicore__ inline void RowMatVec2(const LocalTensor<float> &dstVec0, const LocalTensor<float> &dstVec1,
                                      const LocalTensor<float> &mat, const LocalTensor<float> &vec0,
                                      const LocalTensor<float> &vec1, uint32_t rows)
    {
        const uint32_t broadRows = (curAlignV_ > alignL_) ? curAlignV_ : alignL_;
        gdn_replayssm_arch22_detail::RowMatVec2(dstVec0, dstVec1, mat, vec0, vec1, broadTmpInUb_, broadRows, rows,
                                                alignK_);
    }

    __aicore__ inline void PrepareStage1Aiv(uint32_t wsSlot, BatchMeta &meta)
    {
        if (meta.validCnt == 0U) {
            return;
        }
        if (subIdx_ == 0U || curSingleV_ > 0U) {
            uint64_t uNArr[kCubeBatch];
            uint32_t uHArr[kCubeBatch];
            uint32_t slotToU[kCubeBatch];
            uint32_t uCnt = 0U;
            uint64_t prevN = UINT64_MAX;
            uint32_t prevH = UINT32_MAX;
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                if (!(meta.iNArr[p] == prevN && meta.iHArr[p] == prevH)) {
                    prevN = meta.iNArr[p];
                    prevH = meta.iHArr[p];
                    uNArr[uCnt] = prevN;
                    uHArr[uCnt] = prevH;
                    ++uCnt;
                }
                slotToU[p] = uCnt - 1U;
            }

            const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
            DataCopyExtParams qkParams{1U, static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> qkPad{kPad > 0U, 0U, kPad, static_cast<bfloat16_t>(0)};
            for (uint32_t u = 0U; u < uCnt; ++u) {
                const uint64_t tokBase = uNArr[u] * tokenStrideElems_;
                const uint64_t qOff = tokBase + static_cast<uint64_t>(uHArr[u]) * realK_;
                const uint64_t kOff = tokBase + static_cast<uint64_t>(H_ + uHArr[u]) * realK_;
                DataCopyPad(qInBatchLocal_[u * alignK_], mixQkvGm_[qOff], qkParams, qkPad);
                DataCopyPad(kInBatchLocal_[u * alignK_], mixQkvGm_[kOff], qkParams, qkPad);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);

            const uint32_t uElems = uCnt * alignK_;
            Cast(qBatchUb_, qInBatchLocal_, RoundMode::CAST_NONE, uElems);
            Cast(kBatchUb_, kInBatchLocal_, RoundMode::CAST_NONE, uElems);
            PipeBarrier<PIPE_V>();

            if (useQkL2Norm_) {
                Mul<float>(broadTmpInUb_, qBatchUb_, qBatchUb_, uElems);
                PipeBarrier<PIPE_V>();
                ReduceSumRowsReuseSource(tmpSumUb_[0], broadTmpInUb_, uCnt, alignK_);
                Mul<float>(broadTmpInUb_, kBatchUb_, kBatchUb_, uElems);
                PipeBarrier<PIPE_V>();
                ReduceSumRowsReuseSource(tmpSumUb_[16], broadTmpInUb_, uCnt, alignK_);
                Adds<float>(tmpSumUb_, tmpSumUb_, kL2NormEps, 32U);
                PipeBarrier<PIPE_V>();
                Rsqrt<float>(tmpSumUb_, tmpSumUb_, 32U);
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                for (uint32_t u = 0U; u < uCnt; ++u) {
                    const float invQ = tmpSumUb_.GetValue(u);
                    const float invK = tmpSumUb_.GetValue(16U + u);
                    Muls<float>(qBatchUb_[u * alignK_], qBatchUb_[u * alignK_], invQ, realK_);
                    Muls<float>(kBatchUb_[u * alignK_], kBatchUb_[u * alignK_], invK, realK_);
                }
                PipeBarrier<PIPE_V>();
            }

            Muls<float>(broadTmpInUb_, qBatchUb_, scale_, uElems);
            PipeBarrier<PIPE_V>();
            Mul<float>(broadTmpInUb_, broadTmpInUb_, kBatchUb_, uElems);
            PipeBarrier<PIPE_V>();
            ReduceSumRowsReuseSource(tmpSumUb_, broadTmpInUb_, uCnt, alignK_);
            SetFlag<HardEvent::V_S>(evVS_);

            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const uint32_t u = slotToU[p];
                if constexpr (kStateIsBf16) {
                    Cast(qBatchOutLocal_[wsSlot][p * alignK_], qBatchUb_[u * alignK_], RoundMode::CAST_RINT, alignK_);
                    Cast(kBatchOutLocal_[wsSlot][p * alignK_], kBatchUb_[u * alignK_], RoundMode::CAST_RINT, alignK_);
                } else {
                    Adds<float>(qBatchOutLocal_[wsSlot][p * alignK_], qBatchUb_[u * alignK_], 0.0f, alignK_);
                    Adds<float>(kBatchOutLocal_[wsSlot][p * alignK_], kBatchUb_[u * alignK_], 0.0f, alignK_);
                }
            }
            WaitFlag<HardEvent::V_S>(evVS_);
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                meta.curKqSlotArr[p] = tmpSumUb_.GetValue(slotToU[p]);
            }
        }
        if (subIdx_ == 0U) {
            const uint32_t qkSlotStride = 2U * kAligned16_;
            SetFlag<HardEvent::V_MTE3>(evVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evVMte3_);
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                DataCopyPad(wsQkBatchGm_[wsSlot][p * qkSlotStride], qBatchOutLocal_[wsSlot][p * alignK_],
                            {1U, static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
                DataCopyPad(wsQkBatchGm_[wsSlot][p * qkSlotStride + kAligned16_],
                            kBatchOutLocal_[wsSlot][p * alignK_],
                            {1U, static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
            }
        }
    }

    __aicore__ inline void IssueStage2HistLoad(uint32_t buf, const BatchMeta &meta, uint32_t p, bool needHist,
                                               uint8_t kPad, uint8_t vPad, uint32_t dSrcStride)
    {
        const uint32_t wpU = meta.wpUArr[p];
        const uint64_t stateIdx = meta.stateIdxArr[p];
        const uint32_t iHv = meta.iHvArr[p];
        const uint32_t iH = meta.iHArr[p];

        const uint64_t gHistOff = (stateIdx * HV_ + iHv) * maxCacheLen_;
        DataCopyParams gParams{1U, static_cast<uint16_t>(wpU * sizeof(float)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(gHistUb_[buf], gCacheGm_[gHistOff], gParams, padEmpty);
        SetFlag<HardEvent::MTE2_S>(evGReady_[buf]);

        if (needHist) {
            const uint64_t kHistOff = (stateIdx * H_ + iH) * maxCacheLen_ * realK_;
            DataCopyExtParams kHistParams{static_cast<uint16_t>(wpU),
                                          static_cast<uint32_t>(realK_ * sizeof(RingT)), 0U, 0U, 0U};
            DataCopyPadExtParams<RingT> kHistPad{kPad > 0U, 0U, kPad, static_cast<RingT>(0)};
            DataCopyPad(kHistInLocal_[buf], kCacheGm_[kHistOff], kHistParams, kHistPad);
        }
        const uint64_t dOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ * realV_) + vStart_;
        DataCopyExtParams dParams{static_cast<uint16_t>(wpU),
                                  static_cast<uint32_t>(curSingleV_ * sizeof(RingT)), dSrcStride, 0U, 0U};
        DataCopyPadExtParams<RingT> dPad{vPad > 0U, 0U, vPad, static_cast<RingT>(0)};
        DataCopyPad(dHistInLocal_[buf], dCacheGm_[dOff], dParams, dPad);
        SetFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
    }

    __aicore__ inline void RunStage2Aiv(uint32_t wsSlot, BatchMeta &meta)
    {
        if (curSingleV_ == 0U) {
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                meta.h0DecaySlotArr[p] = meta.alphaSlotArr[p];
            }
            return;
        }

        uint32_t histSlots[kCubeBatch];
        bool needHistArr[kCubeBatch];
        uint32_t histCnt = 0U;
        uint64_t prevHistN = UINT64_MAX;
        uint32_t prevHistH = UINT32_MAX;
        for (uint32_t p = 0U; p < meta.validCnt; ++p) {
            if (meta.wpUArr[p] == 0U) {
                meta.h0DecaySlotArr[p] = meta.alphaSlotArr[p];
                continue;
            }
            needHistArr[histCnt] = !(meta.iNArr[p] == prevHistN && meta.iHArr[p] == prevHistH);
            prevHistN = meta.iNArr[p];
            prevHistH = meta.iHArr[p];
            histSlots[histCnt++] = p;
        }

        const uint8_t vPad = static_cast<uint8_t>(curAlignV_ - curSingleV_);
        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        const uint32_t dSrcStride = (realV_ - curSingleV_) * static_cast<uint32_t>(sizeof(RingT));
        DataCopyExtParams vParams{1U, static_cast<uint32_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> vPadExt{vPad > 0U, 0U, vPad, static_cast<bfloat16_t>(0)};
        for (uint32_t p = 0U; p < meta.validCnt; ++p) {
            const uint64_t vOff = meta.iNArr[p] * tokenStrideElems_ + 2ULL * H_ * realK_ +
                                  static_cast<uint64_t>(meta.iHvArr[p]) * realV_ + vStart_;
            DataCopyPad(vBatchInLocal_[p * curAlignV_], mixQkvGm_[vOff], vParams, vPadExt);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        if (histCnt > 0U) {
            IssueStage2HistLoad(0U, meta, histSlots[0], needHistArr[0], kPad, vPad, dSrcStride);
        }
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Cast(vBatchUb_, vBatchInLocal_, RoundMode::CAST_NONE, meta.validCnt * curAlignV_);
        if (histCnt == 0U) {
            PipeBarrier<PIPE_V>();
            return;
        }

        const uint32_t gStride = alignL_ + 16U;
        const uint32_t broadKOff = alignL_ * kFp32PerBlock;
        const uint8_t vRowStride = static_cast<uint8_t>(curAlignV_ / kFp32PerBlock);
        const uint64_t vMask = (curAlignV_ == 64U) ? ~0ULL : ((1ULL << curAlignV_) - 1ULL);

        for (uint32_t h = 0U; h < histCnt; ++h) {
            const uint32_t buf = h & 1U;
            const uint32_t p = histSlots[h];
            const uint32_t wpU = meta.wpUArr[p];

            if (h + 1U < histCnt) {
                const uint32_t nxtBuf = (h + 1U) & 1U;
                if (h >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(evTileDone_[nxtBuf]);
                }
                IssueStage2HistLoad(nxtBuf, meta, histSlots[h + 1U], needHistArr[h + 1U], kPad, vPad, dSrcStride);
            }

            WaitFlag<HardEvent::MTE2_S>(evGReady_[buf]);
            float suffix = 0.0f;
            for (int32_t j = static_cast<int32_t>(wpU) - 1; j >= 0; --j) {
                const float gJ = gHistUb_[buf].GetValue(static_cast<uint32_t>(j));
                gHistUb_[buf].SetValue(static_cast<uint32_t>(j), suffix);
                suffix += gJ;
            }
            gHistUb_[buf].SetValue(wpU, suffix);
            SetFlag<HardEvent::S_V>(evSV_);
            WaitFlag<HardEvent::S_V>(evSV_);

            const uint32_t expCount = AlignUpU32(wpU + 1U, 16U);
            Exp<float, false>(wAllUb_, gHistUb_[buf], expCount);

            WaitFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
            LocalTensor<float> curKHistUb;
            LocalTensor<float> curDHistUb;
            if constexpr (kRingIsBf16) {
                if (needHistArr[h]) {
                    Cast(kHistUb_, kHistInLocal_[buf], RoundMode::CAST_NONE, wpU * alignK_);
                }
                Cast(dHistUb_, dHistInLocal_[buf], RoundMode::CAST_NONE, wpU * curAlignV_);
                curKHistUb = kHistUb_;
                curDHistUb = dHistUb_;
            } else {
                curKHistUb = kHistInLocal_[buf];
                curDHistUb = dHistInLocal_[buf];
            }
            if constexpr (kStateIsBf16) {
                if (needHistArr[h]) {
                    Cast(qUb_, qBatchOutLocal_[wsSlot][p * alignK_], RoundMode::CAST_NONE, alignK_);
                    Cast(kUb_, kBatchOutLocal_[wsSlot][p * alignK_], RoundMode::CAST_NONE, alignK_);
                }
            }
            if constexpr (kRingIsBf16) {
                if (h + 2U < histCnt) {
                    SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                }
            }
            PipeBarrier<PIPE_V>();

            Muls<float>(wEffBatchUb_[p * gStride], wAllUb_, meta.alphaSlotArr[p], expCount);
            if (needHistArr[h]) {
                if constexpr (kStateIsBf16) {
                    Muls<float>(qScaledUb_, qUb_, scale_, alignK_);
                    PipeBarrier<PIPE_V>();
                    RowMatVec2(rawKqUb_, rawKkUb_, curKHistUb, qScaledUb_, kUb_, wpU);
                } else {
                    Muls<float>(qScaledUb_, qBatchOutLocal_[wsSlot][p * alignK_], scale_, alignK_);
                    PipeBarrier<PIPE_V>();
                    RowMatVec2(rawKqUb_, rawKkUb_, curKHistUb, qScaledUb_, kBatchOutLocal_[wsSlot][p * alignK_], wpU);
                }
            } else {
                PipeBarrier<PIPE_V>();
            }

            Mul<float>(coefQUb_, wEffBatchUb_[p * gStride], rawKqUb_, wpU);
            Mul<float>(coefKUb_, wEffBatchUb_[p * gStride], rawKkUb_, wpU);
            PipeBarrier<PIPE_V>();

            const uint8_t brcbRepeats = static_cast<uint8_t>(AlignUpU32(wpU, kFp32PerBlock) / kFp32PerBlock);
            Brcb(broadTmpInUb_[0], coefQUb_, brcbRepeats, {1U, 8U});
            Brcb(broadTmpInUb_[broadKOff], coefKUb_, brcbRepeats, {1U, 8U});
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            SetVectorMask<float, MaskMode::NORMAL>(0ULL, vMask);
            if (wpU == 1U) {
                Mul<float, false>(dqBatchUb_[p * curAlignV_], curDHistUb, broadTmpInUb_[0], MASK_PLACEHOLDER, 1U,
                                  {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                Mul<float, false>(dkBatchUb_[p * curAlignV_], curDHistUb, broadTmpInUb_[broadKOff], MASK_PLACEHOLDER,
                                  1U, {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                ResetMask();
                if constexpr (!kRingIsBf16) {
                    if (h + 2U < histCnt) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                }
            } else {
                Mul<float, false>(prodQUb_, curDHistUb, broadTmpInUb_[0], MASK_PLACEHOLDER, static_cast<uint8_t>(wpU),
                                  {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                Mul<float, false>(prodKUb_, curDHistUb, broadTmpInUb_[broadKOff], MASK_PLACEHOLDER,
                                  static_cast<uint8_t>(wpU), {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                ResetMask();
                if constexpr (!kRingIsBf16) {
                    if (h + 2U < histCnt) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                }
                PipeBarrier<PIPE_V>();

                uint32_t remRows = wpU;
                while (remRows > 2U) {
                    const uint32_t half = remRows >> 1U;
                    const uint32_t hiStart = remRows - half;
                    Add<float>(prodQUb_[0], prodQUb_[0], prodQUb_[hiStart * curAlignV_], half * curAlignV_);
                    Add<float>(prodKUb_[0], prodKUb_[0], prodKUb_[hiStart * curAlignV_], half * curAlignV_);
                    PipeBarrier<PIPE_V>();
                    remRows = hiStart;
                }
                Add<float>(dqBatchUb_[p * curAlignV_], prodQUb_[0], prodQUb_[curAlignV_], curSingleV_);
                Add<float>(dkBatchUb_[p * curAlignV_], prodKUb_[0], prodKUb_[curAlignV_], curSingleV_);
            }
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        for (uint32_t h = 0U; h < histCnt; ++h) {
            const uint32_t p = histSlots[h];
            meta.h0DecaySlotArr[p] = wEffBatchUb_.GetValue(p * gStride + meta.wpUArr[p]);
        }
    }

    __aicore__ inline void RunStage3Pass3A(uint32_t wsSlot, BatchMeta &meta)
    {
        const uint32_t sqkSlotStride = 2U * alignV_;
        if (curSingleV_ > 0U) {
            const uint8_t vPad = static_cast<uint8_t>(curAlignV_ - curSingleV_);
            const uint32_t srcGapBytes = (alignV_ - curSingleV_) * static_cast<uint32_t>(sizeof(float));
            DataCopyExtParams sqkParams{2U, static_cast<uint32_t>(curSingleV_ * sizeof(float)), srcGapBytes, 0U, 0U};
            DataCopyPadExtParams<float> sqkPad{vPad > 0U, 0U, vPad, 0.0f};
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                DataCopyPad(sqkBatchUb_[p * 2U * curAlignV_], wsSqkBatchGm_[wsSlot][p * sqkSlotStride + vStart_],
                            sqkParams, sqkPad);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);

            // Batched Pass 1: scale sq and sk in place
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const uint32_t sqkOff = p * 2U * curAlignV_;
                const float h0Decay = meta.h0DecaySlotArr[p];
                Muls<float>(sqkBatchUb_[sqkOff], sqkBatchUb_[sqkOff], scale_ * h0Decay, curSingleV_);
                Muls<float>(sqkBatchUb_[sqkOff + curAlignV_], sqkBatchUb_[sqkOff + curAlignV_], h0Decay, curSingleV_);
            }
            PipeBarrier<PIPE_V>();

            // Batched Pass 2: add history readout dq / dk
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                if (meta.wpUArr[p] > 0U) {
                    const uint32_t sqkOff = p * 2U * curAlignV_;
                    const uint32_t vOff = p * curAlignV_;
                    Add<float>(sqkBatchUb_[sqkOff], sqkBatchUb_[sqkOff], dqBatchUb_[vOff], curSingleV_);
                    Add<float>(sqkBatchUb_[sqkOff + curAlignV_], sqkBatchUb_[sqkOff + curAlignV_], dkBatchUb_[vOff],
                               curSingleV_);
                }
            }
            PipeBarrier<PIPE_V>();

            // Batched Pass 3: dCur = v - sk
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const uint32_t vOff = p * curAlignV_;
                const uint32_t sqkOff = p * 2U * curAlignV_;
                Sub<float>(dCurBatchUb_[vOff], vBatchUb_[vOff], sqkBatchUb_[sqkOff + curAlignV_], curSingleV_);
            }
            PipeBarrier<PIPE_V>();

            // Batched Pass 4: dCur *= beta
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const uint32_t vOff = p * curAlignV_;
                Muls<float>(dCurBatchUb_[vOff], dCurBatchUb_[vOff], meta.betaSlotArr[p], curSingleV_);
            }
            PipeBarrier<PIPE_V>();

            // Batched Pass 5: sq += dCur * curKq
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const uint32_t vOff = p * curAlignV_;
                const uint32_t sqkOff = p * 2U * curAlignV_;
                Axpy<float, float>(sqkBatchUb_[sqkOff], dCurBatchUb_[vOff], meta.curKqSlotArr[p], curSingleV_);
            }
            PipeBarrier<PIPE_V>();

            // Batched Pass 6: cast out and dCur (and kRingOutBatch_ for fp32 state + bf16 ring)
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                Cast(attnOutBatch_[p * curAlignV_], sqkBatchUb_[p * 2U * curAlignV_], RoundMode::CAST_RINT, curSingleV_);
            }
            if constexpr (kRingIsBf16) {
                Cast(dCurOutBatch_, dCurBatchUb_, RoundMode::CAST_RINT, meta.validCnt * curAlignV_);
            }
        }
        if constexpr (!kStateIsBf16 && kRingIsBf16) {
            if (subIdx_ == 0U) {
                Cast(kRingOutBatch_, kBatchOutLocal_[wsSlot], RoundMode::CAST_RINT, meta.validCnt * alignK_);
            }
        }

        bool anyMte3 = (curSingleV_ > 0U);
        if (subIdx_ == 0U) {
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const bool writeRing = (!meta.isFlushArr[p]) && (meta.wpRawArr[p] >= 0) &&
                                       (meta.wpUArr[p] < maxCacheLen_);
                if (writeRing) {
                    Duplicate<float>(gOutBatch_[p * 8U], meta.gCurSlotArr[p], 8U);
                    anyMte3 = true;
                }
            }
        }
        if (!anyMte3) {
            return;
        }

        SetFlag<HardEvent::V_MTE3>(evVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evVMte3_);
        for (uint32_t p = 0U; p < meta.validCnt; ++p) {
            const uint64_t iN = meta.iNArr[p];
            const uint32_t iHv = meta.iHvArr[p];
            const uint32_t iH = meta.iHArr[p];
            const uint64_t stateIdx = meta.stateIdxArr[p];
            const uint32_t wpU = meta.wpUArr[p];
            const bool writeRing = (!meta.isFlushArr[p]) && (meta.wpRawArr[p] >= 0) && (wpU < maxCacheLen_);

            if (curSingleV_ > 0U) {
                const uint64_t outOff = (iN * HV_ + iHv) * realV_ + vStart_;
                DataCopyPad(attnOutGm_[outOff], attnOutBatch_[p * curAlignV_],
                            {1U, static_cast<uint16_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, 0U});
                if (writeRing) {
                    const uint64_t dDstOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ + wpU) * realV_ + vStart_;
                    if constexpr (kRingIsBf16) {
                        DataCopyPad(dCacheRefGm_[dDstOff], dCurOutBatch_[p * curAlignV_],
                                    {1U, static_cast<uint16_t>(curSingleV_ * sizeof(RingT)), 0U, 0U});
                    } else {
                        DataCopyPad(dCacheRefGm_[dDstOff], dCurBatchUb_[p * curAlignV_],
                                    {1U, static_cast<uint16_t>(curSingleV_ * sizeof(RingT)), 0U, 0U});
                    }
                }
            }
            if (subIdx_ == 0U && writeRing) {
                const uint64_t gDstOff = (stateIdx * HV_ + iHv) * maxCacheLen_ + wpU;
                DataCopyPad(gCacheRefGm_[gDstOff], gOutBatch_[p * 8U],
                            {1U, static_cast<uint16_t>(sizeof(float)), 0U, 0U});
                if ((iHv % G_) == 0U) {
                    const uint64_t kDstOff = ((stateIdx * H_ + iH) * maxCacheLen_ + wpU) * realK_;
                    if constexpr (kStateIsBf16 == kRingIsBf16) {
                        DataCopyPad(kCacheRefGm_[kDstOff], kBatchOutLocal_[wsSlot][p * alignK_],
                                    {1U, static_cast<uint16_t>(realK_ * sizeof(RingT)), 0U, 0U});
                    } else {
                        DataCopyPad(kCacheRefGm_[kDstOff], kRingOutBatch_[p * alignK_],
                                    {1U, static_cast<uint16_t>(realK_ * sizeof(RingT)), 0U, 0U});
                    }
                }
            }
        }
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
    }

    __aicore__ inline void RunStage3Pass3B(uint32_t wsSlot, const BatchMeta &meta)
    {
        if (curSingleV_ == 0U) {
            return;
        }
        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        const uint8_t stateRowStride = static_cast<uint8_t>(alignK_ / kFp32PerBlock);
        for (uint32_t p = 0U; p < meta.validCnt; ++p) {
            if (!(meta.isFlushArr[p] && meta.wpUArr[p] == 0U)) {
                continue;
            }
            const uint64_t stOff =
                meta.stateIdxArr[p] * stateSlotStride_ + (static_cast<uint64_t>(meta.iHvArr[p]) * realV_ + vStart_) * realK_;
            DataCopyExtParams stParams{static_cast<uint16_t>(curSingleV_),
                                       static_cast<uint32_t>(realK_ * sizeof(StateT)), 0U, 0U, 0U};
            DataCopyPadExtParams<StateT> stPad{kPad > 0U, 0U, kPad, static_cast<StateT>(0)};
            if constexpr (kStateIsBf16) {
                DataCopyPad(stateInBf16_, initStateGm_[stOff], stParams, stPad);
            } else {
                DataCopyPad(stateInUb_, initStateGm_[stOff], stParams, stPad);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);

            if constexpr (kStateIsBf16) {
                Cast(stateInUb_, stateInBf16_, RoundMode::CAST_NONE, curSingleV_ * alignK_);
                Cast(kUb_, kBatchOutLocal_[wsSlot][p * alignK_], RoundMode::CAST_NONE, alignK_);
                PipeBarrier<PIPE_V>();
            }
            Muls<float>(stateInUb_, stateInUb_, meta.alphaSlotArr[p], curSingleV_ * alignK_);
            Brcb(broadTmpInUb_, dCurBatchUb_[p * curAlignV_], curAlignV_ / kFp32PerBlock, {1U, 8U});
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            ResetMask();
            if constexpr (kStateIsBf16) {
                for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
                    MulAddDst<float, float, false>(stateInUb_[kOff], broadTmpInUb_, kUb_[kOff], MASK_PLACEHOLDER,
                                                   static_cast<uint8_t>(curSingleV_),
                                                   {1U, 0U, 1U, stateRowStride, 1U, 0U});
                }
                PipeBarrier<PIPE_V>();
                Cast(stateOutBf16_, stateInUb_, RoundMode::CAST_RINT, curSingleV_ * alignK_);
            } else {
                for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
                    MulAddDst<float, float, false>(stateInUb_[kOff], broadTmpInUb_,
                                                   kBatchOutLocal_[wsSlot][p * alignK_ + kOff], MASK_PLACEHOLDER,
                                                   static_cast<uint8_t>(curSingleV_),
                                                   {1U, 0U, 1U, stateRowStride, 1U, 0U});
                }
            }

            SetFlag<HardEvent::V_MTE3>(evVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evVMte3_);
            if constexpr (kStateIsBf16) {
                DataCopyPad(stateRefGm_[stOff], stateOutBf16_,
                            {static_cast<uint16_t>(curSingleV_),
                             static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
            } else {
                DataCopyPad(stateRefGm_[stOff], stateInUb_,
                            {static_cast<uint16_t>(curSingleV_),
                             static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        }
    }

    __aicore__ inline void RunStage4PrepChunk(uint32_t wsSlot, const BatchMeta &meta, uint32_t fBase, uint32_t fCnt)
    {
        const uint32_t gStride = alignL_ + 16U;
        const uint32_t dSlotStride = kMaxFlushKPad * alignV_;
        const uint32_t kSlotStride = kMaxFlushKPad * kAligned16_;
        const uint8_t vPad = static_cast<uint8_t>(curAlignV_ - curSingleV_);
        const uint8_t kPadBytes = static_cast<uint8_t>(kAligned16_ - realK_);
        const uint32_t dSrcStride = (realV_ - curSingleV_) * static_cast<uint32_t>(sizeof(RingT));
        DataCopyPadExtParams<RingT> dPad{vPad > 0U, 0U, vPad, static_cast<RingT>(0)};
        DataCopyPadExtParams<RingT> kHistPad{kPadBytes > 0U, 0U, kPadBytes, static_cast<RingT>(0)};

        // Loop 1: truly overlapped double-buffered preparation of wsDFlushBatchGm_ & wsKFlushBatchGm_
        // Reuses meta.h0DecaySlotArr[p] and wEffBatchUb_[p * gStride] from RunStage2Aiv.
        {
            const uint32_t p0 = meta.flushSlotIdx[fBase];
            const uint32_t wpU0 = meta.wpUArr[p0];
            if (curSingleV_ > 0U) {
                const uint64_t dOff0 = ((meta.stateIdxArr[p0] * HV_ + meta.iHvArr[p0]) * maxCacheLen_ * realV_) + vStart_;
                DataCopyExtParams dParams0{static_cast<uint16_t>(wpU0),
                                           static_cast<uint32_t>(curSingleV_ * sizeof(RingT)), dSrcStride, 0U, 0U};
                DataCopyPad(dHistInLocal_[0], dCacheGm_[dOff0], dParams0, dPad);
            }
            if (subIdx_ == 0U) {
                const uint64_t kHistOff0 = (meta.stateIdxArr[p0] * H_ + meta.iHArr[p0]) * maxCacheLen_ * realK_;
                DataCopyExtParams kHistParams0{static_cast<uint16_t>(wpU0),
                                               static_cast<uint32_t>(realK_ * sizeof(RingT)), 0U, 0U, 0U};
                DataCopyPad(kHistInLocal_[0], kCacheGm_[kHistOff0], kHistParams0, kHistPad);
            }
            SetFlag<HardEvent::MTE2_V>(evTileReady_[0]);
        }
        const uint8_t vRowStride = static_cast<uint8_t>(curAlignV_ / kFp32PerBlock);
        const uint64_t vMask = (curAlignV_ == 64U) ? ~0ULL : ((1ULL << curAlignV_) - 1ULL);
        for (uint32_t f = 0U; f < fCnt; ++f) {
            const uint32_t buf = f & 1U;
            const uint32_t p = meta.flushSlotIdx[fBase + f];
            const uint32_t wpU = meta.wpUArr[p];
            const uint32_t kPad = AlignUpU32(wpU + 1U, 16U);

            if (f + 1U < fCnt) {
                const uint32_t nxtBuf = (f + 1U) & 1U;
                const uint32_t pNxt = meta.flushSlotIdx[fBase + f + 1U];
                const uint32_t wpUNxt = meta.wpUArr[pNxt];
                if (f >= 1U) {
                    if (curSingleV_ > 0U || (!kStateIsBf16 && kRingIsBf16 && subIdx_ == 0U)) {
                        WaitFlag<HardEvent::V_MTE2>(evTileDone_[nxtBuf]);
                    }
                    if constexpr (kStateIsBf16 == kRingIsBf16) {
                        if (subIdx_ == 0U) {
                            WaitFlag<HardEvent::MTE3_MTE2>(evFlushKOut_[nxtBuf]);
                        }
                    }
                }
                if (curSingleV_ > 0U) {
                    const uint64_t dOffN =
                        ((meta.stateIdxArr[pNxt] * HV_ + meta.iHvArr[pNxt]) * maxCacheLen_ * realV_) + vStart_;
                    DataCopyExtParams dParamsN{static_cast<uint16_t>(wpUNxt),
                                               static_cast<uint32_t>(curSingleV_ * sizeof(RingT)), dSrcStride, 0U,
                                               0U};
                    DataCopyPad(dHistInLocal_[nxtBuf], dCacheGm_[dOffN], dParamsN, dPad);
                }
                if (subIdx_ == 0U) {
                    const uint64_t kHistOffN =
                        (meta.stateIdxArr[pNxt] * H_ + meta.iHArr[pNxt]) * maxCacheLen_ * realK_;
                    DataCopyExtParams kHistParamsN{static_cast<uint16_t>(wpUNxt),
                                                   static_cast<uint32_t>(realK_ * sizeof(RingT)), 0U, 0U, 0U};
                    DataCopyPad(kHistInLocal_[nxtBuf], kCacheGm_[kHistOffN], kHistParamsN, kHistPad);
                }
                SetFlag<HardEvent::MTE2_V>(evTileReady_[nxtBuf]);
            }

            WaitFlag<HardEvent::MTE2_V>(evTileReady_[buf]);

            if constexpr (!kStateIsBf16 && kRingIsBf16) {
                if (subIdx_ == 0U) {
                    if (f > 0U) {
                        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                    }
                    Cast(kFlushOutTmp_, kHistInLocal_[buf], RoundMode::CAST_NONE, wpU * alignK_);
                }
            }

            if (curSingleV_ > 0U) {
                const uint8_t brcbRepeats = static_cast<uint8_t>(AlignUpU32(wpU, kFp32PerBlock) / kFp32PerBlock);
                if constexpr (kRingIsBf16) {
                    Cast(dHistUb_, dHistInLocal_[buf], RoundMode::CAST_NONE, wpU * curAlignV_);
                }
                Brcb(broadTmpInUb_, wEffBatchUb_[p * gStride], brcbRepeats, {1U, 8U});
                if constexpr (kRingIsBf16) {
                    if (f + 2U < fCnt) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                }
                if (f >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
                }
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                SetVectorMask<float, MaskMode::NORMAL>(0ULL, vMask);
                if constexpr (kRingIsBf16) {
                    Mul<float, false>(dHistUb_, dHistUb_, broadTmpInUb_, MASK_PLACEHOLDER, static_cast<uint8_t>(wpU),
                                      {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                } else {
                    Mul<float, false>(dFlushOut_[buf], dHistInLocal_[buf], broadTmpInUb_, MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(wpU), {1U, 1U, 0U, vRowStride, vRowStride, 1U});
                }
                ResetMask();
                if constexpr (!kRingIsBf16) {
                    if (f + 2U < fCnt) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                }
                PipeBarrier<PIPE_V>();
                if constexpr (kStateIsBf16) {
                    Cast(dFlushOut_[buf], dHistUb_, RoundMode::CAST_RINT, wpU * curAlignV_);
                    Cast(dFlushOut_[buf][wpU * curAlignV_], dCurBatchUb_[p * curAlignV_], RoundMode::CAST_RINT,
                         curAlignV_);
                    if (wpU + 1U < kPad) {
                        Duplicate<float>(tmpRowUb_, 0.0f, curAlignV_);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t j = wpU + 1U; j < kPad; ++j) {
                            Cast(dFlushOut_[buf][j * curAlignV_], tmpRowUb_, RoundMode::CAST_RINT, curAlignV_);
                        }
                    }
                } else {
                    if constexpr (kRingIsBf16) {
                        Adds<float>(dFlushOut_[buf], dHistUb_, 0.0f, wpU * curAlignV_);
                    }
                    Adds<float>(dFlushOut_[buf][wpU * curAlignV_], dCurBatchUb_[p * curAlignV_], 0.0f, curAlignV_);
                    if (wpU + 1U < kPad) {
                        Duplicate<float>(dFlushOut_[buf][(wpU + 1U) * curAlignV_], 0.0f,
                                         (kPad - (wpU + 1U)) * curAlignV_);
                    }
                }
            } else if constexpr (!kStateIsBf16 && kRingIsBf16) {
                if (subIdx_ == 0U && f + 2U < fCnt) {
                    SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                }
            }

            SetFlag<HardEvent::V_MTE3>(evFlushOutReady_[buf]);
            WaitFlag<HardEvent::V_MTE3>(evFlushOutReady_[buf]);

            if (curSingleV_ > 0U) {
                const uint64_t wsDOff = f * dSlotStride + vStart_;
                if (curAlignV_ == curSingleV_) {
                    const uint32_t dDstStride = (alignV_ - curSingleV_) * static_cast<uint32_t>(sizeof(StateT));
                    DataCopyPad(wsDFlushBatchGm_[wsDOff], dFlushOut_[buf],
                                {static_cast<uint16_t>(kPad),
                                 static_cast<uint32_t>(curSingleV_ * sizeof(StateT)), 0U, dDstStride, 0U});
                } else {
                    for (uint32_t j = 0U; j < kPad; ++j) {
                        DataCopyPad(wsDFlushBatchGm_[f * dSlotStride + j * alignV_ + vStart_],
                                    dFlushOut_[buf][j * curAlignV_],
                                    {1U, static_cast<uint16_t>(curSingleV_ * sizeof(StateT)), 0U, 0U});
                    }
                }
                if (f + 2U < fCnt) {
                    SetFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
                }
            }

            if (subIdx_ == 0U) {
                const uint64_t wsKOff = f * kSlotStride;
                if constexpr (kStateIsBf16 == kRingIsBf16) {
                    if (kAligned16_ == realK_) {
                        DataCopyPad(wsKFlushBatchGm_[wsKOff], kHistInLocal_[buf],
                                    {1U, static_cast<uint16_t>(wpU * realK_ * sizeof(StateT)), 0U, 0U});
                    } else {
                        for (uint32_t j = 0U; j < wpU; ++j) {
                            DataCopyPad(wsKFlushBatchGm_[wsKOff + j * kAligned16_], kHistInLocal_[buf][j * kAligned16_],
                                        {1U, static_cast<uint16_t>(kAligned16_ * sizeof(StateT)), 0U, 0U});
                        }
                    }
                } else {
                    DataCopyPad(wsKFlushBatchGm_[wsKOff], kFlushOutTmp_,
                                {1U, static_cast<uint16_t>(wpU * realK_ * sizeof(StateT)), 0U, 0U});
                }
                DataCopyPad(wsKFlushBatchGm_[wsKOff + wpU * kAligned16_], kBatchOutLocal_[wsSlot][p * alignK_],
                            {1U, static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
                const uint32_t tailZeros = kPad - (wpU + 1U);
                if (tailZeros > 0U) {
                    DataCopyPad(wsKFlushBatchGm_[wsKOff + (wpU + 1U) * kAligned16_], zeroKFlushLocal_,
                                {static_cast<uint16_t>(tailZeros),
                                 static_cast<uint16_t>(kAligned16_ * sizeof(StateT)), 0U, 0U});
                }
                if constexpr (kStateIsBf16 == kRingIsBf16) {
                    if (f + 2U < fCnt) {
                        SetFlag<HardEvent::MTE3_MTE2>(evFlushKOut_[buf]);
                    }
                } else {
                    if (f + 1U < fCnt) {
                        SetFlag<HardEvent::MTE3_V>(evMte3V_);
                    }
                }
            }
        }

        CrossCoreSetFlag<0x2, PIPE_MTE3>(0x4);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    __aicore__ inline void IssueFlushStateLoad(uint32_t sOff, uint32_t tCurV, uint64_t stOff, uint64_t dhOff,
                                               uint8_t kPadState, uint8_t kPadDh)
    {
        DataCopyExtParams stParams{static_cast<uint16_t>(tCurV),
                                   static_cast<uint32_t>(realK_ * sizeof(StateT)), 0U, 0U, 0U};
        DataCopyPadExtParams<StateT> stPad{kPadState > 0U, 0U, kPadState, static_cast<StateT>(0)};
        DataCopyExtParams dhParams{static_cast<uint16_t>(tCurV),
                                   static_cast<uint32_t>(kAligned16_ * sizeof(StateT)), 0U, 0U, 0U};
        DataCopyPadExtParams<StateT> dhPad{kPadDh > 0U, 0U, kPadDh, static_cast<StateT>(0)};
        if constexpr (kStateIsBf16) {
            DataCopyPad(stateInBf16_[sOff], initStateGm_[stOff], stParams, stPad);
            DataCopyPad(dhInBf16_[sOff], wsDeltaHBatchGm_[dhOff], dhParams, dhPad);
        } else {
            DataCopyPad(stateInUb_[sOff], initStateGm_[stOff], stParams, stPad);
            DataCopyPad(broadTmpInUb_[sOff], wsDeltaHBatchGm_[dhOff], dhParams, dhPad);
        }
    }

    __aicore__ inline void RunStage4ApplyChunk(const BatchMeta &meta, uint32_t fBase, uint32_t fCnt)
    {
        if (curSingleV_ == 0U) {
            return;
        }
        const uint32_t outSlotStride = alignV_ * kAligned16_;
        const uint8_t kPadState = static_cast<uint8_t>(alignK_ - realK_);
        const uint8_t kPadDh = static_cast<uint8_t>(alignK_ - kAligned16_);
        const uint32_t vTileStep = (curAlignV_ / 2U) & ~15U;

        // Loop 2: 3-stage double-buffered MTE2 || PIPE_V || MTE3 for stateRefGm_
        if (vTileStep >= 16U) {
            const uint32_t tilesPerFlush = (curSingleV_ + vTileStep - 1U) / vTileStep;
            const uint32_t numFlTiles = fCnt * tilesPerFlush;
            const uint32_t tileStateElems = vTileStep * alignK_;

            {
                const uint32_t p0 = meta.flushSlotIdx[fBase];
                const uint64_t stOff0 = meta.stateIdxArr[p0] * stateSlotStride_ +
                                        (static_cast<uint64_t>(meta.iHvArr[p0]) * realV_ + vStart_) * realK_;
                const uint64_t dhOff0 = vStart_ * kAligned16_;
                const uint32_t tCurV0 = (curSingleV_ < vTileStep) ? curSingleV_ : vTileStep;
                IssueFlushStateLoad(0U, tCurV0, stOff0, dhOff0, kPadState, kPadDh);
                SetFlag<HardEvent::MTE2_V>(evTileReady_[0]);
            }
            for (uint32_t flIdx = 0U; flIdx < numFlTiles; ++flIdx) {
                const uint32_t buf = flIdx & 1U;
                const uint32_t f = flIdx / tilesPerFlush;
                const uint32_t vt = flIdx % tilesPerFlush;
                const uint32_t tStart = vt * vTileStep;
                const uint32_t remV = curSingleV_ - tStart;
                const uint32_t tCurV = (remV < vTileStep) ? remV : vTileStep;
                const uint32_t tElems = tCurV * alignK_;
                const uint32_t p = meta.flushSlotIdx[fBase + f];
                const uint32_t iHv = meta.iHvArr[p];
                const uint64_t stateIdx = meta.stateIdxArr[p];
                const uint64_t stOff =
                    stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart_ + tStart) * realK_;
                const uint32_t sOff = buf * tileStateElems;

                if (flIdx + 1U < numFlTiles) {
                    const uint32_t nxtBuf = (flIdx + 1U) & 1U;
                    const uint32_t flN = flIdx + 1U;
                    const uint32_t fN = flN / tilesPerFlush;
                    const uint32_t vtN = flN % tilesPerFlush;
                    const uint32_t tStartN = vtN * vTileStep;
                    const uint32_t remVN = curSingleV_ - tStartN;
                    const uint32_t tCurVN = (remVN < vTileStep) ? remVN : vTileStep;
                    const uint32_t pN = meta.flushSlotIdx[fBase + fN];
                    const uint64_t stOffN =
                        meta.stateIdxArr[pN] * stateSlotStride_ +
                        (static_cast<uint64_t>(meta.iHvArr[pN]) * realV_ + vStart_ + tStartN) * realK_;
                    const uint64_t dhOffN = fN * outSlotStride + (vStart_ + tStartN) * kAligned16_;
                    const uint32_t sOffN = nxtBuf * tileStateElems;
                    if (flIdx >= 1U) {
                        WaitFlag<HardEvent::V_MTE2>(evTileDone_[nxtBuf]);
                    }
                    IssueFlushStateLoad(sOffN, tCurVN, stOffN, dhOffN, kPadState, kPadDh);
                    SetFlag<HardEvent::MTE2_V>(evTileReady_[nxtBuf]);
                }

                WaitFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
                if constexpr (kStateIsBf16) {
                    Cast(stateInUb_[sOff], stateInBf16_[sOff], RoundMode::CAST_NONE, tElems);
                    Cast(broadTmpInUb_[sOff], dhInBf16_[sOff], RoundMode::CAST_NONE, tElems);
                    if (flIdx + 2U < numFlTiles) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                    PipeBarrier<PIPE_V>();
                    Muls<float>(stateInUb_[sOff], stateInUb_[sOff], meta.h0DecaySlotArr[p], tElems);
                    PipeBarrier<PIPE_V>();
                    Add<float>(stateInUb_[sOff], stateInUb_[sOff], broadTmpInUb_[sOff], tElems);
                    if (flIdx >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(stateOutBf16_[sOff], stateInUb_[sOff], RoundMode::CAST_RINT, tElems);

                    SetFlag<HardEvent::V_MTE3>(evFlushOutReady_[buf]);
                    WaitFlag<HardEvent::V_MTE3>(evFlushOutReady_[buf]);
                    DataCopyPad(stateRefGm_[stOff], stateOutBf16_[sOff],
                                {static_cast<uint16_t>(tCurV), static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U,
                                 0U});
                } else {
                    Muls<float>(stateInUb_[sOff], stateInUb_[sOff], meta.h0DecaySlotArr[p], tElems);
                    if (flIdx >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
                    }
                    PipeBarrier<PIPE_V>();
                    Add<float>(stateOutUb_[sOff], stateInUb_[sOff], broadTmpInUb_[sOff], tElems);
                    if (flIdx + 2U < numFlTiles) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }

                    SetFlag<HardEvent::V_MTE3>(evFlushOutReady_[buf]);
                    WaitFlag<HardEvent::V_MTE3>(evFlushOutReady_[buf]);
                    DataCopyPad(stateRefGm_[stOff], stateOutUb_[sOff],
                                {static_cast<uint16_t>(tCurV), static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U,
                                 0U});
                }
                SetFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
            }
            const uint32_t drainCnt = (numFlTiles < 2U) ? numFlTiles : 2U;
            for (uint32_t d = 0U; d < drainCnt; ++d) {
                WaitFlag<HardEvent::MTE3_V>(evFlushDOut_[d]);
            }
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        } else {
            for (uint32_t f = 0U; f < fCnt; ++f) {
                const uint32_t p = meta.flushSlotIdx[fBase + f];
                const uint32_t iHv = meta.iHvArr[p];
                const uint64_t stateIdx = meta.stateIdxArr[p];
                const uint64_t stOff =
                    stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart_) * realK_;

                if (f > 0U) {
                    WaitFlag<HardEvent::V_MTE2>(evVMte2_);
                }
                const uint64_t dhOff = f * outSlotStride + vStart_ * kAligned16_;
                IssueFlushStateLoad(0U, curSingleV_, stOff, dhOff, kPadState, kPadDh);

                SetFlag<HardEvent::MTE2_V>(evMte2V_);
                WaitFlag<HardEvent::MTE2_V>(evMte2V_);

                if constexpr (kStateIsBf16) {
                    Cast(stateInUb_, stateInBf16_, RoundMode::CAST_NONE, curSingleV_ * alignK_);
                    Cast(broadTmpInUb_, dhInBf16_, RoundMode::CAST_NONE, curSingleV_ * alignK_);
                    if (f + 1U < fCnt) {
                        SetFlag<HardEvent::V_MTE2>(evVMte2_);
                    }
                    PipeBarrier<PIPE_V>();
                    Muls<float>(stateInUb_, stateInUb_, meta.h0DecaySlotArr[p], curSingleV_ * alignK_);
                    PipeBarrier<PIPE_V>();
                    Add<float>(stateInUb_, stateInUb_, broadTmpInUb_, curSingleV_ * alignK_);
                    if (f > 0U) {
                        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(stateOutBf16_, stateInUb_, RoundMode::CAST_RINT, curSingleV_ * alignK_);

                    SetFlag<HardEvent::V_MTE3>(evVMte3_);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3_);
                    DataCopyPad(stateRefGm_[stOff], stateOutBf16_,
                                {static_cast<uint16_t>(curSingleV_),
                                 static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
                } else {
                    Muls<float>(stateInUb_, stateInUb_, meta.h0DecaySlotArr[p], curSingleV_ * alignK_);
                    if (f > 0U) {
                        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                    }
                    PipeBarrier<PIPE_V>();
                    Add<float>(stateOutUb_, stateInUb_, broadTmpInUb_, curSingleV_ * alignK_);
                    if (f + 1U < fCnt) {
                        SetFlag<HardEvent::V_MTE2>(evVMte2_);
                    }

                    SetFlag<HardEvent::V_MTE3>(evVMte3_);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3_);
                    DataCopyPad(stateRefGm_[stOff], stateOutUb_,
                                {static_cast<uint16_t>(curSingleV_),
                                 static_cast<uint16_t>(realK_ * sizeof(StateT)), 0U, 0U});
                }
                SetFlag<HardEvent::MTE3_V>(evMte3V_);
            }
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        }
    }

private:
    GlobalTensor<bfloat16_t> mixQkvGm_;
    GlobalTensor<bfloat16_t> aGm_;
    GlobalTensor<bfloat16_t> bGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<bfloat16_t> dtBiasBf16Gm_;
    GlobalTensor<float> dtBiasFp32Gm_;
    GlobalTensor<StateT> initStateGm_;
    GlobalTensor<RingT> dCacheGm_;
    GlobalTensor<RingT> kCacheGm_;
    GlobalTensor<float> gCacheGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<int32_t> writePosGm_;
    GlobalTensor<int32_t> forceFlushGm_;

    GlobalTensor<bfloat16_t> attnOutGm_;
    GlobalTensor<StateT> stateRefGm_;
    GlobalTensor<RingT> dCacheRefGm_;
    GlobalTensor<RingT> kCacheRefGm_;
    GlobalTensor<float> gCacheRefGm_;

    GlobalTensor<StateT> wsQkBatchGm_[2];
    GlobalTensor<float> wsSqkBatchGm_[2];
    GlobalTensor<StateT> wsDFlushBatchGm_;
    GlobalTensor<StateT> wsKFlushBatchGm_;
    GlobalTensor<StateT> wsDeltaHBatchGm_;

    TPipe *pipe_ = nullptr;

    // AIC buffers & events
    TBuf<TPosition::A1> bufL1A_;
    TBuf<TPosition::A1> bufL1B_;
    TBuf<TPosition::A2> bufL0A_;
    TBuf<TPosition::B2> bufL0B_;
    TBuf<TPosition::CO1> bufL0C_;
    LocalTensor<StateT> l1A_;
    LocalTensor<StateT> l1B_;
    LocalTensor<StateT> l0A_;
    LocalTensor<StateT> l0B_;
    LocalTensor<float> l0C_;
    event_t evMte2Mte1_[2]{};
    event_t evMte1Mte2_[2]{};
    event_t evMte1M_[2]{};
    event_t evMMte1_[2]{};
    event_t evMFix_[2]{};
    event_t evFixM_[2]{};

    // AIV buffers & events
    TBuf<TPosition::VECCALC> mainBuf_;
    LocalTensor<bfloat16_t> stateInBf16_;
    LocalTensor<bfloat16_t> stateOutBf16_;
    LocalTensor<float> stateInUb_;
    LocalTensor<float> stateOutUb_;
    LocalTensor<bfloat16_t> dhInBf16_;
    LocalTensor<float> broadTmpInUb_;

    LocalTensor<float> kHistUb_;
    LocalTensor<RingT> kHistInLocal_[2];
    LocalTensor<float> dHistUb_;
    LocalTensor<RingT> dHistInLocal_[2];
    LocalTensor<StateT> dFlushOut_[2];
    LocalTensor<float> kFlushOutTmp_;
    LocalTensor<StateT> zeroKFlushLocal_;

    LocalTensor<StateT> kBatchOutLocal_[2];
    LocalTensor<StateT> qBatchOutLocal_[2];
    LocalTensor<float> vBatchUb_;
    LocalTensor<float> dqBatchUb_;
    LocalTensor<float> dkBatchUb_;
    LocalTensor<float> dCurBatchUb_;

    LocalTensor<bfloat16_t> qInBatchLocal_;
    LocalTensor<bfloat16_t> kInBatchLocal_;
    LocalTensor<float> qBatchUb_;
    LocalTensor<float> kBatchUb_;
    LocalTensor<float> wEffBatchUb_;

    LocalTensor<bfloat16_t> vBatchInLocal_;
    LocalTensor<float> sqkBatchUb_;
    LocalTensor<bfloat16_t> attnOutBatch_;
    LocalTensor<RingT> dCurOutBatch_;
    LocalTensor<RingT> kRingOutBatch_;
    LocalTensor<float> gOutBatch_;

    LocalTensor<bfloat16_t> zeroOutLocal_;

    LocalTensor<float> qUb_;
    LocalTensor<float> kUb_;
    LocalTensor<float> qScaledUb_;

    LocalTensor<float> gHistUb_[2];
    LocalTensor<float> wAllUb_;
    LocalTensor<float> rawKqUb_;
    LocalTensor<float> rawKkUb_;
    LocalTensor<float> coefQUb_;
    LocalTensor<float> coefKUb_;

    LocalTensor<float> tmpSumUb_;
    LocalTensor<float> prodQUb_;
    LocalTensor<float> prodKUb_;
    LocalTensor<float> tmpRowUb_;

    LocalTensor<float> aLogUb_;
    LocalTensor<float> dtBiasUb_;
    LocalTensor<bfloat16_t> dtBiasInLocal_;
    LocalTensor<float> negExpAUb_;

    LocalTensor<bfloat16_t> aValLocal_;
    LocalTensor<bfloat16_t> bValLocal_;
    LocalTensor<float> aValUb_;
    LocalTensor<float> bValUb_;
    LocalTensor<float> dtTmpUb_;
    LocalTensor<float> negATmpUb_;
    LocalTensor<float> xUb_;
    LocalTensor<float> softUb_;
    LocalTensor<float> gVecUb_;

    event_t evMte2V_{};
    event_t evVS_{};
    event_t evSV_{};
    event_t evVMte3_{};
    event_t evMte3V_{};
    event_t evMte3Mte2_{};
    event_t evVMte2_{};
    event_t evTileReady_[2]{};
    event_t evGReady_[2]{};
    event_t evTileDone_[2]{};
    event_t evFlushOutReady_[2]{};
    event_t evFlushDOut_[2]{};
    event_t evFlushKOut_[2]{};

    uint32_t B_;
    uint32_t H_;
    uint32_t HV_;
    uint32_t G_;
    uint32_t realK_;
    uint32_t realV_;
    uint32_t maxCacheLen_;
    uint32_t alignK_;
    uint32_t kAligned16_;
    uint32_t alignV_;
    uint32_t alignL_;
    uint32_t alignHV_;
    uint32_t usedAicCores_;
    uint64_t aicWsStrideBytes_;
    uint32_t tokenStrideElems_;
    bool hasForceFlush_;
    bool useQkL2Norm_;
    bool dtBiasIsBf16_;
    uint64_t stateSlotStride_;
    float scale_;

    uint64_t aicId_;
    uint32_t subIdx_;
    uint32_t vStart_;
    uint32_t curSingleV_;
    uint32_t curAlignV_;
};

}  // namespace gdn_replayssm_arch22_detail

