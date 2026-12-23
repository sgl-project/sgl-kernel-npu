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

__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t align)
{
    return ((x + align - 1U) / align) * align;
}

template <typename StateT, typename RingT>
class FusedLinearReplaySsmDecodeKernel
{
    static constexpr bool kStateIsBf16 = IsSameType<StateT, bfloat16_t>::value;
    static constexpr bool kRingIsBf16 = IsSameType<RingT, bfloat16_t>::value;
    static constexpr uint32_t kFp32PerBlock = 8U;
    static constexpr uint32_t kVecFloat = 64U;
    static constexpr uint32_t kMaxCacheLen = 32U;
    static constexpr uint32_t kBatchChunk = 64U;
    static constexpr uint32_t kFlushBrcbChunk = 16U;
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
                const uint64_t iN = workIdx / HV_;
                const uint32_t iHv = static_cast<uint32_t>(workIdx % HV_);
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
        for (uint32_t acc = 0U; acc < 4U; ++acc) {
            BindTensor(dqAcc_[acc], vStep_, off, bind);
            BindTensor(dkAcc_[acc], vStep_, off, bind);
        }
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
        DataCopyParams abParams{1U, static_cast<uint16_t>(chunkLen * sizeof(bfloat16_t)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(aValLocal_, aGm_[chunkStart], abParams, padEmpty);
        DataCopyPad(bValLocal_, bGm_[chunkStart], abParams, padEmpty);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);

        for (uint32_t k = 0U; k < chunkLen; ++k) {
            const uint32_t iHv = static_cast<uint32_t>((chunkStart + k) % HV_);
            dtTmpUb_.SetValue(k, dtBiasUb_.GetValue(iHv));
            negATmpUb_.SetValue(k, negExpAUb_.GetValue(iHv));
        }
        SetFlag<HardEvent::S_V>(evSV_);

        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Cast(aValUb_, aValLocal_, RoundMode::CAST_NONE, chunkAlign);
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);
        PipeBarrier<PIPE_V>();

        Sigmoid<float, false>(bValUb_, bValUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValLocal_, bValUb_, RoundMode::CAST_RINT, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);

        WaitFlag<HardEvent::S_V>(evSV_);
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
                                     const LocalTensor<float> &vec, uint32_t rows)
    {
        const uint8_t rowStride = static_cast<uint8_t>(alignK_ / kFp32PerBlock);
        SetMaskNorm();
        ResetMask();
        for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
            Mul<float, false>(broadTmpInUb_[kOff], mat[kOff], vec[kOff], MASK_PLACEHOLDER,
                              static_cast<uint8_t>(rows), {1U, 1U, 1U, rowStride, rowStride, 0U});
        }
        PipeBarrier<PIPE_V>();
        ReduceSumRowsReuseSource(dstVec, broadTmpInUb_, rows, alignK_);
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
                RowMatVec(rawKqUb_, kHistUb_, qScaledUb_, wpU);
                RowMatVec(rawKkUb_, kHistUb_, kUb_, wpU);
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
        float coefQArr[kMaxCacheLen];
        float coefKArr[kMaxCacheLen];
        float wFlushArr[kMaxCacheLen];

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
            if (!isFlush) {
                for (uint32_t j = 0U; j < wpU; ++j) {
                    coefQArr[j] = coefQUb_.GetValue(j);
                    coefKArr[j] = coefKUb_.GetValue(j);
                }
            } else {
                for (uint32_t j = 0U; j < wpU; ++j) {
                    wFlushArr[j] = wEffUb_.GetValue(j);
                }
            }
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
                    const uint32_t activeAccs = (wpU < 4U) ? wpU : 4U;
                    for (uint32_t acc = 0U; acc < activeAccs; ++acc) {
                        Duplicate<float>(dqAcc_[acc], 0.0f, curSingleV);
                        Duplicate<float>(dkAcc_[acc], 0.0f, curSingleV);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t jBase = 0U; jBase < wpU; jBase += 4U) {
                        const uint32_t jEnd = (jBase + 4U < wpU) ? (jBase + 4U) : wpU;
                        for (uint32_t j = jBase; j < jEnd; ++j) {
                            const uint32_t acc = j - jBase;
                            const uint32_t dRowOff = j * curAlignV;
                            Axpy<float, float>(dqAcc_[acc], curDHistUb[dRowOff], coefQArr[j], curSingleV);
                            Axpy<float, float>(dkAcc_[acc], curDHistUb[dRowOff], coefKArr[j], curSingleV);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t acc = 1U; acc < activeAccs; ++acc) {
                        Add<float>(dqAcc_[0], dqAcc_[0], dqAcc_[acc], curSingleV);
                        Add<float>(dkAcc_[0], dkAcc_[0], dkAcc_[acc], curSingleV);
                        PipeBarrier<PIPE_V>();
                    }
                    Add<float>(sqUb_, sqUb_, dqAcc_[0], curSingleV);
                    Add<float>(skUb_, skUb_, dkAcc_[0], curSingleV);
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
                    for (uint32_t j = 0U; j < wpU; ++j) {
                        const uint32_t dRowOff = j * curAlignV;
                        Muls<float>(curDHistUb[dRowOff], curDHistUb[dRowOff], wFlushArr[j], curSingleV);
                    }
                }
                PipeBarrier<PIPE_V>();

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
    LocalTensor<float> dqAcc_[4];
    LocalTensor<float> dkAcc_[4];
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

class FusedLinearReplaySsmDecodeCubeMixKernel
{
    static constexpr uint32_t kFp32PerBlock = 8U;
    static constexpr uint32_t kVecFloat = 64U;
    static constexpr uint32_t kMaxCacheLen = 32U;
    static constexpr uint32_t kBatchChunk = 64U;
    static constexpr uint32_t kCubeBatch = 16U;
    static constexpr uint32_t kFlushBatch = 8U;
    static constexpr uint32_t kMaxFlushKPad = 48U;
    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};

    // Workspace layout inside each AIC core's 1088 KB slice:
    // wsQkBatchGm_[2] : 2 * (16 * 16 * 128 * 2)  = 128 KB ([0, 128 KB))
    // wsSqkBatchGm_[2]: 2 * (16 * 16 * 128 * 4)  = 256 KB ([128 KB, 384 KB))
    // wsDFlushBatchGm_:  8 * 48 * 128 * 2        = 96 KB  ([384 KB, 480 KB))
    // wsKFlushBatchGm_:  8 * 48 * 128 * 2        = 96 KB  ([480 KB, 576 KB))
    // wsDeltaHBatchGm_:  8 * 128 * 128 * 4       = 512 KB ([576 KB, 1088 KB))
    static constexpr uint64_t kWsQkOff0 = 0ULL;
    static constexpr uint64_t kWsQkOff1 = 64ULL * 1024ULL;
    static constexpr uint64_t kWsSqkOff0 = 128ULL * 1024ULL;
    static constexpr uint64_t kWsSqkOff1 = 256ULL * 1024ULL;
    static constexpr uint64_t kWsDFlushOff = 384ULL * 1024ULL;
    static constexpr uint64_t kWsKFlushOff = 480ULL * 1024ULL;
    static constexpr uint64_t kWsDeltaHOff = 576ULL * 1024ULL;

    static constexpr uint32_t kL1ASlotElems = kMaxFlushKPad * 128U;  // 12 KB per slot
    static constexpr uint32_t kL1BSlotElems = 128U * 128U;           // 32 KB per slot
    static constexpr uint32_t kL0ASlotElems = 128U * kMaxFlushKPad;  // 12 KB per slot
    static constexpr uint32_t kL0BSlotElems = 128U * 128U;           // 32 KB per slot
    static constexpr uint32_t kL0CSlotElems = 128U * 128U;           // 64 KB per slot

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
        float totalDecaySlotArr[kCubeBatch];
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
          scale_(td.scale),
          cachedN_(UINT64_MAX),
          cachedH_(UINT32_MAX),
          curKq_(0.0f)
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

        initStateGm_.SetGlobalBuffer((__gm__ bfloat16_t *)initialState);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices);
        writePosGm_.SetGlobalBuffer((__gm__ int32_t *)writePos);
        if (hasForceFlush_) {
            forceFlushGm_.SetGlobalBuffer((__gm__ int32_t *)forceFlush);
        }

        __gm__ uint8_t *wsBase = userWs + aicId_ * aicWsStrideBytes_;
        wsQkBatchGm_[0].SetGlobalBuffer((__gm__ bfloat16_t *)(wsBase + kWsQkOff0));
        wsQkBatchGm_[1].SetGlobalBuffer((__gm__ bfloat16_t *)(wsBase + kWsQkOff1));
        wsSqkBatchGm_[0].SetGlobalBuffer((__gm__ float *)(wsBase + kWsSqkOff0));
        wsSqkBatchGm_[1].SetGlobalBuffer((__gm__ float *)(wsBase + kWsSqkOff1));
        wsDFlushBatchGm_.SetGlobalBuffer((__gm__ bfloat16_t *)(wsBase + kWsDFlushOff));
        wsKFlushBatchGm_.SetGlobalBuffer((__gm__ bfloat16_t *)(wsBase + kWsKFlushOff));
        wsDeltaHBatchGm_.SetGlobalBuffer((__gm__ float *)(wsBase + kWsDeltaHOff));

        if ASCEND_IS_AIC {
            pipe_->InitBuffer(bufL1A_, 2U * kL1ASlotElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(bufL1B_, 2U * kL1BSlotElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(bufL0A_, 2U * kL0ASlotElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(bufL0B_, 2U * kL0BSlotElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(bufL0C_, 2U * kL0CSlotElems * sizeof(float));

            l1A_ = bufL1A_.Get<bfloat16_t>();
            l1B_ = bufL1B_.Get<bfloat16_t>();
            l0A_ = bufL0A_.Get<bfloat16_t>();
            l0B_ = bufL0B_.Get<bfloat16_t>();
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
        dCacheGm_.SetGlobalBuffer((__gm__ bfloat16_t *)dCache);
        kCacheGm_.SetGlobalBuffer((__gm__ bfloat16_t *)kCache);
        gCacheGm_.SetGlobalBuffer((__gm__ float *)gCache);

        attnOutGm_.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        stateRefGm_.SetGlobalBuffer((__gm__ bfloat16_t *)stateRef);
        dCacheRefGm_.SetGlobalBuffer((__gm__ bfloat16_t *)dCacheRef);
        kCacheRefGm_.SetGlobalBuffer((__gm__ bfloat16_t *)kCacheRef);
        gCacheRefGm_.SetGlobalBuffer((__gm__ float *)gCacheRef);

        const uint32_t totalBytes = LayoutAivBuffers(false);
        pipe_->InitBuffer(mainBuf_, totalBytes);
        LayoutAivBuffers(true);

        evMte2V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evMte2S_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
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
            evFlushDOut_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
            evFlushKOut_[s] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());
        }

        PreloadAivHeadParams();
    }

    __aicore__ inline void LoadBatchMetaAic(uint64_t batchStart, uint32_t batchLen, BatchMeta &meta)
    {
        meta.validCnt = 0U;
        meta.flushTotal = 0U;
        for (uint32_t idx = 0U; idx < batchLen; ++idx) {
            const uint64_t workIdx = batchStart + idx;
            const uint64_t iN = workIdx / HV_;
            const uint32_t iHv = static_cast<uint32_t>(workIdx % HV_);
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
            const uint64_t iN = workIdx / HV_;
            const uint32_t iHv = static_cast<uint32_t>(workIdx % HV_);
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

                if (curMeta.flushTotal == 0U) {
                    if (b + 1ULL < numBatches) {
                        const uint32_t nxtSlot = static_cast<uint32_t>((b + 1ULL) & 1ULL);
                        const uint64_t nbStart = startIdx + (b + 1ULL) * kCubeBatch;
                        const uint64_t nRemB = endIdx - nbStart;
                        const uint32_t nbLen = (nRemB < kCubeBatch) ? static_cast<uint32_t>(nRemB) : kCubeBatch;
                        LoadBatchMetaAic(nbStart, nbLen, metaBuf[nxtSlot]);
                        metaReady[nxtSlot] = true;
                        if (metaBuf[nxtSlot].validCnt > 0U) {
                            const uint16_t nQkFlag = nxtSlot ? 0x6U : 0x2U;
                            const uint16_t nSqkFlag = nxtSlot ? 0x7U : 0x3U;
                            CrossCoreWaitFlag(nQkFlag);
                            RunCube1Batch(nxtSlot, metaBuf[nxtSlot].validCnt, metaBuf[nxtSlot].stateIdxArr,
                                          metaBuf[nxtSlot].iHvArr);
                            CrossCoreSetFlag<0x2, PIPE_FIX>(nSqkFlag);
                            cube1Launched = true;
                        } else {
                            cube1Launched = false;
                        }
                    } else {
                        cube1Launched = false;
                    }
                } else {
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
                if (b + 1ULL < numBatches) {
                    const uint32_t nxtSlot = static_cast<uint32_t>((b + 1ULL) & 1ULL);
                    const uint64_t nbStart = startIdx + (b + 1ULL) * kCubeBatch;
                    const uint64_t nRemB = endIdx - nbStart;
                    const uint32_t nbLen = (nRemB < kCubeBatch) ? static_cast<uint32_t>(nRemB) : kCubeBatch;
                    const uint32_t ngOff =
                        EnsureGates(startIdx, endIdx, nbStart, cachedGateChunk, betaArr, gCurArr, alphaArr);
                    LoadBatchMetaAiv(nbStart, nbLen, &betaArr[ngOff], &gCurArr[ngOff], &alphaArr[ngOff],
                                     metaBuf[nxtSlot]);
                    metaReady[nxtSlot] = true;
                    if (metaBuf[nxtSlot].validCnt > 0U) {
                        PrepareStage1Aiv(nxtSlot, metaBuf[nxtSlot]);
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(nxtSlot ? 0x6U : 0x2U);
                        cube1Launched = true;
                    } else {
                        cube1Launched = false;
                    }
                } else {
                    cube1Launched = false;
                }
                RunStage3Pass3A(curSlot, curMeta);
                RunStage3Pass3B(curSlot, curMeta);
            } else {
                cube1Launched = false;
                RunStage3Pass3A(curSlot, curMeta);
                RunStage3Pass3B(curSlot, curMeta);
                RunStage4Aiv(curSlot, curMeta);
            }
        }
    }

private:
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
            SetFlag<HardEvent::M_MTE1>(evMMte1_[s]);
            SetFlag<HardEvent::FIX_M>(evFixM_[s]);
        }

        const uint32_t qkSlotStride = 2U * kAligned16_;
        const uint32_t sqkSlotStride = 2U * alignV_;
        const uint16_t bRepeats = static_cast<uint16_t>((alignV_ / 16U) * (kAligned16_ / 16U));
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

        LoadData3DParamsV2<bfloat16_t> aLoad3d;
        aLoad3d.l1H = 1U;
        aLoad3d.l1W = 16U;
        aLoad3d.padList[0] = 0U;
        aLoad3d.padList[1] = 0U;
        aLoad3d.padList[2] = 0U;
        aLoad3d.padList[3] = 255U;
        aLoad3d.mExtension = 16U;
        aLoad3d.kExtension = static_cast<uint16_t>(kAligned16_);
        aLoad3d.mStartPt = 0U;
        aLoad3d.kStartPt = 0U;
        aLoad3d.strideW = 1U;
        aLoad3d.strideH = 1U;
        aLoad3d.filterW = 1U;
        aLoad3d.filterSizeW = 0U;
        aLoad3d.filterH = 1U;
        aLoad3d.filterSizeH = 0U;
        aLoad3d.dilationFilterW = 1U;
        aLoad3d.dilationFilterH = 1U;
        aLoad3d.enTranspose = 0U;
        aLoad3d.fMatrixCtrl = 0U;
        aLoad3d.channelSize = static_cast<uint16_t>(kAligned16_);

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
            const LocalTensor<bfloat16_t> l1ASlot = l1A_[pp * kL1ASlotElems];
            const LocalTensor<bfloat16_t> l1BSlot = l1B_[pp * kL1BSlotElems];
            const LocalTensor<bfloat16_t> l0ASlot = l0A_[pp * kL0ASlotElems];
            const LocalTensor<bfloat16_t> l0BSlot = l0B_[pp * kL0BSlotElems];
            const LocalTensor<float> l0CSlot = l0C_[pp * kL0CSlotElems];
            const uint64_t stOff =
                stateIdxArr[p] * stateSlotStride_ + static_cast<uint64_t>(iHvArr[p]) * realV_ * realK_;

            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[pp]);
            DataCopy(l1ASlot, wsQkBatchGm_[wsSlot][p * qkSlotStride], aNd2Nz);
            DataCopy(l1BSlot, initStateGm_[stOff], bNd2Nz);
            SetFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);

            WaitFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[pp]);
            LoadData<bfloat16_t, LOAD3DV2_CONFIG>(l0ASlot, l1ASlot, aLoad3d);
            LoadData(l0BSlot, l1BSlot, bLoad2d);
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
            Fixpipe(wsSqkBatchGm_[wsSlot][p * sqkSlotStride], l0CSlot, fixParams);
            SetFlag<HardEvent::FIX_M>(evFixM_[pp]);
        }

        for (uint32_t s = 0U; s < 2U; ++s) {
            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[s]);
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[s]);
            WaitFlag<HardEvent::FIX_M>(evFixM_[s]);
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
        const uint32_t mnTiles = (alignV_ / 16U) * (kAligned16_ / 16U);

        for (uint32_t f = 0U; f < fCnt; ++f) {
            const uint32_t pp = f & 1U;
            const uint32_t kPad = kPadArr[f];
            const LocalTensor<bfloat16_t> l1ASlot = l1A_[pp * kL1ASlotElems];
            const LocalTensor<bfloat16_t> l1BSlot = l1B_[pp * kL1BSlotElems];
            const LocalTensor<bfloat16_t> l0ASlot = l0A_[pp * kL0ASlotElems];
            const LocalTensor<bfloat16_t> l0BSlot = l0B_[pp * kL0BSlotElems];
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

            LoadData2DParams aLoad2d;
            aLoad2d.startIndex = 0U;
            aLoad2d.repeatTimes = static_cast<uint16_t>((alignV_ / 16U) * (kPad / 16U));
            aLoad2d.srcStride = 1U;
            aLoad2d.dstGap = 0U;
            aLoad2d.ifTranspose = true;

            LoadData3DParamsV2<bfloat16_t> bLoad3d;
            bLoad3d.l1H = static_cast<uint16_t>(kPad / 16U);
            bLoad3d.l1W = 16U;
            bLoad3d.padList[0] = 0U;
            bLoad3d.padList[1] = 0U;
            bLoad3d.padList[2] = 0U;
            bLoad3d.padList[3] = 255U;
            bLoad3d.mExtension = static_cast<uint16_t>(kPad);
            bLoad3d.kExtension = static_cast<uint16_t>(kAligned16_);
            bLoad3d.mStartPt = 0U;
            bLoad3d.kStartPt = 0U;
            bLoad3d.strideW = 1U;
            bLoad3d.strideH = 1U;
            bLoad3d.filterW = 1U;
            bLoad3d.filterSizeW = 0U;
            bLoad3d.filterH = 1U;
            bLoad3d.filterSizeH = 0U;
            bLoad3d.dilationFilterW = 1U;
            bLoad3d.dilationFilterH = 1U;
            bLoad3d.enTranspose = 1U;
            bLoad3d.fMatrixCtrl = 0U;
            bLoad3d.channelSize = static_cast<uint16_t>(kAligned16_);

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
            fixParams.unitFlag = 0U;
            fixParams.ndNum = 1U;

            WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2_[pp]);
            DataCopy(l1ASlot, wsDFlushBatchGm_[f * dSlotStride], aNd2Nz);
            DataCopy(l1BSlot, wsKFlushBatchGm_[f * kSlotStride], bNd2Nz);
            SetFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);

            WaitFlag<HardEvent::MTE2_MTE1>(evMte2Mte1_[pp]);
            WaitFlag<HardEvent::M_MTE1>(evMMte1_[pp]);
            LoadData(l0ASlot, l1ASlot, aLoad2d);
            LoadData<bfloat16_t, LOAD3DV2_CONFIG>(l0BSlot, l1BSlot, bLoad3d);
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
        BindTensor(kHistInLocal_[0], alignL_ * alignK_, off, bind);
        BindTensor(dHistInLocal_[0], alignL_ * curAlignV_, off, bind);

        BindTensor(kHistUb_, alignL_ * alignK_, off, bind);
        BindTensor(dHistUb_, alignL_ * curAlignV_, off, bind);
        BindTensor(vBatchUb_, kCubeBatch * curAlignV_, off, bind);
        BindTensor(dqBatchUb_, kCubeBatch * curAlignV_, off, bind);
        BindTensor(dkBatchUb_, kCubeBatch * curAlignV_, off, bind);
        BindTensor(dCurBatchUb_, kCubeBatch * curAlignV_, off, bind);

        // Shared phase scratch: Phase B (stateRef updates) vs Phase A (Stage 1/2/3A/4A)
        const uint32_t sharedStart = off;
        uint32_t phaseBOff = sharedStart;
        BindTensor(stateInBf16_, curAlignV_ * alignK_, phaseBOff, bind);
        BindTensor(stateOutBf16_, curAlignV_ * alignK_, phaseBOff, bind);
        BindTensor(stateInUb_, curAlignV_ * alignK_, phaseBOff, bind);

        uint32_t phaseAOff = sharedStart;
        BindTensor(kHistInLocal_[1], alignL_ * alignK_, phaseAOff, bind);
        BindTensor(dHistInLocal_[1], alignL_ * curAlignV_, phaseAOff, bind);
        const uint32_t maxFlushKPad = AlignUpU32(maxCacheLen_ + 1U, 16U);
        BindTensor(dFlushOutBf16_[0], maxFlushKPad * curAlignV_, phaseAOff, bind);
        BindTensor(dFlushOutBf16_[1], maxFlushKPad * curAlignV_, phaseAOff, bind);
        BindTensor(vBatchInLocal_, kCubeBatch * curAlignV_, phaseAOff, bind);
        BindTensor(sqkBatchUb_, kCubeBatch * 2U * curAlignV_, phaseAOff, bind);
        BindTensor(attnOutBatch_, kCubeBatch * curAlignV_, phaseAOff, bind);
        BindTensor(dCurOutBatch_, kCubeBatch * curAlignV_, phaseAOff, bind);
        BindTensor(gOutBatch_, kCubeBatch * 8U, phaseAOff, bind);
        off = (phaseBOff > phaseAOff) ? phaseBOff : phaseAOff;

        // Remaining permanent small scratch
        BindTensor(zeroKFlushLocal_, 16U * alignK_, off, bind);
        BindTensor(qInLocal_, alignK_, off, bind);
        BindTensor(kInLocal_, alignK_, off, bind);
        BindTensor(zeroOutLocal_, curAlignV_, off, bind);

        BindTensor(qUb_, alignK_, off, bind);
        BindTensor(kUb_, alignK_, off, bind);
        BindTensor(qScaledUb_, alignK_, off, bind);

        BindTensor(gHistUb_[0], alignL_ + 16U, off, bind);
        BindTensor(gHistUb_[1], alignL_ + 16U, off, bind);
        BindTensor(wAllUb_, alignL_ + 16U, off, bind);
        BindTensor(wEffUb_, alignL_ + 16U, off, bind);
        BindTensor(rawKqUb_, alignL_ + 16U, off, bind);
        BindTensor(rawKkUb_, alignL_ + 16U, off, bind);
        BindTensor(coefQUb_, alignL_ + 16U, off, bind);
        BindTensor(coefKUb_, alignL_ + 16U, off, bind);

        BindTensor(tmpVecUb_, alignK_, off, bind);
        BindTensor(tmpSumUb_, 32U, off, bind);
        BindTensor(sqUb_, curAlignV_, off, bind);
        BindTensor(skUb_, curAlignV_, off, bind);
        for (uint32_t acc = 0U; acc < 4U; ++acc) {
            BindTensor(dqAcc_[acc], curAlignV_, off, bind);
            BindTensor(dkAcc_[acc], curAlignV_, off, bind);
        }
        BindTensor(dCurUb_, curAlignV_, off, bind);
        BindTensor(tmpRowUb_, curAlignV_, off, bind);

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
        Cast(zeroKFlushLocal_, stateInUb_, RoundMode::CAST_RINT, 16U * alignK_);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
    }

    __aicore__ inline void ComputeBatchGates(uint64_t chunkStart, uint32_t chunkLen, float *betaArr, float *gCurArr,
                                             float *alphaArr)
    {
        const uint32_t chunkAlign = AlignUpU32(chunkLen, 16U);
        DataCopyParams abParams{1U, static_cast<uint16_t>(chunkLen * sizeof(bfloat16_t)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(aValLocal_, aGm_[chunkStart], abParams, padEmpty);
        DataCopyPad(bValLocal_, bGm_[chunkStart], abParams, padEmpty);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);

        for (uint32_t k = 0U; k < chunkLen; ++k) {
            const uint32_t iHv = static_cast<uint32_t>((chunkStart + k) % HV_);
            dtTmpUb_.SetValue(k, dtBiasUb_.GetValue(iHv));
            negATmpUb_.SetValue(k, negExpAUb_.GetValue(iHv));
        }
        SetFlag<HardEvent::S_V>(evSV_);

        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Cast(aValUb_, aValLocal_, RoundMode::CAST_NONE, chunkAlign);
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);
        PipeBarrier<PIPE_V>();

        Sigmoid<float, false>(bValUb_, bValUb_, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValLocal_, bValUb_, RoundMode::CAST_RINT, chunkAlign);
        PipeBarrier<PIPE_V>();
        Cast(bValUb_, bValLocal_, RoundMode::CAST_NONE, chunkAlign);

        WaitFlag<HardEvent::S_V>(evSV_);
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
                                     const LocalTensor<float> &vec, uint32_t rows)
    {
        const uint8_t rowStride = static_cast<uint8_t>(alignK_ / kFp32PerBlock);
        SetMaskNorm();
        ResetMask();
        for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
            Mul<float, false>(broadTmpInUb_[kOff], mat[kOff], vec[kOff], MASK_PLACEHOLDER,
                              static_cast<uint8_t>(rows), {1U, 1U, 1U, rowStride, rowStride, 0U});
        }
        PipeBarrier<PIPE_V>();
        ReduceSumRowsReuseSource(dstVec, broadTmpInUb_, rows, alignK_);
    }

    __aicore__ inline void EnsureKeyHeadOnly(uint64_t iN, uint32_t iH, uint32_t wsSlot, uint32_t slotP)
    {
        if (cachedN_ == iN && cachedH_ == iH) {
            Cast(qBatchOutLocal_[wsSlot][slotP * alignK_], qUb_, RoundMode::CAST_RINT, alignK_);
            Cast(kBatchOutLocal_[wsSlot][slotP * alignK_], kUb_, RoundMode::CAST_RINT, alignK_);
            PipeBarrier<PIPE_V>();
            return;
        }

        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        const uint64_t tokBase = iN * tokenStrideElems_;
        const uint64_t qOff = tokBase + static_cast<uint64_t>(iH) * realK_;
        const uint64_t kOff = tokBase + static_cast<uint64_t>(H_ + iH) * realK_;
        DataCopyExtParams qkParams{1U, static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> qkPad{kPad > 0U, 0U, kPad, static_cast<bfloat16_t>(0)};
        DataCopyPad(qInLocal_, mixQkvGm_[qOff], qkParams, qkPad);
        DataCopyPad(kInLocal_, mixQkvGm_[kOff], qkParams, qkPad);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        Cast(qUb_, qInLocal_, RoundMode::CAST_NONE, alignK_);
        Cast(kUb_, kInLocal_, RoundMode::CAST_NONE, alignK_);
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

        Cast(qBatchOutLocal_[wsSlot][slotP * alignK_], qUb_, RoundMode::CAST_RINT, alignK_);
        Cast(kBatchOutLocal_[wsSlot][slotP * alignK_], kUb_, RoundMode::CAST_RINT, alignK_);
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
    }

    __aicore__ inline void PrepareStage1Aiv(uint32_t wsSlot, BatchMeta &meta)
    {
        cachedN_ = UINT64_MAX;
        cachedH_ = UINT32_MAX;
        if (subIdx_ == 0U || curSingleV_ > 0U) {
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                EnsureKeyHeadOnly(meta.iNArr[p], meta.iHArr[p], wsSlot, p);
                meta.curKqSlotArr[p] = curKq_;
            }
        }
        if (subIdx_ == 0U) {
            const uint32_t qkSlotStride = 2U * kAligned16_;
            SetFlag<HardEvent::V_MTE3>(evVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evVMte3_);
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                DataCopyPad(wsQkBatchGm_[wsSlot][p * qkSlotStride], qBatchOutLocal_[wsSlot][p * alignK_],
                            {1U, static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
                DataCopyPad(wsQkBatchGm_[wsSlot][p * qkSlotStride + kAligned16_],
                            kBatchOutLocal_[wsSlot][p * alignK_],
                            {1U, static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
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
        if (needHist) {
            const uint64_t kHistOff = (stateIdx * H_ + iH) * maxCacheLen_ * realK_;
            DataCopyExtParams kHistParams{static_cast<uint16_t>(wpU),
                                          static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> kHistPad{kPad > 0U, 0U, kPad, static_cast<bfloat16_t>(0)};
            DataCopyPad(kHistInLocal_[buf], kCacheGm_[kHistOff], kHistParams, kHistPad);
        }
        const uint64_t dOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ * realV_) + vStart_;
        DataCopyExtParams dParams{static_cast<uint16_t>(wpU),
                                  static_cast<uint32_t>(curSingleV_ * sizeof(bfloat16_t)), dSrcStride, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> dPad{vPad > 0U, 0U, vPad, static_cast<bfloat16_t>(0)};
        DataCopyPad(dHistInLocal_[buf], dCacheGm_[dOff], dParams, dPad);

        const uint64_t gHistOff = (stateIdx * HV_ + iHv) * maxCacheLen_;
        DataCopyParams gParams{1U, static_cast<uint16_t>(wpU * sizeof(float)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(gHistUb_[buf], gCacheGm_[gHistOff], gParams, padEmpty);

        SetFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
        SetFlag<HardEvent::MTE2_S>(evGReady_[buf]);
    }

    __aicore__ inline void RunStage2Aiv(uint32_t wsSlot, BatchMeta &meta)
    {
        if (curSingleV_ == 0U) {
            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                meta.totalDecaySlotArr[p] = 1.0f;
            }
            return;
        }

        const uint8_t vPad = static_cast<uint8_t>(curAlignV_ - curSingleV_);
        DataCopyExtParams vParams{1U, static_cast<uint32_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> vPadExt{vPad > 0U, 0U, vPad, static_cast<bfloat16_t>(0)};
        for (uint32_t p = 0U; p < meta.validCnt; ++p) {
            const uint64_t vOff = meta.iNArr[p] * tokenStrideElems_ + 2ULL * H_ * realK_ +
                                  static_cast<uint64_t>(meta.iHvArr[p]) * realV_ + vStart_;
            DataCopyPad(vBatchInLocal_[p * curAlignV_], mixQkvGm_[vOff], vParams, vPadExt);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Cast(vBatchUb_, vBatchInLocal_, RoundMode::CAST_NONE, meta.validCnt * curAlignV_);
        PipeBarrier<PIPE_V>();

        uint32_t histSlots[kCubeBatch];
        bool needHistArr[kCubeBatch];
        uint32_t histCnt = 0U;
        uint64_t prevHistN = UINT64_MAX;
        uint32_t prevHistH = UINT32_MAX;
        for (uint32_t p = 0U; p < meta.validCnt; ++p) {
            if (meta.wpUArr[p] == 0U) {
                meta.totalDecaySlotArr[p] = 1.0f;
                continue;
            }
            needHistArr[histCnt] = !(meta.iNArr[p] == prevHistN && meta.iHArr[p] == prevHistH);
            prevHistN = meta.iNArr[p];
            prevHistH = meta.iHArr[p];
            histSlots[histCnt++] = p;
        }
        if (histCnt == 0U) {
            return;
        }

        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        const uint32_t dSrcStride = (realV_ - curSingleV_) * static_cast<uint32_t>(sizeof(bfloat16_t));

        IssueStage2HistLoad(0U, meta, histSlots[0], needHistArr[0], kPad, vPad, dSrcStride);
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

            WaitFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
            if (needHistArr[h]) {
                Cast(kHistUb_, kHistInLocal_[buf], RoundMode::CAST_NONE, wpU * alignK_);
                Cast(qUb_, qBatchOutLocal_[wsSlot][p * alignK_], RoundMode::CAST_NONE, alignK_);
                Cast(kUb_, kBatchOutLocal_[wsSlot][p * alignK_], RoundMode::CAST_NONE, alignK_);
                PipeBarrier<PIPE_V>();
                Muls<float>(qScaledUb_, qUb_, scale_, alignK_);
                PipeBarrier<PIPE_V>();
                RowMatVec(rawKqUb_, kHistUb_, qScaledUb_, wpU);
                RowMatVec(rawKkUb_, kHistUb_, kUb_, wpU);
            }
            Cast(dHistUb_, dHistInLocal_[buf], RoundMode::CAST_NONE, wpU * curAlignV_);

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
            if (h + 2U < histCnt) {
                SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
            }
            PipeBarrier<PIPE_V>();
            Muls<float>(wEffUb_, wAllUb_, meta.alphaSlotArr[p], expCount);
            PipeBarrier<PIPE_V>();
            Mul<float>(coefQUb_, wEffUb_, rawKqUb_, wpU);
            Mul<float>(coefKUb_, wEffUb_, rawKkUb_, wpU);
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);

            meta.totalDecaySlotArr[p] = wAllUb_.GetValue(wpU);
            float coefQArr[kMaxCacheLen];
            float coefKArr[kMaxCacheLen];
            for (uint32_t j = 0U; j < wpU; ++j) {
                coefQArr[j] = coefQUb_.GetValue(j);
                coefKArr[j] = coefKUb_.GetValue(j);
            }

            const uint32_t activeAccs = (wpU < 4U) ? wpU : 4U;
            for (uint32_t acc = 0U; acc < activeAccs; ++acc) {
                Duplicate<float>(dqAcc_[acc], 0.0f, curSingleV_);
                Duplicate<float>(dkAcc_[acc], 0.0f, curSingleV_);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t jBase = 0U; jBase < wpU; jBase += 4U) {
                const uint32_t jEnd = (jBase + 4U < wpU) ? (jBase + 4U) : wpU;
                for (uint32_t j = jBase; j < jEnd; ++j) {
                    const uint32_t acc = j - jBase;
                    const uint32_t dRowOff = j * curAlignV_;
                    Axpy<float, float>(dqAcc_[acc], dHistUb_[dRowOff], coefQArr[j], curSingleV_);
                    Axpy<float, float>(dkAcc_[acc], dHistUb_[dRowOff], coefKArr[j], curSingleV_);
                }
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t acc = 1U; acc < activeAccs; ++acc) {
                Add<float>(dqAcc_[0], dqAcc_[0], dqAcc_[acc], curSingleV_);
                Add<float>(dkAcc_[0], dkAcc_[0], dkAcc_[acc], curSingleV_);
                PipeBarrier<PIPE_V>();
            }
            Adds<float>(dqBatchUb_[p * curAlignV_], dqAcc_[0], 0.0f, curSingleV_);
            Adds<float>(dkBatchUb_[p * curAlignV_], dkAcc_[0], 0.0f, curSingleV_);
            PipeBarrier<PIPE_V>();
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

            for (uint32_t p = 0U; p < meta.validCnt; ++p) {
                const uint32_t sqkOff = p * 2U * curAlignV_;
                const float h0Decay = meta.totalDecaySlotArr[p] * meta.alphaSlotArr[p];
                Muls<float>(sqUb_, sqkBatchUb_[sqkOff], scale_ * h0Decay, curSingleV_);
                Muls<float>(skUb_, sqkBatchUb_[sqkOff + curAlignV_], h0Decay, curSingleV_);
                PipeBarrier<PIPE_V>();
                if (meta.wpUArr[p] > 0U) {
                    Add<float>(sqUb_, sqUb_, dqBatchUb_[p * curAlignV_], curSingleV_);
                    Add<float>(skUb_, skUb_, dkBatchUb_[p * curAlignV_], curSingleV_);
                    PipeBarrier<PIPE_V>();
                }
                Sub<float>(dCurUb_, vBatchUb_[p * curAlignV_], skUb_, curSingleV_);
                PipeBarrier<PIPE_V>();
                Muls<float>(dCurUb_, dCurUb_, meta.betaSlotArr[p], curSingleV_);
                PipeBarrier<PIPE_V>();
                Axpy<float, float>(sqUb_, dCurUb_, meta.curKqSlotArr[p], curSingleV_);
                PipeBarrier<PIPE_V>();

                Adds<float>(dCurBatchUb_[p * curAlignV_], dCurUb_, 0.0f, curSingleV_);
                Cast(attnOutBatch_[p * curAlignV_], sqUb_, RoundMode::CAST_RINT, curSingleV_);
                if (!meta.isFlushArr[p]) {
                    Cast(dCurOutBatch_[p * curAlignV_], dCurUb_, RoundMode::CAST_RINT, curSingleV_);
                }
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
                    DataCopyPad(dCacheRefGm_[dDstOff], dCurOutBatch_[p * curAlignV_],
                                {1U, static_cast<uint16_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, 0U});
                }
            }
            if (subIdx_ == 0U && writeRing) {
                const uint64_t gDstOff = (stateIdx * HV_ + iHv) * maxCacheLen_ + wpU;
                DataCopyPad(gCacheRefGm_[gDstOff], gOutBatch_[p * 8U],
                            {1U, static_cast<uint16_t>(sizeof(float)), 0U, 0U});
                if ((iHv % G_) == 0U) {
                    const uint64_t kDstOff = ((stateIdx * H_ + iH) * maxCacheLen_ + wpU) * realK_;
                    DataCopyPad(kCacheRefGm_[kDstOff], kBatchOutLocal_[wsSlot][p * alignK_],
                                {1U, static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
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
                                       static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> stPad{kPad > 0U, 0U, kPad, static_cast<bfloat16_t>(0)};
            DataCopyPad(stateInBf16_, initStateGm_[stOff], stParams, stPad);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);

            Cast(stateInUb_, stateInBf16_, RoundMode::CAST_NONE, curSingleV_ * alignK_);
            Cast(kUb_, kBatchOutLocal_[wsSlot][p * alignK_], RoundMode::CAST_NONE, alignK_);
            PipeBarrier<PIPE_V>();
            Muls<float>(stateInUb_, stateInUb_, meta.alphaSlotArr[p], curSingleV_ * alignK_);
            Brcb(broadTmpInUb_, dCurBatchUb_[p * curAlignV_], curAlignV_ / kFp32PerBlock, {1U, 8U});
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            ResetMask();
            for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
                MulAddDst<float, float, false>(stateInUb_[kOff], broadTmpInUb_, kUb_[kOff], MASK_PLACEHOLDER,
                                               static_cast<uint8_t>(curSingleV_),
                                               {1U, 0U, 1U, stateRowStride, 1U, 0U});
            }
            PipeBarrier<PIPE_V>();
            Cast(stateOutBf16_, stateInUb_, RoundMode::CAST_RINT, curSingleV_ * alignK_);

            SetFlag<HardEvent::V_MTE3>(evVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evVMte3_);
            DataCopyPad(stateRefGm_[stOff], stateOutBf16_,
                        {static_cast<uint16_t>(curSingleV_),
                         static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
        }
    }

    __aicore__ inline void RunStage4Aiv(uint32_t wsSlot, const BatchMeta &meta)
    {
        const uint32_t dSlotStride = kMaxFlushKPad * alignV_;
        const uint32_t kSlotStride = kMaxFlushKPad * kAligned16_;
        const uint32_t outSlotStride = alignV_ * kAligned16_;
        const uint8_t vPad = static_cast<uint8_t>(curAlignV_ - curSingleV_);
        const uint8_t kPadBytes = static_cast<uint8_t>(kAligned16_ - realK_);
        const uint32_t dSrcStride = (realV_ - curSingleV_) * static_cast<uint32_t>(sizeof(bfloat16_t));

        for (uint32_t fBase = 0U; fBase < meta.flushTotal; fBase += kFlushBatch) {
            const uint32_t fCnt =
                (fBase + kFlushBatch < meta.flushTotal) ? kFlushBatch : (meta.flushTotal - fBase);
            float fTotalDecay[kFlushBatch];

            // Loop 1: pipelined double-buffered preparation of wsDFlushBatchGm_ & wsKFlushBatchGm_
            for (uint32_t f = 0U; f < fCnt; ++f) {
                const uint32_t buf = f & 1U;
                const uint32_t p = meta.flushSlotIdx[fBase + f];
                const uint32_t iHv = meta.iHvArr[p];
                const uint32_t iH = meta.iHArr[p];
                const uint64_t stateIdx = meta.stateIdxArr[p];
                const uint32_t wpU = meta.wpUArr[p];
                const uint32_t kPad = AlignUpU32(wpU + 1U, 16U);

                if (f >= 2U) {
                    if (curSingleV_ > 0U) {
                        WaitFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                    if (subIdx_ == 0U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(evFlushKOut_[buf]);
                    }
                }

                if (curSingleV_ > 0U) {
                    const uint64_t dOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ * realV_) + vStart_;
                    DataCopyExtParams dParams{static_cast<uint16_t>(wpU),
                                              static_cast<uint32_t>(curSingleV_ * sizeof(bfloat16_t)), dSrcStride, 0U,
                                              0U};
                    DataCopyPadExtParams<bfloat16_t> dPad{vPad > 0U, 0U, vPad, static_cast<bfloat16_t>(0)};
                    DataCopyPad(dHistInLocal_[buf], dCacheGm_[dOff], dParams, dPad);

                    const uint64_t gHistOff = (stateIdx * HV_ + iHv) * maxCacheLen_;
                    DataCopyParams gParams{1U, static_cast<uint16_t>(wpU * sizeof(float)), 0U, 0U};
                    DataCopyPadParams padEmpty;
                    DataCopyPad(gHistUb_[buf], gCacheGm_[gHistOff], gParams, padEmpty);
                    SetFlag<HardEvent::MTE2_S>(evGReady_[buf]);
                }
                if (subIdx_ == 0U) {
                    const uint64_t kHistOff = (stateIdx * H_ + iH) * maxCacheLen_ * realK_;
                    DataCopyExtParams kHistParams{static_cast<uint16_t>(wpU),
                                                  static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
                    DataCopyPadExtParams<bfloat16_t> kHistPad{kPadBytes > 0U, 0U, kPadBytes, static_cast<bfloat16_t>(0)};
                    DataCopyPad(kHistInLocal_[buf], kCacheGm_[kHistOff], kHistParams, kHistPad);
                }
                SetFlag<HardEvent::MTE2_V>(evTileReady_[buf]);
                WaitFlag<HardEvent::MTE2_V>(evTileReady_[buf]);

                if (curSingleV_ > 0U) {
                    Cast(dHistUb_, dHistInLocal_[buf], RoundMode::CAST_NONE, wpU * curAlignV_);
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
                    if (f + 2U < fCnt) {
                        SetFlag<HardEvent::V_MTE2>(evTileDone_[buf]);
                    }
                    PipeBarrier<PIPE_V>();
                    Muls<float>(wEffUb_, wAllUb_, meta.alphaSlotArr[p], expCount);
                    SetFlag<HardEvent::V_S>(evVS_);
                    WaitFlag<HardEvent::V_S>(evVS_);

                    fTotalDecay[f] = wAllUb_.GetValue(wpU);
                    if (f >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
                    }
                    for (uint32_t j = 0U; j < wpU; ++j) {
                        const float wJ = wEffUb_.GetValue(j);
                        Muls<float>(dHistUb_[j * curAlignV_], dHistUb_[j * curAlignV_], wJ, curAlignV_);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(dFlushOutBf16_[buf], dHistUb_, RoundMode::CAST_RINT, wpU * curAlignV_);
                    Cast(dFlushOutBf16_[buf][wpU * curAlignV_], dCurBatchUb_[p * curAlignV_], RoundMode::CAST_RINT,
                         curAlignV_);
                    Duplicate<float>(tmpRowUb_, 0.0f, curAlignV_);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t j = wpU + 1U; j < kPad; ++j) {
                        Cast(dFlushOutBf16_[buf][j * curAlignV_], tmpRowUb_, RoundMode::CAST_RINT, curAlignV_);
                    }
                }

                SetFlag<HardEvent::V_MTE3>(evVMte3_);
                WaitFlag<HardEvent::V_MTE3>(evVMte3_);

                if (curSingleV_ > 0U) {
                    const uint64_t wsDOff = f * dSlotStride + vStart_;
                    if (curAlignV_ == curSingleV_) {
                        const uint32_t dDstStride = (alignV_ - curSingleV_) * static_cast<uint32_t>(sizeof(bfloat16_t));
                        DataCopyPad(wsDFlushBatchGm_[wsDOff], dFlushOutBf16_[buf],
                                    {static_cast<uint16_t>(kPad),
                                     static_cast<uint32_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, dDstStride, 0U});
                    } else {
                        for (uint32_t j = 0U; j < kPad; ++j) {
                            DataCopyPad(wsDFlushBatchGm_[f * dSlotStride + j * alignV_ + vStart_],
                                        dFlushOutBf16_[buf][j * curAlignV_],
                                        {1U, static_cast<uint16_t>(curSingleV_ * sizeof(bfloat16_t)), 0U, 0U});
                        }
                    }
                    if (f + 2U < fCnt) {
                        SetFlag<HardEvent::MTE3_V>(evFlushDOut_[buf]);
                    }
                }

                if (subIdx_ == 0U) {
                    const uint64_t wsKOff = f * kSlotStride;
                    if (kAligned16_ == realK_) {
                        DataCopyPad(wsKFlushBatchGm_[wsKOff], kHistInLocal_[buf],
                                    {1U, static_cast<uint16_t>(wpU * realK_ * sizeof(bfloat16_t)), 0U, 0U});
                    } else {
                        for (uint32_t j = 0U; j < wpU; ++j) {
                            DataCopyPad(wsKFlushBatchGm_[wsKOff + j * kAligned16_],
                                        kHistInLocal_[buf][j * kAligned16_],
                                        {1U, static_cast<uint16_t>(kAligned16_ * sizeof(bfloat16_t)), 0U, 0U});
                        }
                    }
                    DataCopyPad(wsKFlushBatchGm_[wsKOff + wpU * kAligned16_], kBatchOutLocal_[wsSlot][p * alignK_],
                                {1U, static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
                    const uint32_t tailZeros = kPad - (wpU + 1U);
                    if (tailZeros > 0U) {
                        DataCopyPad(wsKFlushBatchGm_[wsKOff + (wpU + 1U) * kAligned16_], zeroKFlushLocal_,
                                    {static_cast<uint16_t>(tailZeros),
                                     static_cast<uint16_t>(kAligned16_ * sizeof(bfloat16_t)), 0U, 0U});
                    }
                    if (f + 2U < fCnt) {
                        SetFlag<HardEvent::MTE3_MTE2>(evFlushKOut_[buf]);
                    }
                }
            }

            CrossCoreSetFlag<0x2, PIPE_MTE3>(0x4);
            CrossCoreWaitFlag(0x5);

            // Loop 2: overlapped read+math+writeback for stateRefGm_
            if (curSingleV_ > 0U) {
                for (uint32_t f = 0U; f < fCnt; ++f) {
                    const uint32_t p = meta.flushSlotIdx[fBase + f];
                    const uint32_t iHv = meta.iHvArr[p];
                    const uint64_t stateIdx = meta.stateIdxArr[p];
                    const uint64_t stOff =
                        stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart_) * realK_;
                    const uint8_t kPadState = static_cast<uint8_t>(alignK_ - realK_);

                    if (f > 0U) {
                        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
                    }
                    DataCopyExtParams stParams{static_cast<uint16_t>(curSingleV_),
                                               static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
                    DataCopyPadExtParams<bfloat16_t> stPad{kPadState > 0U, 0U, kPadState, static_cast<bfloat16_t>(0)};
                    DataCopyPad(stateInBf16_, initStateGm_[stOff], stParams, stPad);

                    const uint64_t dhOff = f * outSlotStride + vStart_ * kAligned16_;
                    const uint8_t kPadDh = static_cast<uint8_t>(alignK_ - kAligned16_);
                    DataCopyExtParams dhParams{static_cast<uint16_t>(curSingleV_),
                                               static_cast<uint32_t>(kAligned16_ * sizeof(float)), 0U, 0U, 0U};
                    DataCopyPadExtParams<float> dhPad{kPadDh > 0U, 0U, kPadDh, 0.0f};
                    DataCopyPad(broadTmpInUb_, wsDeltaHBatchGm_[dhOff], dhParams, dhPad);

                    SetFlag<HardEvent::MTE2_V>(evMte2V_);
                    WaitFlag<HardEvent::MTE2_V>(evMte2V_);

                    Cast(stateInUb_, stateInBf16_, RoundMode::CAST_NONE, curSingleV_ * alignK_);
                    PipeBarrier<PIPE_V>();
                    Muls<float>(stateInUb_, stateInUb_, fTotalDecay[f] * meta.alphaSlotArr[p], curSingleV_ * alignK_);
                    PipeBarrier<PIPE_V>();
                    Add<float>(stateInUb_, stateInUb_, broadTmpInUb_, curSingleV_ * alignK_);
                    if (f + 1U < fCnt) {
                        SetFlag<HardEvent::V_MTE2>(evVMte2_);
                    }
                    if (f > 0U) {
                        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(stateOutBf16_, stateInUb_, RoundMode::CAST_RINT, curSingleV_ * alignK_);

                    SetFlag<HardEvent::V_MTE3>(evVMte3_);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3_);
                    DataCopyPad(stateRefGm_[stOff], stateOutBf16_,
                                {static_cast<uint16_t>(curSingleV_),
                                 static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
                    SetFlag<HardEvent::MTE3_V>(evMte3V_);
                }
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
                WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2_);
            }
        }
    }

private:
    GlobalTensor<bfloat16_t> mixQkvGm_;
    GlobalTensor<bfloat16_t> aGm_;
    GlobalTensor<bfloat16_t> bGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<bfloat16_t> dtBiasBf16Gm_;
    GlobalTensor<float> dtBiasFp32Gm_;
    GlobalTensor<bfloat16_t> initStateGm_;
    GlobalTensor<bfloat16_t> dCacheGm_;
    GlobalTensor<bfloat16_t> kCacheGm_;
    GlobalTensor<float> gCacheGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<int32_t> writePosGm_;
    GlobalTensor<int32_t> forceFlushGm_;

    GlobalTensor<bfloat16_t> attnOutGm_;
    GlobalTensor<bfloat16_t> stateRefGm_;
    GlobalTensor<bfloat16_t> dCacheRefGm_;
    GlobalTensor<bfloat16_t> kCacheRefGm_;
    GlobalTensor<float> gCacheRefGm_;

    GlobalTensor<bfloat16_t> wsQkBatchGm_[2];
    GlobalTensor<float> wsSqkBatchGm_[2];
    GlobalTensor<bfloat16_t> wsDFlushBatchGm_;
    GlobalTensor<bfloat16_t> wsKFlushBatchGm_;
    GlobalTensor<float> wsDeltaHBatchGm_;

    TPipe *pipe_ = nullptr;

    // AIC buffers & events
    TBuf<TPosition::A1> bufL1A_;
    TBuf<TPosition::A1> bufL1B_;
    TBuf<TPosition::A2> bufL0A_;
    TBuf<TPosition::B2> bufL0B_;
    TBuf<TPosition::CO1> bufL0C_;
    LocalTensor<bfloat16_t> l1A_;
    LocalTensor<bfloat16_t> l1B_;
    LocalTensor<bfloat16_t> l0A_;
    LocalTensor<bfloat16_t> l0B_;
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
    LocalTensor<float> broadTmpInUb_;

    LocalTensor<float> kHistUb_;
    LocalTensor<bfloat16_t> kHistInLocal_[2];
    LocalTensor<float> dHistUb_;
    LocalTensor<bfloat16_t> dHistInLocal_[2];
    LocalTensor<bfloat16_t> dFlushOutBf16_[2];
    LocalTensor<bfloat16_t> zeroKFlushLocal_;

    LocalTensor<bfloat16_t> kBatchOutLocal_[2];
    LocalTensor<bfloat16_t> qBatchOutLocal_[2];
    LocalTensor<float> vBatchUb_;
    LocalTensor<float> dqBatchUb_;
    LocalTensor<float> dkBatchUb_;
    LocalTensor<float> dCurBatchUb_;

    LocalTensor<bfloat16_t> vBatchInLocal_;
    LocalTensor<float> sqkBatchUb_;
    LocalTensor<bfloat16_t> attnOutBatch_;
    LocalTensor<bfloat16_t> dCurOutBatch_;
    LocalTensor<float> gOutBatch_;

    LocalTensor<bfloat16_t> qInLocal_;
    LocalTensor<bfloat16_t> kInLocal_;
    LocalTensor<bfloat16_t> zeroOutLocal_;

    LocalTensor<float> qUb_;
    LocalTensor<float> kUb_;
    LocalTensor<float> qScaledUb_;

    LocalTensor<float> gHistUb_[2];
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
    LocalTensor<float> dqAcc_[4];
    LocalTensor<float> dkAcc_[4];
    LocalTensor<float> dCurUb_;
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
    event_t evMte2S_{};
    event_t evVS_{};
    event_t evSV_{};
    event_t evVMte3_{};
    event_t evMte3V_{};
    event_t evMte3Mte2_{};
    event_t evVMte2_{};
    event_t evTileReady_[2]{};
    event_t evGReady_[2]{};
    event_t evTileDone_[2]{};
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

    uint64_t cachedN_;
    uint32_t cachedH_;
    float curKq_;
};

}  // namespace gdn_replayssm_arch22_detail

