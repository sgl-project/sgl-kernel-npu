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
#include "regbase.h"

using namespace AscendC;

#pragma once

namespace gdn_replayssm_arch35_detail {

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
        const uint64_t groupIdx = workIdx / G_;
        const uint32_t g = static_cast<uint32_t>(workIdx % G_);
        const uint32_t iH = static_cast<uint32_t>(groupIdx / B_);
        iN = groupIdx % B_;
        iHv = iH * G_ + g;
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

        const uint32_t broadV = (vStep_ > alignL_) ? vStep_ : alignL_;
        BindTensor(broadTmpInUb_, broadV * alignK_, off, bind);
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

        BindTensor(tmpSumUb_, 32U, off, bind);
        BindTensor(sqUb_, vStep_, off, bind);
        BindTensor(skUb_, vStep_, off, bind);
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

        ReplaySsmArch35Regbase::GdnBatchGatesRegbase(aValUb_, bValUb_, dtTmpUb_, negATmpUb_, gVecUb_, softUb_,
                                                     chunkLen, kSoftplusThreshold);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        for (uint32_t k = 0U; k < chunkLen; ++k) {
            betaArr[k] = bValUb_.GetValue(k);
            gCurArr[k] = gVecUb_.GetValue(k);
            alphaArr[k] = softUb_.GetValue(k);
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

            ReplaySsmArch35Regbase::PrepareQkRegbase(qUb_, kUb_, qScaledUb_, tmpSumUb_, alignK_, scale_,
                                                     useQkL2Norm_, kL2NormEps);
            if constexpr (kRingIsBf16) {
                Cast(kOutLocal_, kUb_, RoundMode::CAST_RINT, alignK_);
            }
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            curKq_ = tmpSumUb_.GetValue(0U);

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
                ReplaySsmArch35Regbase::RowDotRegbase(rawKqUb_, kHistUb_, qScaledUb_, wpU, alignK_);
                ReplaySsmArch35Regbase::RowDotRegbase(rawKkUb_, kHistUb_, kUb_, wpU, alignK_);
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
        else if (wpU > 0U) {
            ReplaySsmArch35Regbase::ScaleKHistGdnRegbase(broadTmpInUb_, kHistUb_, wEffUb_, wpU, alignK_);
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
            LocalTensor<float> curDHistUb;
            if constexpr (kRingIsBf16) {
                if (wpU > 0U) {
                    Cast(dHistUb_, dHistInLocal_[buf], RoundMode::CAST_NONE, wpU * curAlignV);
                }
                curDHistUb = dHistUb_;
            } else {
                curDHistUb = dHistFloat_[buf];
            }

            if constexpr (kStateIsBf16) {
                if (alignK_ == 64U) {
                    Cast(stateInUb_, stateInBf16_[buf], RoundMode::CAST_NONE, curSingleV * alignK_);
                }
            }
            PipeBarrier<PIPE_V>();

            if (!isFlush) {
                if constexpr (kStateIsBf16) {
                    ReplaySsmArch35Regbase::FusedNonFlushTileRegbase<bfloat16_t>(
                        stateInBf16_[buf], stateInUb_, curDHistUb, qH0Ub_, kH0Ub_, vInUb_[vStart], skUb_, sqUb_,
                        dCurUb_, coefQUb_, coefKUb_, curSingleV, curAlignV, alignK_, wpU, betaVal, curKq_);
                } else {
                    ReplaySsmArch35Regbase::FusedNonFlushTileRegbase<float>(
                        stateFloat_[buf], stateFloat_[buf], curDHistUb, qH0Ub_, kH0Ub_, vInUb_[vStart], skUb_, sqUb_,
                        dCurUb_, coefQUb_, coefKUb_, curSingleV, curAlignV, alignK_, wpU, betaVal, curKq_);
                }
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
                if constexpr (kStateIsBf16) {
                    const uint32_t prevBuf = (t - 1U) & 1U;
                    if (t > 0U && outDonePending[prevBuf]) {
                        WaitFlag<HardEvent::MTE3_V>(evOutDone_[prevBuf]);
                        outDonePending[prevBuf] = false;
                    }
                    ReplaySsmArch35Regbase::FusedFlushTileRegbase<bfloat16_t, false>(
                        stateInBf16_[buf], stateOutBf16_, stateInUb_, curDHistUb, broadTmpInUb_, kUb_, qScaledUb_,
                        kUb_, vInUb_[vStart], attnUb_, curSingleV, curAlignV, alignK_, wpU, stateDecay, betaVal);
                    if (alignK_ == 64U) {
                        PipeBarrier<PIPE_V>();
                        Cast(stateOutBf16_, stateInUb_, RoundMode::CAST_RINT, curSingleV * alignK_);
                    }
                } else {
                    ReplaySsmArch35Regbase::FusedFlushTileRegbase<float, false>(
                        stateFloat_[buf], stateFloat_[buf], stateFloat_[buf], curDHistUb, broadTmpInUb_, kUb_,
                        qScaledUb_, kUb_, vInUb_[vStart], attnUb_, curSingleV, curAlignV, alignK_, wpU, stateDecay,
                        betaVal);
                }
                PipeBarrier<PIPE_V>();

                if (outDonePending[buf]) {
                    WaitFlag<HardEvent::MTE3_V>(evOutDone_[buf]);
                    outDonePending[buf] = false;
                }
                Cast(attnOutLocal_[buf], attnUb_, RoundMode::CAST_RINT, curSingleV);

                SetFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                WaitFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                const uint64_t stOutOff =
                    stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart) * realK_;
                if constexpr (kStateIsBf16) {
                    DataCopyPad(stateRefGm_[stOutOff], stateOutBf16_,
                                {static_cast<uint16_t>(curSingleV),
                                 static_cast<uint16_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U});
                } else {
                    DataCopyPad(stateRefGm_[stOutOff], stateFloat_[buf],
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

    LocalTensor<float> tmpSumUb_;
    LocalTensor<float> sqUb_;
    LocalTensor<float> skUb_;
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


}  // namespace gdn_replayssm_arch35_detail
