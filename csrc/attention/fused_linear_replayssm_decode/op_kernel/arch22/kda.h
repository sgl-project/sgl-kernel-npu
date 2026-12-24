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

#include "tiling_data.h"
#include "kernel_operator.h"

namespace kda_replayssm_arch22_detail {

using namespace AscendC;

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
class FusedLinearReplaySsmDecodeKdaKernel
{
    static constexpr bool kStateIsBf16 = IsSameType<StateT, bfloat16_t>::value;
    static constexpr bool kRingIsBf16 = IsSameType<RingT, bfloat16_t>::value;
    static constexpr uint32_t kFp32PerBlock = 8U;
    static constexpr uint32_t kVecFloat = 64U;
    static constexpr uint32_t kMaxCacheLen = 32U;
    static constexpr float kL2NormEps = 1e-6f;
    static constexpr float kSoftplusThreshold = 20.0f;
    static constexpr float kExpClampLimit = 80.0f;

public:
    __aicore__ inline FusedLinearReplaySsmDecodeKdaKernel(const optiling::SglFusedLinearReplayssmDecodeTilingData &td)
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
          useLowerBound_(td.useLowerBound != 0U),
          dtBiasIsBf16_(td.dtBiasIsBf16 != 0U),
          stateSlotStride_(td.stateSlotStride),
          scale_(td.scale),
          lowerBound_(td.lowerBound),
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
        evMte2VHead_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evVS_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
        evSV_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_V>());
        evVMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        evMte3V_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());
        evVMte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
        evMte3Mte2_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());
        evStateOutReady_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());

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

        PreloadParams();

        for (uint64_t workIdx = startIdx; workIdx < endIdx; ++workIdx) {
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
            ProcessValidHead(iN, iHv, iH, static_cast<uint64_t>(stateIdx), wpRaw, wpU, isFlush);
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

        const uint32_t broadRows = (vStep_ > (alignL_ + 1U)) ? vStep_ : (alignL_ + 1U);
        BindTensor(broadTmpInUb_, broadRows * alignK_, off, bind);
        BindTensor(kHistUb_, alignL_ * alignK_, off, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(kHistInLocal_, alignL_ * alignK_, off, bind);
        }
        BindTensor(gHistUb_, (alignL_ + 1U) * alignK_, off, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(dHistUb_, alignL_ * vStep_, off, bind);
            BindTensor(dHistInLocal_[0], alignL_ * vStep_, off, bind);
            BindTensor(dHistInLocal_[1], alignL_ * vStep_, off, bind);
        } else {
            BindTensor(dHistFloat_[0], alignL_ * vStep_, off, bind);
            BindTensor(dHistFloat_[1], alignL_ * vStep_, off, bind);
        }

        BindTensor(qInLocal_, alignK_, off, bind);
        BindTensor(kInLocal_, alignK_, off, bind);
        BindTensor(aInLocal_, alignK_, off, bind);
        BindTensor(bInLocal_, 16U, off, bind);
        if (dtBiasIsBf16_) {
            BindTensor(dtBiasBf16In_, alignK_, off, bind);
        } else {
            BindTensor(dtBiasFp32In_, alignK_, off, bind);
        }
        BindTensor(vInLocal_, alignV_, off, bind);
        BindTensor(attnOutLocal_[0], vStep_, off, bind);
        BindTensor(attnOutLocal_[1], vStep_, off, bind);
        BindTensor(dCurOutLocal_[0], vStep_, off, bind);
        BindTensor(dCurOutLocal_[1], vStep_, off, bind);
        if constexpr (kRingIsBf16) {
            BindTensor(kOutLocal_, alignK_, off, bind);
        }
        BindTensor(zeroOutLocal_, alignV_, off, bind);

        BindTensor(qUb_, alignK_, off, bind);
        BindTensor(kUb_, alignK_, off, bind);
        BindTensor(qScaledUb_, alignK_, off, bind);
        BindTensor(qH0Ub_, alignK_, off, bind);
        BindTensor(kH0Ub_, alignK_, off, bind);
        BindTensor(vInUb_, alignV_, off, bind);

        BindTensor(xUb_, alignK_, off, bind);
        BindTensor(dtBiasWorkUb_, alignK_, off, bind);
        BindTensor(gCurUb_, alignK_, off, bind);
        BindTensor(stateDecayUb_, alignK_, off, bind);
        BindTensor(tmpK0Ub_, alignK_, off, bind);
        BindTensor(tmpK1Ub_, alignK_, off, bind);
        BindTensor(selMask_, alignK_ / 8U, off, bind);
        BindTensor(betaFp32Ub_, 16U, off, bind);

        BindTensor(coefQUb_, alignL_ + 16U, off, bind);
        BindTensor(coefKUb_, alignL_ + 16U, off, bind);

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
        BindTensor(expALogUb_, alignHV_, off, bind);
        return off;
    }

    __aicore__ inline void PreloadParams()
    {
        DataCopyParams aLogParams{1U, static_cast<uint16_t>(HV_ * sizeof(float)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(aLogUb_, aLogGm_, aLogParams, padEmpty);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        Exp<float, false>(expALogUb_, aLogUb_, alignHV_);
        Duplicate<float>(vInUb_, 0.0f, alignV_);
        PipeBarrier<PIPE_V>();
        Cast(zeroOutLocal_, vInUb_, RoundMode::CAST_RINT, alignV_);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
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

        const uint64_t stOff =
            stateIdx * stateSlotStride_ + (static_cast<uint64_t>(iHv) * realV_ + vStart) * realK_;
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
                                            uint32_t wpU, bool isFlush)
    {
        const bool needQK = (cachedN_ != iN || cachedH_ != iH);
        const bool needHist = (wpU > 0U) && !(kHistCached_ && kHistCachedN_ == iN && kHistCachedH_ == iH);

        const uint8_t kPad = static_cast<uint8_t>(alignK_ - realK_);
        const uint64_t tokBase = iN * tokenStrideElems_;
        const uint64_t headIdx = iN * HV_ + iHv;

        DataCopyExtParams kBf16Params{1U, static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> kBf16Pad{kPad > 0U, 0U, kPad, static_cast<bfloat16_t>(0)};

        if (needQK) {
            const uint64_t qOff = tokBase + static_cast<uint64_t>(iH) * realK_;
            const uint64_t kOff = tokBase + static_cast<uint64_t>(H_ + iH) * realK_;
            DataCopyPad(qInLocal_, mixQkvGm_[qOff], kBf16Params, kBf16Pad);
            DataCopyPad(kInLocal_, mixQkvGm_[kOff], kBf16Params, kBf16Pad);
        }
        if (needHist) {
            const uint64_t kHistOff = (stateIdx * H_ + iH) * maxCacheLen_ * realK_;
            DataCopyExtParams kHistParams{static_cast<uint16_t>(wpU),
                                          static_cast<uint32_t>(realK_ * sizeof(RingT)), 0U, 0U, 0U};
            if constexpr (kRingIsBf16) {
                DataCopyPad(kHistInLocal_, kCacheGm_[kHistOff], kHistParams, kBf16Pad);
            } else {
                DataCopyPadExtParams<float> kHistFp32Pad{kPad > 0U, 0U, kPad, 0.0f};
                DataCopyPad(kHistUb_, kCacheGm_[kHistOff], kHistParams, kHistFp32Pad);
            }
        }

        DataCopyPad(aInLocal_, aGm_[headIdx * realK_], kBf16Params, kBf16Pad);
        if (dtBiasIsBf16_) {
            DataCopyPad(dtBiasBf16In_, dtBiasBf16Gm_[static_cast<uint64_t>(iHv) * realK_], kBf16Params, kBf16Pad);
        } else {
            DataCopyExtParams kFp32Params{1U, static_cast<uint32_t>(realK_ * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> kFp32Pad{kPad > 0U, 0U, kPad, 0.0f};
            DataCopyPad(dtBiasFp32In_, dtBiasFp32Gm_[static_cast<uint64_t>(iHv) * realK_], kFp32Params, kFp32Pad);
        }

        DataCopyParams bParams{1U, static_cast<uint16_t>(sizeof(bfloat16_t)), 0U, 0U};
        DataCopyPadParams padEmpty;
        DataCopyPad(bInLocal_, bGm_[headIdx], bParams, padEmpty);

        const uint64_t vGlobalOff = tokBase + 2ULL * H_ * realK_ + static_cast<uint64_t>(iHv) * realV_;
        const uint8_t vPad = static_cast<uint8_t>(alignV_ - realV_);
        DataCopyExtParams vParams{1U, static_cast<uint32_t>(realV_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> vPadExt{vPad > 0U, 0U, vPad, static_cast<bfloat16_t>(0)};
        DataCopyPad(vInLocal_, mixQkvGm_[vGlobalOff], vParams, vPadExt);

        if (wpU > 0U) {
            const uint64_t gHistOff = (stateIdx * HV_ + iHv) * maxCacheLen_ * realK_;
            DataCopyExtParams gHistParams{static_cast<uint16_t>(wpU),
                                          static_cast<uint32_t>(realK_ * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> gHistPad{kPad > 0U, 0U, kPad, 0.0f};
            DataCopyPad(gHistUb_, gCacheGm_[gHistOff], gHistParams, gHistPad);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2VHead_);

        // Overlap tile 0 state + d_cache prefetch with KDA gate & prefix computation.
        const uint32_t numVTiles = (realV_ + vStep_ - 1U) / vStep_;
        {
            const uint32_t curSingleV0 = (realV_ < vStep_) ? realV_ : vStep_;
            const uint32_t curAlignV0 = AlignUpU32(curSingleV0, 16U);
            IssueStateAndDCacheLoad(0U, stateIdx, iHv, 0U, curSingleV0, curAlignV0, wpU);
        }

        WaitFlag<HardEvent::MTE2_V>(evMte2VHead_);

        if (needQK) {
            Cast(qUb_, qInLocal_, RoundMode::CAST_NONE, alignK_);
            Cast(kUb_, kInLocal_, RoundMode::CAST_NONE, alignK_);
        }
        if constexpr (kRingIsBf16) {
            if (needHist) {
                Cast(kHistUb_, kHistInLocal_, RoundMode::CAST_NONE, wpU * alignK_);
            }
        }
        Cast(xUb_, aInLocal_, RoundMode::CAST_NONE, alignK_);
        Cast(betaFp32Ub_, bInLocal_, RoundMode::CAST_NONE, 16U);
        Cast(vInUb_, vInLocal_, RoundMode::CAST_NONE, alignV_);
        if (dtBiasIsBf16_) {
            Cast(dtBiasWorkUb_, dtBiasBf16In_, RoundMode::CAST_NONE, alignK_);
        }
        PipeBarrier<PIPE_V>();

        Sigmoid<float, false>(betaFp32Ub_, betaFp32Ub_, 16U);

        if (needQK) {
            if (useQkL2Norm_) {
                Mul<float>(tmpK0Ub_, qUb_, qUb_, alignK_);
                Mul<float>(tmpK1Ub_, kUb_, kUb_, alignK_);
                PipeBarrier<PIPE_V>();
                Sum<float>(tmpSumUb_[0], tmpK0Ub_, {1U, alignK_, realK_});
                Sum<float>(tmpSumUb_[8], tmpK1Ub_, {1U, alignK_, realK_});
                PipeBarrier<PIPE_V>();
                Adds<float>(tmpSumUb_, tmpSumUb_, kL2NormEps, 16U);
                PipeBarrier<PIPE_V>();
                Rsqrt<float>(tmpSumUb_, tmpSumUb_, 16U);
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                const float invQ = tmpSumUb_.GetValue(0U);
                const float invK = tmpSumUb_.GetValue(8U);
                SetFlag<HardEvent::S_V>(evSV_);
                WaitFlag<HardEvent::S_V>(evSV_);
                Muls<float>(qUb_, qUb_, invQ, realK_);
                Muls<float>(kUb_, kUb_, invK, realK_);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (kRingIsBf16) {
                Cast(kOutLocal_, kUb_, RoundMode::CAST_RINT, alignK_);
            }
            Muls<float>(qScaledUb_, qUb_, scale_, alignK_);
            PipeBarrier<PIPE_V>();
            Mul<float>(tmpK0Ub_, kUb_, qScaledUb_, alignK_);
            PipeBarrier<PIPE_V>();
            Sum<float>(tmpSumUb_, tmpK0Ub_, {1U, alignK_, realK_});
        }

        // Complete bf16 rounding of beta; expALogUb_ is already readable without V_S.
        PipeBarrier<PIPE_V>();
        Cast(bInLocal_, betaFp32Ub_, RoundMode::CAST_RINT, 16U);
        PipeBarrier<PIPE_V>();
        Cast(betaFp32Ub_, bInLocal_, RoundMode::CAST_NONE, 16U);

        if (dtBiasIsBf16_) {
            Add<float>(xUb_, xUb_, dtBiasWorkUb_, alignK_);
        } else {
            Add<float>(xUb_, xUb_, dtBiasFp32In_, alignK_);
        }
        const float aExp = expALogUb_.GetValue(iHv);
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);

        if (useLowerBound_) {
            Muls<float>(tmpK0Ub_, xUb_, aExp, alignK_);
            PipeBarrier<PIPE_V>();
            Mins<float>(tmpK0Ub_, tmpK0Ub_, kExpClampLimit, alignK_);
            PipeBarrier<PIPE_V>();
            Maxs<float>(tmpK0Ub_, tmpK0Ub_, -kExpClampLimit, alignK_);
            PipeBarrier<PIPE_V>();
            Sigmoid<float, false>(tmpK0Ub_, tmpK0Ub_, alignK_);
            PipeBarrier<PIPE_V>();
            Muls<float>(gCurUb_, tmpK0Ub_, lowerBound_, alignK_);
        } else {
            PipeBarrier<PIPE_V>();
            Mins<float>(tmpK1Ub_, xUb_, kSoftplusThreshold, alignK_);
            CompareScalar(selMask_, xUb_, kSoftplusThreshold, CMPMODE::LE, alignK_);
            PipeBarrier<PIPE_V>();
            Exp<float, false>(tmpK1Ub_, tmpK1Ub_, alignK_);
            PipeBarrier<PIPE_V>();
            Adds<float>(tmpK1Ub_, tmpK1Ub_, 1.0f, alignK_);
            PipeBarrier<PIPE_V>();
            Ln(tmpK1Ub_, tmpK1Ub_, alignK_);
            PipeBarrier<PIPE_V>();
            Select(tmpK1Ub_, selMask_, tmpK1Ub_, xUb_, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignK_);
            PipeBarrier<PIPE_V>();
            Muls<float>(gCurUb_, tmpK1Ub_, -aExp, alignK_);
        }
        PipeBarrier<PIPE_V>();

        const bool writeRing = (!isFlush) && (wpRaw >= 0) && (wpU < maxCacheLen_);
        bool wroteKG = false;
        if (writeRing) {
            SetFlag<HardEvent::V_MTE3>(evVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evVMte3_);
            const uint64_t gDstOff = ((stateIdx * HV_ + iHv) * maxCacheLen_ + wpU) * realK_;
            DataCopyPad(gCacheRefGm_[gDstOff], gCurUb_,
                        {1U, static_cast<uint16_t>(realK_ * sizeof(float)), 0U, 0U});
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

        if (wpU > 0U) {
            // O(log L) parallel reverse inclusive suffix scan over [g_0..g_{wp-1}, g_cur].
            const uint32_t len = wpU + 1U;
            Adds<float>(gHistUb_[wpU * alignK_], gCurUb_, 0.0f, alignK_);
            PipeBarrier<PIPE_V>();

            bool scanInGHist = true;
            for (uint32_t d = 1U; d < len; d <<= 1U) {
                const uint32_t shiftElems = d * alignK_;
                const uint32_t addElems = (len - d) * alignK_;
                if (scanInGHist) {
                    Add<float>(broadTmpInUb_[0], gHistUb_[0], gHistUb_[shiftElems], addElems);
                    Adds<float>(broadTmpInUb_[addElems], gHistUb_[addElems], 0.0f, shiftElems);
                } else {
                    Add<float>(gHistUb_[0], broadTmpInUb_[0], broadTmpInUb_[shiftElems], addElems);
                    Adds<float>(gHistUb_[addElems], broadTmpInUb_[addElems], 0.0f, shiftElems);
                }
                PipeBarrier<PIPE_V>();
                scanInGHist = !scanInGHist;
            }

            const uint32_t totalScanElems = len * alignK_;
            const uint32_t histElems = wpU * alignK_;
            if (scanInGHist) {
                Maxs<float>(gHistUb_, gHistUb_, -kExpClampLimit, totalScanElems);
                PipeBarrier<PIPE_V>();
                Exp<float, false>(gHistUb_, gHistUb_, totalScanElems);
                PipeBarrier<PIPE_V>();
                Adds<float>(stateDecayUb_, gHistUb_[0], 0.0f, alignK_);
                Mul<float>(broadTmpInUb_, gHistUb_[alignK_], kHistUb_, histElems);
                PipeBarrier<PIPE_V>();
                Adds<float>(gHistUb_, broadTmpInUb_, 0.0f, histElems);
                PipeBarrier<PIPE_V>();
            } else {
                Maxs<float>(broadTmpInUb_, broadTmpInUb_, -kExpClampLimit, totalScanElems);
                PipeBarrier<PIPE_V>();
                Exp<float, false>(broadTmpInUb_, broadTmpInUb_, totalScanElems);
                PipeBarrier<PIPE_V>();
                Adds<float>(stateDecayUb_, broadTmpInUb_[0], 0.0f, alignK_);
                Mul<float>(gHistUb_, broadTmpInUb_[alignK_], kHistUb_, histElems);
                PipeBarrier<PIPE_V>();
            }

            if (!isFlush) {
                RowMatVec(coefQUb_, gHistUb_, qScaledUb_, wpU);
                RowMatVec(coefKUb_, gHistUb_, kUb_, wpU);
            }
        } else {
            Maxs<float>(stateDecayUb_, gCurUb_, -kExpClampLimit, alignK_);
            PipeBarrier<PIPE_V>();
            Exp<float, false>(stateDecayUb_, stateDecayUb_, alignK_);
            PipeBarrier<PIPE_V>();
        }

        if (!isFlush) {
            Mul<float>(qH0Ub_, qScaledUb_, stateDecayUb_, alignK_);
            Mul<float>(kH0Ub_, kUb_, stateDecayUb_, alignK_);
            PipeBarrier<PIPE_V>();
        }

        // Consolidated V_S wait: read betaVal, curKq_, and coefQ/coefK arrays together.
        float coefQArr[kMaxCacheLen];
        float coefKArr[kMaxCacheLen];
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        const float betaVal = betaFp32Ub_.GetValue(0U);
        if (needQK) {
            curKq_ = tmpSumUb_.GetValue(0U);
            cachedN_ = iN;
            cachedH_ = iH;
            kHistCached_ = false;
        }
        if (needHist) {
            kHistCached_ = true;
            kHistCachedN_ = iN;
            kHistCachedH_ = iH;
        }
        if (wpU > 0U && !isFlush) {
            for (uint32_t j = 0U; j < wpU; ++j) {
                coefQArr[j] = coefQUb_.GetValue(j);
                coefKArr[j] = coefKUb_.GetValue(j);
            }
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
                SetMaskNorm();
                ResetMask();
                for (uint32_t kOff = 0U; kOff < alignK_; kOff += kVecFloat) {
                    Mul<float, false>(curStateUb[kOff], curStateUb[kOff], stateDecayUb_[kOff], MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(curSingleV),
                                      {1U, 1U, 1U, stateRowStride, stateRowStride, 0U});
                }
                PipeBarrier<PIPE_V>();

                if (wpU > 0U) {
                    const uint32_t brcbStride = curAlignV * kFp32PerBlock;
                    const uint32_t brcbMaxElems = ((vStep_ > (alignL_ + 1U)) ? vStep_ : (alignL_ + 1U)) * alignK_;
                    uint32_t brcbChunk = (brcbStride > 0U) ? (brcbMaxElems / brcbStride) : 1U;
                    if (brcbChunk == 0U) {
                        brcbChunk = 1U;
                    }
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
                                                               gHistUb_[kRowOff + kOff], MASK_PLACEHOLDER,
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

                // Issue state store before RowMatVec(attnUb_) so MTE3 state writeback overlaps S_new @ q.
                if constexpr (kStateIsBf16) {
                    const uint32_t prevBuf = (t - 1U) & 1U;
                    if (t > 0U && outDonePending[prevBuf]) {
                        WaitFlag<HardEvent::MTE3_V>(evOutDone_[prevBuf]);
                        outDonePending[prevBuf] = false;
                    }
                    Cast(stateOutBf16_, curStateUb, RoundMode::CAST_RINT, curSingleV * alignK_);
                }
                SetFlag<HardEvent::V_MTE3>(evStateOutReady_);
                WaitFlag<HardEvent::V_MTE3>(evStateOutReady_);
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

                RowMatVec(attnUb_, curStateUb, qScaledUb_, curSingleV);
                if (outDonePending[buf]) {
                    WaitFlag<HardEvent::MTE3_V>(evOutDone_[buf]);
                    outDonePending[buf] = false;
                }
                Cast(attnOutLocal_[buf], attnUb_, RoundMode::CAST_RINT, curSingleV);
                SetFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
                WaitFlag<HardEvent::V_MTE3>(evOutReady_[buf]);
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
    LocalTensor<float> gHistUb_;
    LocalTensor<float> dHistUb_;
    LocalTensor<bfloat16_t> dHistInLocal_[2];
    LocalTensor<float> dHistFloat_[2];

    LocalTensor<bfloat16_t> qInLocal_;
    LocalTensor<bfloat16_t> kInLocal_;
    LocalTensor<bfloat16_t> aInLocal_;
    LocalTensor<bfloat16_t> bInLocal_;
    LocalTensor<bfloat16_t> dtBiasBf16In_;
    LocalTensor<float> dtBiasFp32In_;
    LocalTensor<bfloat16_t> vInLocal_;
    LocalTensor<bfloat16_t> attnOutLocal_[2];
    LocalTensor<RingT> dCurOutLocal_[2];
    LocalTensor<bfloat16_t> kOutLocal_;
    LocalTensor<bfloat16_t> zeroOutLocal_;

    LocalTensor<float> qUb_;
    LocalTensor<float> kUb_;
    LocalTensor<float> qScaledUb_;
    LocalTensor<float> qH0Ub_;
    LocalTensor<float> kH0Ub_;
    LocalTensor<float> vInUb_;

    LocalTensor<float> xUb_;
    LocalTensor<float> dtBiasWorkUb_;
    LocalTensor<float> gCurUb_;
    LocalTensor<float> stateDecayUb_;
    LocalTensor<float> tmpK0Ub_;
    LocalTensor<float> tmpK1Ub_;
    LocalTensor<uint8_t> selMask_;
    LocalTensor<float> betaFp32Ub_;

    LocalTensor<float> coefQUb_;
    LocalTensor<float> coefKUb_;

    LocalTensor<float> tmpSumUb_;
    LocalTensor<float> sqUb_;
    LocalTensor<float> skUb_;
    LocalTensor<float> dqAcc_[4];
    LocalTensor<float> dkAcc_[4];
    LocalTensor<float> dCurUb_;
    LocalTensor<float> attnUb_;

    LocalTensor<float> aLogUb_;
    LocalTensor<float> expALogUb_;

    event_t evMte2V_{};
    event_t evMte2VHead_{};
    event_t evVS_{};
    event_t evSV_{};
    event_t evVMte3_{};
    event_t evMte3V_{};
    event_t evVMte2_{};
    event_t evMte3Mte2_{};
    event_t evStateOutReady_{};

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
    bool useLowerBound_;
    bool dtBiasIsBf16_;
    uint64_t stateSlotStride_;
    float scale_;
    float lowerBound_;

    uint64_t blockIdx_;
    uint64_t blockNum_;
    uint64_t cachedN_;
    uint32_t cachedH_;
    bool kHistCached_;
    uint64_t kHistCachedN_;
    uint32_t kHistCachedH_;
    float curKq_;
};

}  // namespace kda_replayssm_arch22_detail
