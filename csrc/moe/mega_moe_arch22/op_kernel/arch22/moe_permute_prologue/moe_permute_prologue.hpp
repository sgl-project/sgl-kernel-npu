/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_permute_prologue.hpp
 * \brief 发送侧 chunk Permute Prologue
 *
 * 按专家密排重排 (permute) token，同时输出 expandRowIdx / tokenPerExpert
 *
 */

#ifndef MC2_MOE_PERMUTE_PROLOGUE_HPP
#define MC2_MOE_PERMUTE_PROLOGUE_HPP

#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "../utils/const_args.hpp"

namespace MoePermute {

enum class MoeQuantMode : uint32_t {
    kNone = 0,
    kPertoken = 1,
};

struct MoePermuteProloguePolicy {
    static constexpr MoeQuantMode quantmode = MoeQuantMode::kPertoken;
    using ArchTag = Catlass::Arch::AtlasA2;
};

struct MoePermutePrologueNonQuantPolicy {
    static constexpr MoeQuantMode quantmode = MoeQuantMode::kNone;
    using ArchTag = Catlass::Arch::AtlasA2;
};

template <bool TOKEN_MAJOR>
struct MoeTokenCoreParams {};

template <>
struct MoeTokenCoreParams<true> {
    uint32_t reservedTokenCores{0};
};

template <uint32_t UB_STAGES_, class DispatchPolicy_, class ElementSrc_, class ElementDst_, bool TOKEN_MAJOR = false,
          uint32_t TokenCapacity_ = 1024, uint32_t Int8RowTailBytes_ = 512>
class MoePermutePrologue
{
public:
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy_::ArchTag;
    using ElementSrc = ElementSrc_;
    using ElementDst = ElementDst_;
    static constexpr MoeQuantMode QUANT_MODE = DispatchPolicy_::quantmode;

    static constexpr uint32_t TOKEN_CAPACITY = TokenCapacity_;
    static constexpr uint32_t MAX_TOPK = 32;
    static constexpr uint32_t MAX_HIDDEN = 10240;
    static constexpr uint32_t MAX_EXPERTS = 1024;

    struct Params : MoeTokenCoreParams<TOKEN_MAJOR> {
        int64_t numTokens;
        int64_t hidden;
        int64_t numTopk;
        int64_t numExperts;
        int64_t alignedNumExperts;
        uint32_t alignedNumExpertsBytes;
        // Int8RowTailBytes_ reserves bytes for the per-token scale and alignment padding; non-quantized rows are
        // packed.
        uint32_t rowStride;

        CATLASS_DEVICE
        Params(int64_t numTokens_, int64_t hidden_, int64_t numTopk_, int64_t numExperts_)
            : numTokens(numTokens_),
              hidden(hidden_),
              numTopk(numTopk_),
              numExperts(numExperts_),
              alignedNumExperts(RoundUp<Catlass::BYTE_PER_BLK / sizeof(int32_t)>(numExperts_)),
              alignedNumExpertsBytes(static_cast<uint32_t>(alignedNumExperts * sizeof(int32_t))),
              rowStride(CalcRowStride(hidden_))
        {}

    private:
        // INT8 行尾默认预留 512 字节，调用方可通过模板参数指定 padding。
        CATLASS_DEVICE
        static constexpr uint32_t CalcRowStride(int64_t hidden_)
        {
            if constexpr (std::is_same_v<ElementDst, int8_t>) {
                return static_cast<uint32_t>(hidden_) + Int8RowTailBytes_;
            } else {
                return static_cast<uint32_t>(hidden_);
            }
        }
    };

    CATLASS_DEVICE
    MoePermutePrologue(Catlass::Arch::Resource<ArchTag> &resource, Params const &params) : params_(params)
    {
        InitCoreIndex();
        const int64_t numExperts = params_.numExperts;
        const int64_t hidden = params_.hidden;
        const int64_t numTopk = params_.numTopk;

        int64_t tokenStartIdx = 0;
        int64_t tokenEndIdx = 0;
        int64_t numTokensCurCore = 0;
        SplitCore(TOKEN_CAPACITY, tokenStartIdx, tokenEndIdx, numTokensCurCore);

        uint32_t ubOffset = 0;
        coreExpertCount = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += params_.alignedNumExpertsBytes;
        totalExpertCount = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += params_.alignedNumExpertsBytes;
        prefixExpertCount = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += params_.alignedNumExpertsBytes;
        tokenPerExpertOffset = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += params_.alignedNumExpertsBytes;

        topkIds = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        expandRowIdx = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += RoundUp<Catlass::BYTE_PER_BLK>(static_cast<uint32_t>(numTokensCurCore * numTopk * sizeof(int32_t)));
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            if constexpr (std::is_same_v<ElementDst, int8_t>) {
                tokenInList[i] = resource.ubBuf.template GetBufferByByte<ElementSrc>(ubOffset);
                ubOffset += RoundUp<Catlass::BYTE_PER_BLK>(static_cast<uint32_t>(hidden * sizeof(ElementSrc)));
                tokenOutList[i] = resource.ubBuf.template GetBufferByByte<ElementDst>(ubOffset);
                ubOffset += RoundUp<Catlass::BYTE_PER_BLK>(static_cast<uint32_t>(hidden * sizeof(ElementDst))) +
                            Catlass::BYTE_PER_BLK;
            } else {
                tokenInList[i] = resource.ubBuf.template GetBufferByByte<ElementSrc>(ubOffset);
                tokenOutList[i] = resource.ubBuf.template GetBufferByByte<ElementDst>(ubOffset);
                ubOffset += RoundUp<Catlass::BYTE_PER_BLK>(static_cast<uint32_t>(hidden * sizeof(ElementDst)));
            }
        }
        if constexpr (std::is_same_v<ElementDst, int8_t>) {
            // 量化临时缓冲：work [0,h) + abs/max 复用 [h,2h)；int32/half 复用 work，取 2*hidden 个 float
            constexpr int32_t QUANT_TMP_FLOATS_PER_HIDDEN = 2;  // work + abs/max 复用区
            tmpBuffer = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += RoundUp<Catlass::BYTE_PER_BLK>(
                static_cast<uint32_t>(QUANT_TMP_FLOATS_PER_HIDDEN * hidden * sizeof(float)));
        }
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementSrc> const &gmX, AscendC::GlobalTensor<int32_t> const &gmTopkIds,
                    AscendC::GlobalTensor<ElementDst> &gmExpandX, AscendC::GlobalTensor<int32_t> &gmExpandRowIdx,
                    AscendC::GlobalTensor<int32_t> &gmTokenPerExpert, GM_ADDR workspaceAddr,
                    GM_ADDR xActiveMaskAddr = nullptr)
    {
        const int64_t numTokens = params_.numTokens;
        const int64_t numTopk = params_.numTopk;
        // x_active_mask（shape [bs]，调用方已偏移到 chunk 基址）：被 mask 的 token 不参与
        // 计数与散射，其 expandRowIdx 全条目写 -1，由 unpermute 按无效索引跳过（输出 0）。
        // mask 为只读输入张量，执行期间不变化，标量读无 cache 陈旧风险。
        hasXActiveMask = (xActiveMaskAddr != nullptr);
        if (hasXActiveMask) {
            gmXActiveMask.SetGlobalBuffer(reinterpret_cast<__gm__ bool *>(xActiveMaskAddr));
        }
        InitCoreIndex();

        int64_t tokenStartIdx = 0;
        int64_t tokenEndIdx = 0;
        int64_t numTokensCurCore = 0;
        SplitCore(numTokens, tokenStartIdx, tokenEndIdx, numTokensCurCore);
        if constexpr (TOKEN_MAJOR) {
            if (numTokensCurCore > 0) {
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(numTokensCurCore * numTopk * sizeof(int32_t)), 0,
                                              0, 0};
                AscendC::DataCopyPad(topkIds, gmTopkIds[tokenStartIdx * numTopk], cp, {});
                AscendC::PipeBarrier<PIPE_ALL>();
                PermuteTokens<std::is_same_v<ElementDst, int8_t>>(tokenStartIdx, tokenEndIdx, gmX, gmExpandX);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(gmExpandRowIdx[tokenStartIdx * numTopk], expandRowIdx, cp);
            }
            return;
        }

        AscendC::DataCopyExtParams topkCopyParams{
            1, static_cast<uint32_t>(numTokensCurCore * numTopk * sizeof(int32_t)), 0, 0, 0};
        CountAndPublishExperts(gmTopkIds, gmTokenPerExpert, workspaceAddr, tokenStartIdx, numTokensCurCore,
                               topkCopyParams);
        BuildScatterOffsets();
        PermuteTokens<!std::is_same_v<ElementDst, bfloat16_t>>(tokenStartIdx, tokenEndIdx, gmX, gmExpandX);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(gmExpandRowIdx[tokenStartIdx * numTopk], expandRowIdx, topkCopyParams);
        AscendC::SyncAll<true>();
    }

private:
    template <class Base, class Src, class Dst>
    friend class A3BatchedPermutePrologue;

    Params params_;
    int64_t coreIdx = 0;
    int64_t coreNum = 0;
    AscendC::LocalTensor<int32_t> totalExpertCount;
    AscendC::LocalTensor<int32_t> prefixExpertCount;
    AscendC::LocalTensor<int32_t> coreExpertCount;
    AscendC::LocalTensor<int32_t> tokenPerExpertOffset;
    AscendC::LocalTensor<int32_t> topkIds;
    AscendC::LocalTensor<int32_t> expandRowIdx;
    AscendC::LocalTensor<ElementSrc> tokenInList[UB_STAGES];
    AscendC::LocalTensor<ElementDst> tokenOutList[UB_STAGES];
    AscendC::LocalTensor<float> tmpBuffer;
    // x_active_mask（只读输入），hasXActiveMask=false 时 gmXActiveMask 不访问
    bool hasXActiveMask = false;
    AscendC::GlobalTensor<bool> gmXActiveMask;

    // AIV uses logical subblocks; AIC uses the original physical core index.
    CATLASS_DEVICE
    void InitCoreIndex()
    {
        if ASCEND_IS_AIV {
            coreIdx = get_block_idx() + get_subblockid() * get_block_num();
            coreNum = get_block_num() * get_subblockdim();
        } else {
            coreIdx = AscendC::GetBlockIdx();
            coreNum = AscendC::GetBlockNum();
        }
        if constexpr (TOKEN_MAJOR) {
            coreIdx -= params_.reservedTokenCores;
            coreNum -= params_.reservedTokenCores;
        }
    }

    CATLASS_DEVICE
    void AccumulateExpertCount(AscendC::LocalTensor<int32_t> &accum, AscendC::GlobalTensor<int32_t> &expertCountPerCore,
                               int64_t coreBegin, int64_t coreEnd)
    {
        for (int64_t c = coreBegin; c < coreEnd; ++c) {
            AscendC::DataCopy(coreExpertCount, expertCountPerCore[c * params_.alignedNumExperts],
                              params_.alignedNumExperts);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Add(accum, accum, coreExpertCount, params_.alignedNumExperts);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

    CATLASS_DEVICE
    void CountAndPublishExperts(AscendC::GlobalTensor<int32_t> const &gmTopkIds,
                                AscendC::GlobalTensor<int32_t> &gmTokenPerExpert, GM_ADDR workspaceAddr,
                                int64_t tokenStartIdx, int64_t numTokensCurCore,
                                AscendC::DataCopyExtParams &topkCopyParams)
    {
        const int64_t numTopk = params_.numTopk;
        const int64_t numExperts = params_.numExperts;
        AscendC::Duplicate<int32_t>(coreExpertCount, 0, params_.alignedNumExperts);
        AscendC::DataCopyPadExtParams<int32_t> topkPadParams{false, 0, 0, 0};
        AscendC::DataCopyPad(topkIds, gmTopkIds[tokenStartIdx * numTopk], topkCopyParams, topkPadParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int64_t t = 0; t < numTokensCurCore; ++t) {
            if (hasXActiveMask && !gmXActiveMask.GetValue(tokenStartIdx + t)) {
                continue;
            }
            for (int64_t k = 0; k < numTopk; ++k) {
                int32_t e = topkIds.GetValue(t * numTopk + k);
                if (e >= 0 && e < numExperts) {
                    coreExpertCount.SetValue(e, coreExpertCount.GetValue(e) + 1);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<int32_t> expertCountPerCore;
        // Phase 1 writes this core's slot; phase 2 reads every core's slot.
        expertCountPerCore.SetGlobalBuffer((__gm__ int32_t *)(workspaceAddr));
        AscendC::DataCopy(expertCountPerCore[coreIdx * params_.alignedNumExperts], coreExpertCount,
                          params_.alignedNumExperts);
        AscendC::SyncAll<true>();

        AscendC::Duplicate<int32_t>(prefixExpertCount, 0, params_.alignedNumExperts);
        AscendC::PipeBarrier<PIPE_V>();
        AccumulateExpertCount(prefixExpertCount, expertCountPerCore, 0, coreIdx);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(totalExpertCount, prefixExpertCount, params_.alignedNumExperts);
        AscendC::PipeBarrier<PIPE_V>();
        AccumulateExpertCount(totalExpertCount, expertCountPerCore, coreIdx, coreNum);

        // Every core computes the same totals. Publish the shared GM copy once.
        if (coreIdx == 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams countCopyParams{1, params_.alignedNumExpertsBytes, 0, 0, 0};
            AscendC::DataCopyPad(gmTokenPerExpert, totalExpertCount, countCopyParams);
        }
        // SyncAll also synchronizes the pipelines before scalar offset construction.
        AscendC::SyncAll<true>();
    }

    CATLASS_DEVICE
    void BuildScatterOffsets()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        int32_t globalPrefix = 0;
        for (int64_t e = 0; e < params_.numExperts; ++e) {
            tokenPerExpertOffset.SetValue(e, globalPrefix);
            globalPrefix += totalExpertCount.GetValue(e);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        AscendC::Add(tokenPerExpertOffset, tokenPerExpertOffset, prefixExpertCount, params_.alignedNumExperts);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }

    CATLASS_DEVICE
    void SplitCore(int64_t numTokens, int64_t &tokenStartIdx, int64_t &tokenEndIdx, int64_t &numTokensCurCore)
    {
        const int64_t baseNum = numTokens / coreNum;
        const int64_t remainder = numTokens % coreNum;
        const bool hasExtra = coreIdx < static_cast<uint32_t>(remainder);
        numTokensCurCore = baseNum + static_cast<int64_t>(hasExtra);
        tokenStartIdx = baseNum * coreIdx + (hasExtra ? static_cast<int64_t>(coreIdx) : remainder);
        tokenEndIdx = tokenStartIdx + numTokensCurCore;
    }

    template <bool QUANT>
    CATLASS_DEVICE void PermuteTokens(int64_t tokenStartIdx, int64_t tokenEndIdx,
                                      AscendC::GlobalTensor<ElementSrc> const &gmX,
                                      AscendC::GlobalTensor<ElementDst> &gmExpandX)
    {
        const int64_t hidden = params_.hidden;
        const int64_t numTopk = params_.numTopk;
        // expandedX 使用所选行距，INT8 的 per-token scale 仍放在 hidden 偏移处。
        const int64_t rowStride = params_.rowStride;
        // 单行实际拷贝元素数：quant 需要把行尾 scale 一并拷出
        const int64_t outLen = hidden + (QUANT ? static_cast<int64_t>(Catlass::BYTE_PER_BLK) : 0);

        for (uint32_t id = 0; id < UB_STAGES; ++id) {
            if constexpr (QUANT) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(id);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(id);
            }
        }
        uint32_t tokenListId = 0;
        uint32_t rowIdxOffset = 0;
        int64_t topkBase = 0;  // 本 token 的 topk 在本核切片内的偏移
        for (int64_t tokenIdx = tokenStartIdx; tokenIdx < tokenEndIdx;
             tokenIdx++, rowIdxOffset += numTopk, topkBase += numTopk) {
            PermuteOneToken<QUANT>(tokenIdx, tokenListId, rowIdxOffset, rowStride, outLen, topkBase, hidden, gmX,
                                   gmExpandX);
            tokenListId = (tokenListId + 1 < UB_STAGES) ? (tokenListId + 1) : 0;
        }
        for (uint32_t id = 0; id < UB_STAGES; ++id) {
            if constexpr (QUANT) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(id);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(id);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(id);
            }
        }
    }

    template <bool QUANT>
    CATLASS_DEVICE void PermuteOneToken(int64_t tokenIdx, uint32_t tokenListId, uint32_t rowIdxOffset,
                                        int64_t rowStride, int64_t outLen, int64_t topkBase, int64_t hidden,
                                        AscendC::GlobalTensor<ElementSrc> const &gmX,
                                        AscendC::GlobalTensor<ElementDst> &gmExpandX)
    {
        if constexpr (QUANT) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(tokenListId);
            AscendC::DataCopy(tokenInList[tokenListId], gmX[tokenIdx * hidden], hidden);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(tokenListId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(tokenListId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(tokenListId);
            QuantizeToken(tokenOutList[tokenListId], tmpBuffer, tokenInList[tokenListId], hidden);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(tokenListId);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tokenListId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tokenListId);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(tokenListId);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(tokenListId);
            ScatterToken(tokenOutList[tokenListId], gmExpandX, rowIdxOffset, rowStride, outLen, topkBase, tokenIdx);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(tokenListId);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(tokenListId);
            AscendC::DataCopy(tokenInList[tokenListId], gmX[tokenIdx * hidden], hidden);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(tokenListId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(tokenListId);
            ScatterToken(tokenInList[tokenListId], gmExpandX, rowIdxOffset, rowStride, outLen, topkBase, tokenIdx);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(tokenListId);
        }
    }

    CATLASS_DEVICE
    void ScatterToken(AscendC::LocalTensor<ElementDst> const &tokenOut, AscendC::GlobalTensor<ElementDst> &gmExpandX,
                      uint32_t rowIdxOffset, int64_t rowStride, int64_t copyLen, int64_t topkBase, int64_t tokenIdx)
    {
        // x_active_mask 融合（不改写输入 topk_ids）：被 mask 的 token 计数阶段已跳过
        // （tokenPerExpertOffset 不含其配额），此处必须同样跳过散射——否则 DataCopy 会
        // 写超出行配额踩踏后续 expert 数据区。expandRowIdx 全条目写 -1，
        // 由 unpermute 按 invalid（<0）索引跳过并输出 0 行。
        if (hasXActiveMask && !gmXActiveMask.GetValue(tokenIdx)) {
            for (int64_t k = 0; k < params_.numTopk; k++) {
                expandRowIdx.SetValue(rowIdxOffset + k, -1);
            }
            return;
        }
        if constexpr (TOKEN_MAJOR) {
            // 每个 token 的特征和量化系数在通信窗口只写一份，循环仅记录各路由的返回槽位。
            AscendC::DataCopy(gmExpandX[tokenIdx * rowStride], tokenOut, copyLen);
            for (int64_t k = 0; k < params_.numTopk; ++k) {
                int32_t expert = topkIds.GetValue(topkBase + k);
                expandRowIdx.SetValue(rowIdxOffset + k, expert >= 0 && expert < params_.numExperts
                                                            ? static_cast<int32_t>(tokenIdx * params_.numTopk + k)
                                                            : -1);
            }
            return;
        }
        for (int64_t k = 0; k < params_.numTopk; k++) {
            int32_t expert = topkIds.GetValue(topkBase + k);
            if (expert < 0 || expert >= params_.numExperts) {
                expandRowIdx.SetValue(rowIdxOffset + k, -1);
                continue;
            }
            int32_t dstPos = tokenPerExpertOffset.GetValue(expert);
            AscendC::DataCopy(gmExpandX[dstPos * rowStride], tokenOut, copyLen);
            expandRowIdx.SetValue(rowIdxOffset + k, dstPos);
            tokenPerExpertOffset.SetValue(expert, dstPos + 1);
        }
    }

    // bf16 -> int8 per-token 量化：scale = max|src| / 127，量化值 = round(src / scale)。
    // 结果写 dstTensor[0, count)；per-token scale（float）写 dstTensor 行尾 [count, count+4) 字节。
    // sharedTmpBuffer(float) 内存复用（参考 MoeDistributeDispatchA2::QuantProcess）：
    //   work [0,count)；abs 与 ReduceMax 的 max 复用 [count,2*count)；int32/half 复用 work（前类型字节数 >=
    //   后类型即可复用）
    CATLASS_DEVICE
    void QuantizeToken(AscendC::LocalTensor<ElementDst> &dstTensor, AscendC::LocalTensor<float> &sharedTmpBuffer,
                       AscendC::LocalTensor<ElementSrc> &srcTensor, uint32_t count)
    {
        AscendC::Cast(sharedTmpBuffer, srcTensor, AscendC::RoundMode::CAST_NONE, count);
        AscendC::PipeBarrier<PIPE_V>();
        auto maxSrc = sharedTmpBuffer[count];
        AscendC::Abs(maxSrc, sharedTmpBuffer, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(sharedTmpBuffer[count], sharedTmpBuffer[count], sharedTmpBuffer[count], count);
        AscendC::PipeBarrier<PIPE_V>();
        float maxAbs = sharedTmpBuffer.GetValue(count);
        float dynamicScale = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 127.0f;
        AscendC::Muls(sharedTmpBuffer, sharedTmpBuffer, dynamicScale, count);
        AscendC::PipeBarrier<PIPE_V>();
        auto intTmpBuffer = sharedTmpBuffer.ReinterpretCast<int32_t>();
        auto halfTmpTensor = sharedTmpBuffer.ReinterpretCast<half>();
        AscendC::Cast(intTmpBuffer, sharedTmpBuffer, AscendC::RoundMode::CAST_RINT, count);
        AscendC::SetDeqScale(static_cast<half>(1.0f));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(halfTmpTensor, intTmpBuffer, AscendC::RoundMode::CAST_ROUND, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dstTensor, halfTmpTensor, AscendC::RoundMode::CAST_TRUNC, count);
        AscendC::PipeBarrier<PIPE_V>();
        // The transfer includes a full scale block after the quantized row.
        AscendC::Duplicate(dstTensor.template ReinterpretCast<float>()[count / static_cast<uint32_t>(sizeof(float))],
                           1.0f / dynamicScale, Catlass::BYTE_PER_BLK / sizeof(float));
    }
};

// A3 批处理：一个调度块内先按通信批准备专家计数，发送时只重排当前批的 token。
// 计数槽由调用方分配，核间累加、偏移计算和 token 重排复用基础 Prologue。
template <class Base, class ElementSrc, class ElementDst>
class A3BatchedPermutePrologue : public Base
{
    using Base::AccumulateExpertCount;
    using Base::BuildScatterOffsets;
    using Base::coreExpertCount;
    using Base::coreIdx;
    using Base::coreNum;
    using Base::expandRowIdx;
    using Base::gmXActiveMask;
    using Base::hasXActiveMask;
    using Base::InitCoreIndex;
    using Base::params_;
    using Base::prefixExpertCount;
    using Base::SplitCore;
    using Base::topkIds;
    using Base::totalExpertCount;

public:
    using Base::Base;

    // workspaceAddr 指向当前通信批的计数槽；xActiveMaskAddr 已偏移到本批起点。
    // 各 AIV 只写自己的计数行，准备完本调度块内的各批后由调用方统一核间同步。
    CATLASS_DEVICE
    void PrepareCounts(AscendC::GlobalTensor<int32_t> const &gmTopkIds, int64_t rows, GM_ADDR workspaceAddr,
                       GM_ADDR xActiveMaskAddr)
    {
        hasXActiveMask = xActiveMaskAddr != nullptr;
        if (hasXActiveMask) {
            gmXActiveMask.SetGlobalBuffer(reinterpret_cast<__gm__ bool *>(xActiveMaskAddr));
        }
        int64_t tokenStartIdx = 0;
        int64_t tokenEndIdx = 0;
        int64_t numTokensCurCore = 0;
        SplitCore(rows, tokenStartIdx, tokenEndIdx, numTokensCurCore);
        AscendC::DataCopyExtParams topkCopyParams{
            1, static_cast<uint32_t>(numTokensCurCore * params_.numTopk * sizeof(int32_t)), 0, 0, 0};
        WriteHistogram(gmTopkIds, workspaceAddr, tokenStartIdx, numTokensCurCore, topkCopyParams);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // 读取已准备好的当前批计数，发布总数并完成本批重排和行索引写回。
    CATLASS_DEVICE void RunPrepared(AscendC::GlobalTensor<ElementSrc> const &gmX,
                                    AscendC::GlobalTensor<int32_t> const &gmTopkIds,
                                    AscendC::GlobalTensor<ElementDst> &gmExpandX,
                                    AscendC::GlobalTensor<int32_t> &gmExpandRowIdx,
                                    AscendC::GlobalTensor<int32_t> &gmTokenPerExpert, GM_ADDR workspaceAddr,
                                    GM_ADDR xActiveMaskAddr = nullptr)
    {
        const int64_t numTokens = params_.numTokens;
        const int64_t numTopk = params_.numTopk;
        hasXActiveMask = (xActiveMaskAddr != nullptr);
        if (hasXActiveMask) {
            gmXActiveMask.SetGlobalBuffer(reinterpret_cast<__gm__ bool *>(xActiveMaskAddr));
        }
        InitCoreIndex();

        int64_t tokenStartIdx = 0;
        int64_t tokenEndIdx = 0;
        int64_t numTokensCurCore = 0;
        SplitCore(numTokens, tokenStartIdx, tokenEndIdx, numTokensCurCore);
        AscendC::DataCopyExtParams topkCopyParams{
            1, static_cast<uint32_t>(numTokensCurCore * numTopk * sizeof(int32_t)), 0, 0, 0};
        PublishPreparedCounts(gmTopkIds, gmTokenPerExpert, workspaceAddr, tokenStartIdx, topkCopyParams);
        BuildScatterOffsets();
        this->template PermuteTokens<!std::is_same_v<ElementDst, bfloat16_t>>(tokenStartIdx, tokenEndIdx, gmX,
                                                                              gmExpandX);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(gmExpandRowIdx[tokenStartIdx * numTopk], expandRowIdx, topkCopyParams);
        AscendC::SyncAll<true>();
    }

private:
    CATLASS_DEVICE
    void WriteHistogram(AscendC::GlobalTensor<int32_t> const &gmTopkIds, GM_ADDR workspaceAddr, int64_t tokenStartIdx,
                        int64_t numTokensCurCore, AscendC::DataCopyExtParams &topkCopyParams)
    {
        const int64_t numTopk = params_.numTopk;
        const int64_t numExperts = params_.numExperts;
        AscendC::Duplicate<int32_t>(coreExpertCount, 0, params_.alignedNumExperts);
        AscendC::DataCopyPadExtParams<int32_t> topkPadParams{false, 0, 0, 0};
        AscendC::DataCopyPad(topkIds, gmTopkIds[tokenStartIdx * numTopk], topkCopyParams, topkPadParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int64_t t = 0; t < numTokensCurCore; ++t) {
            if (hasXActiveMask && !gmXActiveMask.GetValue(tokenStartIdx + t)) {
                continue;
            }
            for (int64_t k = 0; k < numTopk; ++k) {
                int32_t e = topkIds.GetValue(t * numTopk + k);
                if (e >= 0 && e < numExperts) {
                    coreExpertCount.SetValue(e, coreExpertCount.GetValue(e) + 1);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<int32_t> expertCountPerCore;
        // 每行为一个 AIV 的各专家计数，汇总阶段读取同批其他 AIV 的行。
        expertCountPerCore.SetGlobalBuffer((__gm__ int32_t *)(workspaceAddr));
        AscendC::DataCopy(expertCountPerCore[coreIdx * params_.alignedNumExperts], coreExpertCount,
                          params_.alignedNumExperts);
    }

    CATLASS_DEVICE
    void PublishPreparedCounts(AscendC::GlobalTensor<int32_t> const &gmTopkIds,
                               AscendC::GlobalTensor<int32_t> &gmTokenPerExpert, GM_ADDR workspaceAddr,
                               int64_t tokenStartIdx, AscendC::DataCopyExtParams &topkCopyParams)
    {
        // 准备其他批计数会复用 UB，重排前重新加载当前批的 TopK 专家 ID。
        AscendC::DataCopyPad(topkIds, gmTopkIds[tokenStartIdx * params_.numTopk], topkCopyParams, {});
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> expertCountPerCore;
        expertCountPerCore.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceAddr));

        AscendC::Duplicate<int32_t>(prefixExpertCount, 0, params_.alignedNumExperts);
        AscendC::PipeBarrier<PIPE_V>();
        AccumulateExpertCount(prefixExpertCount, expertCountPerCore, 0, coreIdx);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(totalExpertCount, prefixExpertCount, params_.alignedNumExperts);
        AscendC::PipeBarrier<PIPE_V>();
        AccumulateExpertCount(totalExpertCount, expertCountPerCore, coreIdx, coreNum);

        // 各核使用前序核计数确定自己的写入偏移；全卡总计数由 0 号核写回一次。
        if (coreIdx == 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams countCopyParams{1, params_.alignedNumExpertsBytes, 0, 0, 0};
            AscendC::DataCopyPad(gmTokenPerExpert, totalExpertCount, countCopyParams);
        }
        // 核间同步同时等向量累加完成，再由标量指令构造散射偏移。
        AscendC::SyncAll<true>();
    }
};

}  // namespace MoePermute

#endif  // MC2_MOE_PERMUTE_PROLOGUE_HPP
