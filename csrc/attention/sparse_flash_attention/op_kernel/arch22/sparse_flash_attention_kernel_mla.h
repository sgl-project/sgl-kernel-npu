/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_attention_kernel_mla.h
 * \brief
 */

#ifndef SPARSE_FLASH_ATTENTION_KERNEL_MLA_H
#define SPARSE_FLASH_ATTENTION_KERNEL_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../sparse_flash_attention_common.h"
#include "sparse_flash_attention_service_cube_mla.h"
#include "sparse_flash_attention_service_vector_mla.h"

using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用Bngs1Param临时存放B、N、S1轴相关的信息；同时减少重复计算
struct TempLoopInfo {
    uint32_t bn2IdxInCurCore = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint64_t s2BasicSizeTail = 0U;  // S2方向循环的尾基本块大小
    uint32_t s2LoopTimes = 0U;  // S2方向循环的总次数，无论TND还是BXXD都是等于实际次数，不用减1
    uint64_t curActualSeqLen = 0ULL;
    uint64_t curActualSeqLenOri = 0ULL;
    bool curActSeqLenIsZero = false;
    int32_t nextTokensPerBatch = 0;

    uint64_t actS1Size = 1ULL;  // TND场景下当前Batch循环处理的S1轴的大小
    uint64_t actQPrefixSum = 0ULL;
    uint64_t actKVPrefixSum = 0ULL;
    uint32_t tndCoreStartKVSplitPos;
    bool tndIsS2SplitCore;

    uint32_t gS1Idx = 0U;
    uint64_t mBasicSizeTail = 0U;  // gS1方向循环的尾基本块大小
};

template <typename SFAT>
class SparseFlashAttentionMla
{
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using Q_T = typename SFAT::queryType;
    using KV_T = typename SFAT::kvType;
    using OUT_T = typename SFAT::outputType;
    using Q_ROPE_T = Q_T;
    using K_ROPE_T = KV_T;
    using UPDATE_T = T;
    using MM1_OUT_T = T;
    using MM2_OUT_T = T;

    __aicore__ inline SparseFlashAttentionMla(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *sparseIndices, __gm__ uint8_t *actualSeqLengthsQ,
                                __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable, __gm__ uint8_t *queryRope,
                                __gm__ uint8_t *keyRope, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                __gm__ uint8_t *softmaxSum, __gm__ uint8_t *workspace,
                                const __gm__ SparseFlashAttentionTilingDataMla *__restrict tiling,
                                __gm__ uint8_t *gmTiling, TPipe *tPipe);

    __aicore__ inline void Process();

private:
    static constexpr bool PAGE_ATTENTION = SFAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SFAT::templateMode;
    static constexpr bool FLASH_DECODE = SFAT::flashDecode;
    static constexpr bool HAS_ROPE = SFAT::hasRope;
    static constexpr SFA_LAYOUT LAYOUT_T = SFAT::layout;
    static constexpr SFA_LAYOUT KV_LAYOUT_T = SFAT::kvLayout;

    static constexpr uint32_t PRELOAD_NUM = 2;
    static constexpr uint32_t N_BUFFER_M_BASIC_SIZE = 256;
    static constexpr uint32_t SFA_PRELOAD_TASK_CACHE_SIZE = 3;

    static constexpr uint32_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint32_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint32_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint32_t SYNC_C2_V2_FLAG = 9;
    static constexpr uint32_t SYNC_C2_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_NUPDATE_C2_FLAG = 5;

    static constexpr uint64_t SYNC_MM2RES_BUF1_FLAG = 10;
    static constexpr uint64_t SYNC_MM2RES_BUF2_FLAG = 11;
    static constexpr uint64_t SYNC_FDOUTPUT_BUF_FLAG = 12;

    static constexpr uint32_t BLOCK_ELEMENT_NUM = SFAVectorService<SFAT>::BYTE_BLOCK / sizeof(T);

    static constexpr uint64_t kvHeadNum = 1ULL;
    static constexpr uint64_t headDim = 512ULL;
    static constexpr uint64_t headDimAlign = 512ULL;
    static constexpr uint64_t headDimRope = HAS_ROPE ? 64ULL : 0ULL;
    static constexpr uint64_t kKvMergeHeadStride = HAS_ROPE ? 576ULL : 512ULL;
    static constexpr uint64_t kS2WorkspaceStride = 544ULL;
    static constexpr uint64_t kS2TailAbsorbMax = 32ULL;
    static constexpr uint32_t msdIterNum = 2U;

    __aicore__ inline bool CanAbsorbS2Tail() const
    {
        return (TEMPLATE_MODE == V_TEMPLATE) && (constInfo.mBaseSize <= 64U) && (constInfo.s2BaseSize == 512U);
    }

    __aicore__ inline uint32_t CalcS2SplitNum(uint64_t curActualSeqLen) const
    {
        if (curActualSeqLen == 0ULL) {
            return 0U;
        }
        if (likely(constInfo.s2BaseSize == 512ULL)) {
            uint32_t splitNum = static_cast<uint32_t>((curActualSeqLen + 511ULL) >> 9);
            if (CanAbsorbS2Tail() && curActualSeqLen > 512ULL) {
                uint64_t rem = curActualSeqLen & 511ULL;
                if (rem > 0ULL && rem <= kS2TailAbsorbMax) {
                    splitNum -= 1U;
                }
            }
            return splitNum;
        }
        uint32_t splitNum =
            static_cast<uint32_t>((curActualSeqLen + constInfo.s2BaseSize - 1ULL) / constInfo.s2BaseSize);
        if (CanAbsorbS2Tail() && curActualSeqLen > constInfo.s2BaseSize) {
            uint64_t rem = curActualSeqLen % constInfo.s2BaseSize;
            if (rem > 0ULL && rem <= kS2TailAbsorbMax) {
                splitNum -= 1U;
            }
        }
        return splitNum;
    }

    static constexpr uint32_t dbWorkspaceRatio = PRELOAD_NUM;

    const __gm__ SparseFlashAttentionTilingDataMla *__restrict tilingData = nullptr;

    TPipe *pipe = nullptr;

    uint64_t mSizeVStart = 0ULL;
    int64_t threshold = 0;
    uint64_t topKBaseOffset = 0ULL;
    uint64_t s2BatchBaseOffset = 0;
    uint64_t tensorACoreOffset = 0ULL;
    uint64_t tensorBCoreOffset = 0ULL;
    uint64_t tensorARopeCoreOffset = 0ULL;
    uint64_t tensorBRopeCoreOffset = 0ULL;
    uint64_t tensorBOffset = 0ULL;
    uint64_t attenOutOffset = 0ULL;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    uint32_t usedCoreNum = 0U;

    __gm__ uint8_t *keyPtr = nullptr;
    __gm__ uint8_t *valuePtr = nullptr;

    ConstInfo constInfo{};
    TempLoopInfo tempLoopInfo{};

    SFAMatmulService<SFAT> matmulService;
    SFAVectorService<SFAT> vectorService;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<Q_ROPE_T> qRopeGm;
    GlobalTensor<K_ROPE_T> kRopeGm;

    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;
    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<int32_t> topKGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;

    // workspace
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;

    GlobalTensor<int32_t> mm2ResInt32Gm;
    GlobalTensor<UPDATE_T> vec2ResGm;

    GlobalTensor<T> accumOutGm;
    GlobalTensor<T> lseSumFdGm;
    GlobalTensor<T> lseMaxFdGm;

    GlobalTensor<T> lseSumFaGm;
    GlobalTensor<T> lseMaxFaGm;

    // ================================Init functions===================================
    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths);
    __aicore__ inline void InitOutputSingleCore();
    // ================================Process functions================================
    __aicore__ inline void ProcessBalance();
    __aicore__ inline void PreloadPipeline(uint32_t loop, uint64_t s2Start, uint64_t s2LoopIdx,
                                           RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE], uint32_t &curTopKIdx,
                                           uint64_t &curOffsetInSparseBlock);
    // ================================Offset Calc=====================================
    __aicore__ inline void GetActualSeqLen(uint32_t bIdx, uint32_t s1Idx = 0);
    __aicore__ inline void GetSparseActualSeqLen(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
    __aicore__ inline void CalcSinnerTopKBegin(RunInfo &info, uint32_t &curTopKIdx, uint64_t &curOffsetInSparseBlock);
    __aicore__ inline void UpdateInnerLoopCond();
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
    __aicore__ inline void CalcParams(uint32_t loop, uint64_t s2Start, uint32_t s2LoopIdx, RunInfo &info);
    __aicore__ inline void GetAxisStartIdx(uint32_t bN2EndPrev, uint32_t gS1EndPrev, uint32_t s2EndPrev);
    __aicore__ inline uint64_t GetBalanceActualSeqLengths(GlobalTensor<int32_t> &actualSeqLengths, uint32_t bIdx);
    __aicore__ inline uint32_t GetActualSeqLenKV(uint32_t bIdx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx);
    __aicore__ inline void UpdateInner(uint32_t &s2End, uint32_t &curS2End, uint32_t s1Idx, bool isEnd);
    __aicore__ inline void GetPreNextTokensLeftUp();
    // ================================Mm1==============================================
    __aicore__ inline void ComputeMm1(const RunInfo &info);
    // ================================Mm2==============================================
    __aicore__ inline void ComputeMm2(const RunInfo &info);
    __aicore__ inline void Bmm2DataCopyOut(uint64_t attenOutOffset, LocalTensor<OUT_T> &attenOutUb, uint32_t startRow,
                                           uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
};

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitTilingData()
{
    usedCoreNum = tilingData->singleCoreParams.usedCoreNum;
    constInfo.splitKVNum = tilingData->splitKVParams.s2;
    constInfo.mmResUbSize = tilingData->singleCoreTensorSize.mmResUbSize;
    constInfo.bmm2ResUbSize = tilingData->singleCoreTensorSize.bmm2ResUbSize;
    constInfo.vec1ResUbSize = constInfo.mmResUbSize * msdIterNum;

    constInfo.batchSize = tilingData->baseParams.batchSize;
    constInfo.qHeadNum = constInfo.gSize = tilingData->baseParams.nNumOfQInOneGroup;
    constInfo.kvSeqSize = tilingData->baseParams.seqSize;
    constInfo.qSeqSize = tilingData->baseParams.qSeqSize;
    constInfo.maxBlockNumPerBatch = tilingData->baseParams.maxBlockNumPerBatch;
    constInfo.kvCacheBlockSize = tilingData->baseParams.blockSize;
    constInfo.outputLayout = static_cast<SFA_LAYOUT>(tilingData->baseParams.outputLayout);
    constInfo.mBaseSize = tilingData->innerSplitParams.mBaseSize;
    constInfo.s2BaseSize = tilingData->innerSplitParams.s2BaseSize;
    constInfo.kvHeadNum = kvHeadNum;
    constInfo.headDim = headDim;
    constInfo.headDimRope = headDimRope;
    constInfo.sparseBlockSize = tilingData->baseParams.sparseBlockSize;
    constInfo.sparseBlockCount = tilingData->baseParams.sparseBlockCount;
    constInfo.sparseMode = tilingData->baseParams.sparseMode;
    constInfo.preTokens = tilingData->baseParams.preTokens;
    constInfo.nextTokens = tilingData->baseParams.nextTokens;
    constInfo.attentionMode = tilingData->baseParams.attentionMode;
    constInfo.returnSoftmaxLse = tilingData->baseParams.returnSoftmaxLse;

    constInfo.preLoadNum = PRELOAD_NUM;
    constInfo.nBufferMBaseSize = N_BUFFER_M_BASIC_SIZE;
    constInfo.syncV0C1 = SYNC_V0_C1_FLAG;
    constInfo.syncC1V1 = SYNC_C1_V1_FLAG;
    constInfo.syncV1C2 = SYNC_V1_C2_FLAG;
    constInfo.syncC2V2 = SYNC_C2_V2_FLAG;
    constInfo.syncC2V1 = SYNC_C2_V1_FLAG;
    constInfo.syncV1NupdateC2 = SYNC_V1_NUPDATE_C2_FLAG;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        vectorService.InitBuffers(pipe);
    } else {
        matmulService.InitBuffers(pipe);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                       __gm__ uint8_t *actualSeqLengths)
{
    constInfo.actualLenDimsQ = tilingData->baseParams.actualLenDimsQ;
    constInfo.actualLenDimsKV = tilingData->baseParams.actualLenDimsKV;
    if (constInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengths, constInfo.actualLenDimsKV);
    }
    if (constInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ, constInfo.actualLenDimsQ);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if (constInfo.outputLayout == SFA_LAYOUT::TND) {
        uint32_t tBase = bIdx == 0 ? 0 : actualSeqLengthsQGm.GetValue(bIdx - 1);
        uint32_t s1Count = tempLoopInfo.actS1Size;

        uint64_t attenOutOffset = (tBase + s1Idx) * kvHeadNum * constInfo.gSize * headDim +  // T轴、s1轴偏移
                                  n2Idx * constInfo.gSize * headDim;                         // N2轴偏移
        matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], constInfo.gSize * headDim, 0);
        if (constInfo.returnSoftmaxLse) {
            uint64_t softmaxSumOffset =
                n2Idx * actualSeqLengthsQGm.GetValue(constInfo.batchSize - 1) * constInfo.gSize +
                (tBase + s1Idx) * constInfo.gSize;
            uint64_t softmaxMaxOffset = softmaxSumOffset;
            matmul::InitOutput<T>(softmaxSumGm[softmaxSumOffset], constInfo.gSize, 0);
            matmul::InitOutput<T>(softmaxMaxGm[softmaxMaxOffset], constInfo.gSize, 0);
        }
    } else if (constInfo.outputLayout == SFA_LAYOUT::BSND) {
        uint64_t attenOutOffset = bIdx * constInfo.qSeqSize * kvHeadNum * constInfo.gSize * headDim +
                                  s1Idx * kvHeadNum * constInfo.gSize * headDim +  // B轴、S1轴偏移
                                  n2Idx * constInfo.gSize * headDim;               // N2轴偏移
        matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], constInfo.gSize * headDim, 0);
        if (constInfo.returnSoftmaxLse) {
            uint64_t softmaxSumOffset = bIdx * kvHeadNum * constInfo.qSeqSize * constInfo.gSize +
                                        n2Idx * constInfo.qSeqSize * constInfo.gSize + s1Idx * constInfo.gSize;
            uint64_t softmaxMaxOffset = softmaxSumOffset;
            matmul::InitOutput<T>(softmaxSumGm[softmaxSumOffset], constInfo.gSize, 0);
            matmul::InitOutput<T>(softmaxMaxGm[softmaxMaxOffset], constInfo.gSize, 0);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitOutputSingleCore()
{
    uint32_t coreNum = GetBlockNum();
    if (coreNum != 0) {
        uint64_t totalOutputSize = constInfo.batchSize * constInfo.qHeadNum * constInfo.qSeqSize * constInfo.headDim;
        uint64_t singleCoreSize = (totalOutputSize + (2 * coreNum) - 1) / (2 * coreNum);  // 2 means c:v = 1:2
        uint64_t tailSize = totalOutputSize - tmpBlockIdx * singleCoreSize;
        uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (tmpBlockIdx * singleCoreSize < totalOutputSize && singleInitOutputSize > 0) {
            matmul::InitOutput<OUT_T>(attentionOutGm[tmpBlockIdx * singleCoreSize], singleInitOutputSize, 0);
        }
        if (constInfo.returnSoftmaxLse) {
            uint64_t totalReturnSoftmaxSize =
                constInfo.batchSize * constInfo.kvHeadNum * constInfo.qSeqSize * constInfo.gSize;
            uint64_t singleCoreReturnSoftmaxSize = (totalReturnSoftmaxSize + (2 * coreNum) - 1) / (2 * coreNum);
            uint64_t tailReturnSoftmaxSize = totalReturnSoftmaxSize - tmpBlockIdx * singleCoreReturnSoftmaxSize;
            uint64_t singleInitReturnSoftmaxSize = tailReturnSoftmaxSize < singleCoreReturnSoftmaxSize
                                                       ? tailReturnSoftmaxSize
                                                       : singleCoreReturnSoftmaxSize;
            if (tmpBlockIdx * singleCoreReturnSoftmaxSize < totalReturnSoftmaxSize && singleInitReturnSoftmaxSize > 0) {
                matmul::InitOutput<T>(softmaxSumGm[tmpBlockIdx * singleCoreReturnSoftmaxSize],
                                      singleInitReturnSoftmaxSize, 0);
                matmul::InitOutput<T>(softmaxMaxGm[tmpBlockIdx * singleCoreReturnSoftmaxSize],
                                      singleInitReturnSoftmaxSize, 0);
            }
        }
        SyncAll();
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetActualSeqLen(uint32_t bIdx, uint32_t s1Idx)
{
    tempLoopInfo.curActualSeqLenOri = GetActualSeqLenKV(bIdx);
    tempLoopInfo.actS1Size = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx);
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        tempLoopInfo.actQPrefixSum = (bIdx == 0) ? 0ULL : static_cast<uint64_t>(actualSeqLengthsQGm.GetValue(bIdx - 1));
    } else {
        tempLoopInfo.actQPrefixSum = static_cast<uint64_t>(bIdx) * constInfo.qSeqSize;
    }
    if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
        tempLoopInfo.actKVPrefixSum =
            (bIdx == 0) ? 0ULL : static_cast<uint64_t>(actualSeqLengthsKVGm.GetValue(bIdx - 1));
    } else {
        tempLoopInfo.actKVPrefixSum = static_cast<uint64_t>(bIdx) * constInfo.kvSeqSize;
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetSparseActualSeqLen(uint32_t bIdx, uint32_t s1Idx,
                                                                            uint32_t n2Idx)
{
    if (tempLoopInfo.nextTokensPerBatch < 0 && s1Idx < (-tempLoopInfo.nextTokensPerBatch)) {  // 存在行无效
        tempLoopInfo.curActualSeqLen = 0;
        return;
    }
    int64_t threshold = tempLoopInfo.curActualSeqLenOri;
    if (constInfo.sparseMode == 3) {
        threshold = static_cast<int64_t>(tempLoopInfo.nextTokensPerBatch) + s1Idx + 1;
    }

    tempLoopInfo.curActualSeqLen = (constInfo.sparseBlockCount * constInfo.sparseBlockSize > threshold)
                                       ? threshold
                                       : constInfo.sparseBlockCount * constInfo.sparseBlockSize;
}

template <typename SFAT>
__aicore__ inline uint32_t SparseFlashAttentionMla<SFAT>::GetActualSeqLenKV(uint32_t bIdx)
{
    if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
        if (bIdx > 0) {
            return actualSeqLengthsKVGm.GetValue(bIdx) - actualSeqLengthsKVGm.GetValue(bIdx - 1);
        } else if (bIdx == 0) {
            return actualSeqLengthsKVGm.GetValue(0);
        } else {
            return 0;
        }
    } else {
        if (constInfo.actualLenDimsKV == 0) {
            return constInfo.kvSeqSize;
        } else if (constInfo.actualLenDimsKV == 1) {
            return actualSeqLengthsKVGm.GetValue(0);
        } else {
            return actualSeqLengthsKVGm.GetValue(bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if ASCEND_IS_AIV {
        InitAllZeroOutput(bIdx, s1Idx, n2Idx);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetPreNextTokensLeftUp()
{
    if (constInfo.sparseMode == 3) {
        tempLoopInfo.nextTokensPerBatch =
            static_cast<int32_t>(tempLoopInfo.curActualSeqLenOri) - static_cast<int32_t>(tempLoopInfo.actS1Size);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::UpdateInnerLoopCond()
{
    if ((tempLoopInfo.curActualSeqLen == 0) || (tempLoopInfo.actS1Size == 0)) {
        tempLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    tempLoopInfo.curActSeqLenIsZero = false;
    tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * constInfo.gSize) % constInfo.mBaseSize;
    tempLoopInfo.mBasicSizeTail =
        (tempLoopInfo.mBasicSizeTail == 0) ? constInfo.mBaseSize : tempLoopInfo.mBasicSizeTail;
    tempLoopInfo.s2LoopTimes = 0;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::UpdateInner(uint32_t &s2End, uint32_t &curS2End, uint32_t s1Idx,
                                                                  bool isEnd)
{
    uint32_t s1BaseSize = 1;
    int64_t s1Offset = s1BaseSize * s1Idx;
    int64_t s2LastToken = Min(s1Offset + tempLoopInfo.nextTokensPerBatch + s1BaseSize, tempLoopInfo.curActualSeqLenOri);
    s2LastToken = Min(constInfo.sparseBlockSize * constInfo.sparseBlockCount, s2LastToken);
    curS2End = (s2LastToken + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    tempLoopInfo.s2LoopTimes = isEnd ? constInfo.s2End + 1 : curS2End;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *sparseIndices,
    __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
    __gm__ uint8_t *softmaxSum, __gm__ uint8_t *workspace,
    const __gm__ SparseFlashAttentionTilingDataMla *__restrict tiling, __gm__ uint8_t *gmTiling, TPipe *tPipe)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx();  // vec:0-47
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx();  // cube:0-23
        aiCoreIdx = tmpBlockIdx;
    }

    // init tiling data
    tilingData = tiling;

    InitTilingData();
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengths);

    // 初始化计算参数
    InitCalcParamsEach();
    pipe = tPipe;
    keyPtr = key;
    valuePtr = value;

    // init global buffer
    queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
    keyGm.SetGlobalBuffer((__gm__ KV_T *)keyPtr);
    valueGm.SetGlobalBuffer((__gm__ KV_T *)valuePtr);
    qRopeGm.SetGlobalBuffer((__gm__ Q_ROPE_T *)queryRope);
    kRopeGm.SetGlobalBuffer((__gm__ K_ROPE_T *)keyRope);

    attentionOutGm.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);
    softmaxMaxGm.SetGlobalBuffer((__gm__ T *)softmaxMax);
    softmaxSumGm.SetGlobalBuffer((__gm__ T *)softmaxSum);
    if ASCEND_IS_AIV {
        if (constInfo.needInit && LAYOUT_T != SFA_LAYOUT::TND) {
            InitOutputSingleCore();
        }
    }

    if constexpr (PAGE_ATTENTION) {
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
    }
    topKGm.SetGlobalBuffer((__gm__ int32_t *)sparseIndices);

    // workspace 内存排布
    // |Q--|mm1ResGm(存S)|vec1ResGm(存A1,A2)|mm2ResGm(存O)|vec2ResGm
    // |Core0_Q1-Core0_Q2-Core1_Q1-Core1_Q2....Core32_Q1-Core32_Q2|Core0_mmRes
    uint64_t offset = 0;
    mm1ResGm.SetGlobalBuffer(
        (__gm__ MM1_OUT_T *)(workspace + offset +
                             aiCoreIdx * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(MM1_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(MM1_OUT_T);

    vec1ResGm.SetGlobalBuffer(
        (__gm__ KV_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(KV_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(KV_T);

    mm2ResGm.SetGlobalBuffer(
        (__gm__ MM2_OUT_T *)(workspace + offset +
                             aiCoreIdx * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(MM2_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(MM2_OUT_T);
    mm2ResInt32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mm2ResGm.GetPhyAddr(0)));

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        // s2  d+rope bufNum
        kvMergeGm_.SetGlobalBuffer(
            (__gm__ KV_T *)(workspace + offset +
                            aiCoreIdx * kS2WorkspaceStride * kKvMergeHeadStride * 4 * sizeof(KV_T)));
        offset += GetBlockNum() * kS2WorkspaceStride * kKvMergeHeadStride * 4 * sizeof(KV_T);

        kvValidSizeGm_.SetGlobalBuffer(
            (__gm__ int32_t *)(workspace + offset + (aiCoreIdx * 2) * 128 * 4 * sizeof(int32_t)));
    }

    if constexpr (FLASH_DECODE) {
        accumOutGm.SetGlobalBuffer((__gm__ float *)(workspace + offset));
        offset = offset + tilingData->splitKVParams.accumOutSize * sizeof(float);
        lseSumFdGm.SetGlobalBuffer((__gm__ float *)(workspace + offset));
        lseMaxFdGm.SetGlobalBuffer((__gm__ float *)(workspace + offset) + tilingData->splitKVParams.logSumExpSize / 2);
        offset = offset + tilingData->splitKVParams.logSumExpSize * sizeof(float);
    }

    if ASCEND_IS_AIV {
        vectorService.InitParams(constInfo, tilingData);
        vectorService.InitMm2ResInt32GmGlobalTensor(mm2ResInt32Gm);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            vectorService.InitVec0GlobalTensor(kvValidSizeGm_, kvMergeGm_, kRopeGm, keyGm, blockTableGm);
        }
        vectorService.InitVec1GlobalTensor(mm1ResGm, vec1ResGm, actualSeqLengthsQGm, actualSeqLengthsKVGm, lseMaxFdGm,
                                           lseSumFdGm, topKGm, softmaxMaxGm, softmaxSumGm);
        vectorService.InitVec2GlobalTensor(accumOutGm, vec2ResGm, mm2ResGm, attentionOutGm);
    }

    if ASCEND_IS_AIC {
        matmulService.InitParams(constInfo);
        matmulService.InitMm1GlobalTensor(queryGm, qRopeGm, keyGm, kRopeGm, mm1ResGm);
        matmulService.InitMm2GlobalTensor(vec1ResGm, valueGm, mm2ResGm, attentionOutGm);
        matmulService.InitPageAttentionInfo(kvMergeGm_, blockTableGm, topKGm, constInfo.kvCacheBlockSize,
                                            constInfo.maxBlockNumPerBatch);
    }
    // 要在InitParams之后执行
    if (pipe != nullptr) {
        InitBuffers();
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitCalcParamsEach()
{
    // Causal-weighted core partitioning by per-token s2 split count
    const uint32_t coreNum = GetBlockNum();
    const uint32_t currCoreIdx = aiCoreIdx;
    if (constInfo.sparseMode != 3) {
        uint64_t totalTokens = 0ULL;
        for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; bIdx++) {
            uint32_t actBatchS1 = static_cast<uint32_t>(GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx));
            if (actBatchS1 < constInfo.qSeqSize) {
                constInfo.needInit = true;
            }
            totalTokens += static_cast<uint64_t>(actBatchS1);
        }
        totalTokens *= constInfo.kvHeadNum;
        if (totalTokens == 0ULL || coreNum == 0U || currCoreIdx >= coreNum) {
            usedCoreNum = 0U;
            return;
        }
        const uint64_t avgTokens =
            (totalTokens + static_cast<uint64_t>(coreNum) - 1ULL) / static_cast<uint64_t>(coreNum);
        const uint64_t coreStartTok = static_cast<uint64_t>(currCoreIdx) * avgTokens;
        if (coreStartTok >= totalTokens) {
            usedCoreNum = currCoreIdx;
            return;
        }
        uint64_t coreEndTok = coreStartTok + avgTokens;
        if (coreEndTok > totalTokens) {
            coreEndTok = totalTokens;
        }
        uint64_t cumTok = 0ULL;
        bool hasWork = false;
        uint32_t startBN2 = 0U;
        uint32_t startGS1 = 0U;
        uint32_t endBN2 = 0U;
        uint32_t endGS1 = 0U;
        for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kvHeadNum; bN2Idx++) {
            uint32_t bIdx = bN2Idx / constInfo.kvHeadNum;
            uint32_t actBatchS1 = static_cast<uint32_t>(GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx));
            if (actBatchS1 == 0U) {
                continue;
            }
            uint64_t batchTok = static_cast<uint64_t>(actBatchS1);
            if (cumTok + batchTok > coreStartTok && cumTok < coreEndTok) {
                uint64_t firstOff = (coreStartTok <= cumTok) ? 0ULL : (coreStartTok - cumTok);
                uint64_t lastOff = coreEndTok - 1ULL - cumTok;
                if (lastOff >= batchTok) {
                    lastOff = batchTok - 1ULL;
                }
                if (firstOff <= lastOff) {
                    if (!hasWork) {
                        startBN2 = bN2Idx;
                        startGS1 = static_cast<uint32_t>(firstOff);
                        hasWork = true;
                    }
                    endBN2 = bN2Idx;
                    endGS1 = static_cast<uint32_t>(lastOff);
                }
            }
            cumTok += batchTok;
            if (cumTok >= coreEndTok) {
                break;
            }
        }
        if (!hasWork) {
            usedCoreNum = currCoreIdx;
            return;
        }
        constInfo.bN2Start = startBN2;
        constInfo.gS1Start = startGS1;
        constInfo.bN2End = endBN2;
        constInfo.gS1End = endGS1;
        constInfo.s2Start = 0U;
        constInfo.s2End = 0U;
        constInfo.coreStartKVSplitPos = 0U;
        return;
    }

    const uint64_t sparseMaxLen =
        static_cast<uint64_t>(constInfo.sparseBlockCount) * static_cast<uint64_t>(constInfo.sparseBlockSize);
    uint64_t totalWeight = 0ULL;
    uint64_t totalTokens = 0ULL;
    uint64_t firstTokW = 0ULL;
    bool hasVaryingWeight = false;

    for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; bIdx++) {
        uint32_t actBatchS1 = static_cast<uint32_t>(GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx));
        if (actBatchS1 < constInfo.qSeqSize) {
            constInfo.needInit = true;
        }
        if (actBatchS1 == 0U) {
            continue;
        }
        totalTokens += static_cast<uint64_t>(actBatchS1);
        uint64_t curKvOri = static_cast<uint64_t>(GetActualSeqLenKV(bIdx));
        if (constInfo.sparseMode == 3) {
            int64_t nextTok = static_cast<int64_t>(curKvOri) - static_cast<int64_t>(actBatchS1);
            int64_t firstSatOffset = static_cast<int64_t>(sparseMaxLen) - (nextTok + 1LL);
            if (firstSatOffset <= 0LL) {
                uint32_t w = CalcS2SplitNum(sparseMaxLen);
                uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
                if (firstTokW == 0ULL) {
                    firstTokW = tokW;
                } else if (tokW != firstTokW) {
                    hasVaryingWeight = true;
                }
                totalWeight += static_cast<uint64_t>(actBatchS1) * tokW;
            } else {
                uint32_t rampEnd = (firstSatOffset >= static_cast<int64_t>(actBatchS1))
                                       ? actBatchS1
                                       : static_cast<uint32_t>(firstSatOffset);
                for (uint32_t s1GIdx = 0; s1GIdx < rampEnd; s1GIdx++) {
                    int64_t thr = nextTok + static_cast<int64_t>(s1GIdx) + 1LL;
                    uint64_t effKv = (thr <= 0LL) ? 0ULL : static_cast<uint64_t>(thr);
                    uint32_t w = CalcS2SplitNum(effKv);
                    uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
                    if (firstTokW == 0ULL) {
                        firstTokW = tokW;
                    } else if (tokW != firstTokW) {
                        hasVaryingWeight = true;
                    }
                    totalWeight += tokW;
                }
                if (rampEnd < actBatchS1) {
                    uint32_t w = CalcS2SplitNum(sparseMaxLen);
                    uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
                    if (firstTokW == 0ULL) {
                        firstTokW = tokW;
                    } else if (tokW != firstTokW) {
                        hasVaryingWeight = true;
                    }
                    totalWeight += static_cast<uint64_t>(actBatchS1 - rampEnd) * tokW;
                }
            }
        } else {
            uint64_t effKv = (curKvOri > sparseMaxLen) ? sparseMaxLen : curKvOri;
            uint32_t w = CalcS2SplitNum(effKv);
            uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
            if (firstTokW == 0ULL) {
                firstTokW = tokW;
            } else if (tokW != firstTokW) {
                hasVaryingWeight = true;
            }
            totalWeight += static_cast<uint64_t>(actBatchS1) * tokW;
        }
    }
    totalWeight *= constInfo.kvHeadNum;
    totalTokens *= constInfo.kvHeadNum;

    if (totalWeight == 0ULL || totalTokens == 0ULL || coreNum == 0U || currCoreIdx >= coreNum) {
        usedCoreNum = 0U;
        return;
    }

    bool hasWork = false;
    uint32_t startBN2 = 0U;
    uint32_t startGS1 = 0U;
    uint32_t endBN2 = 0U;
    uint32_t endGS1 = 0U;

    if (!hasVaryingWeight) {
        const uint64_t avgTokens =
            (totalTokens + static_cast<uint64_t>(coreNum) - 1ULL) / static_cast<uint64_t>(coreNum);
        const uint64_t coreStartTok = static_cast<uint64_t>(currCoreIdx) * avgTokens;
        if (coreStartTok >= totalTokens) {
            usedCoreNum = currCoreIdx;
            return;
        }
        uint64_t coreEndTok = coreStartTok + avgTokens;
        if (coreEndTok > totalTokens) {
            coreEndTok = totalTokens;
        }
        uint64_t cumTok = 0ULL;
        for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kvHeadNum; bN2Idx++) {
            uint32_t bIdx = bN2Idx / constInfo.kvHeadNum;
            uint32_t actBatchS1 = static_cast<uint32_t>(GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx));
            if (actBatchS1 == 0U) {
                continue;
            }
            uint64_t batchTok = static_cast<uint64_t>(actBatchS1);
            if (cumTok + batchTok > coreStartTok && cumTok < coreEndTok) {
                uint64_t firstOff = (coreStartTok <= cumTok) ? 0ULL : (coreStartTok - cumTok);
                uint64_t lastOff = coreEndTok - 1ULL - cumTok;
                if (lastOff >= batchTok) {
                    lastOff = batchTok - 1ULL;
                }
                if (firstOff <= lastOff) {
                    if (!hasWork) {
                        startBN2 = bN2Idx;
                        startGS1 = static_cast<uint32_t>(firstOff);
                        hasWork = true;
                    }
                    endBN2 = bN2Idx;
                    endGS1 = static_cast<uint32_t>(lastOff);
                }
            }
            cumTok += batchTok;
            if (cumTok >= coreEndTok) {
                break;
            }
        }
    } else {
        const uint64_t coreStartW = (totalWeight * static_cast<uint64_t>(currCoreIdx)) / static_cast<uint64_t>(coreNum);
        const uint64_t coreEndW =
            (totalWeight * static_cast<uint64_t>(currCoreIdx + 1U)) / static_cast<uint64_t>(coreNum);
        if (coreStartW >= coreEndW) {
            usedCoreNum = currCoreIdx;
            return;
        }

        uint64_t cumW = 0ULL;
        for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kvHeadNum; bN2Idx++) {
            uint32_t bIdx = bN2Idx / constInfo.kvHeadNum;
            uint32_t actBatchS1 = static_cast<uint32_t>(GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx));
            if (actBatchS1 == 0U) {
                continue;
            }
            uint64_t curKvOri = static_cast<uint64_t>(GetActualSeqLenKV(bIdx));
            if (constInfo.sparseMode == 3) {
                int64_t nextTok = static_cast<int64_t>(curKvOri) - static_cast<int64_t>(actBatchS1);
                int64_t firstSatOffset = static_cast<int64_t>(sparseMaxLen) - (nextTok + 1LL);
                uint32_t rampEnd = 0U;
                if (firstSatOffset > 0LL) {
                    rampEnd = (firstSatOffset >= static_cast<int64_t>(actBatchS1))
                                  ? actBatchS1
                                  : static_cast<uint32_t>(firstSatOffset);
                }
                for (uint32_t s1GIdx = 0; s1GIdx < rampEnd; s1GIdx++) {
                    int64_t thr = nextTok + static_cast<int64_t>(s1GIdx) + 1LL;
                    uint64_t effKv = (thr <= 0LL) ? 0ULL : static_cast<uint64_t>(thr);
                    uint32_t w = CalcS2SplitNum(effKv);
                    uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
                    if (cumW >= coreStartW && cumW < coreEndW) {
                        if (!hasWork) {
                            startBN2 = bN2Idx;
                            startGS1 = s1GIdx;
                            hasWork = true;
                        }
                        endBN2 = bN2Idx;
                        endGS1 = s1GIdx;
                    }
                    cumW += tokW;
                    if (cumW >= coreEndW) {
                        break;
                    }
                }
                if (cumW < coreEndW && rampEnd < actBatchS1) {
                    uint32_t w = CalcS2SplitNum(sparseMaxLen);
                    uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
                    uint64_t satCount = static_cast<uint64_t>(actBatchS1 - rampEnd);
                    uint64_t satW = satCount * tokW;
                    if (cumW + satW > coreStartW && cumW < coreEndW) {
                        uint64_t firstOff = (coreStartW <= cumW) ? 0ULL : ((coreStartW - cumW + tokW - 1ULL) / tokW);
                        uint64_t lastOff = (coreEndW - 1ULL - cumW) / tokW;
                        if (lastOff >= satCount) {
                            lastOff = satCount - 1ULL;
                        }
                        if (firstOff <= lastOff) {
                            if (!hasWork) {
                                startBN2 = bN2Idx;
                                startGS1 = rampEnd + static_cast<uint32_t>(firstOff);
                                hasWork = true;
                            }
                            endBN2 = bN2Idx;
                            endGS1 = rampEnd + static_cast<uint32_t>(lastOff);
                        }
                    }
                    cumW += satW;
                }
            } else {
                uint64_t effKv = (curKvOri > sparseMaxLen) ? sparseMaxLen : curKvOri;
                uint32_t w = CalcS2SplitNum(effKv);
                uint64_t tokW = (w > 0U ? static_cast<uint64_t>(w) : 1ULL);
                uint64_t batchW = static_cast<uint64_t>(actBatchS1) * tokW;
                if (cumW + batchW > coreStartW && cumW < coreEndW) {
                    // First token idx where cumW + idx * tokW >= coreStartW
                    uint64_t firstIdx = (coreStartW <= cumW) ? 0ULL : ((coreStartW - cumW + tokW - 1ULL) / tokW);
                    // Last token idx where cumW + idx * tokW < coreEndW
                    uint64_t lastIdx = (coreEndW - 1ULL - cumW) / tokW;
                    if (lastIdx >= static_cast<uint64_t>(actBatchS1)) {
                        lastIdx = static_cast<uint64_t>(actBatchS1 - 1U);
                    }
                    if (firstIdx <= lastIdx) {
                        if (!hasWork) {
                            startBN2 = bN2Idx;
                            startGS1 = static_cast<uint32_t>(firstIdx);
                            hasWork = true;
                        }
                        endBN2 = bN2Idx;
                        endGS1 = static_cast<uint32_t>(lastIdx);
                    }
                }
                cumW += batchW;
            }
            if (cumW >= coreEndW) {
                break;
            }
        }
    }

    if (!hasWork) {
        usedCoreNum = currCoreIdx;
        return;
    }

    constInfo.bN2Start = startBN2;
    constInfo.gS1Start = startGS1;
    constInfo.bN2End = endBN2;
    constInfo.gS1End = endGS1;
    constInfo.s2Start = 0U;
    constInfo.s2End = 0U;
    constInfo.coreStartKVSplitPos = 0U;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::Bmm2DataCopyOut(uint64_t attenOutOffset,
                                                                      LocalTensor<OUT_T> &attenOutUb, uint32_t startRow,
                                                                      uint32_t dealRowCount, uint32_t columnCount,
                                                                      uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (SFAVectorService<SFAT>::BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[attenOutOffset + (mSizeVStart + startRow) * actualColumnCount], attenOutUb,
                dataCopyParams);
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::CalcParams(uint32_t loop, uint64_t s2Start, uint32_t s2LoopIdx,
                                                                 RunInfo &info)
{
    info.loop = loop;
    info.bIdx = tempLoopInfo.bIdx;
    info.gS1Idx = tempLoopInfo.gS1Idx;
    info.s2Idx = s2LoopIdx;
    info.curSInnerLoopTimes = tempLoopInfo.s2LoopTimes;

    info.tndIsS2SplitCore = tempLoopInfo.tndIsS2SplitCore;
    info.tndCoreStartKVSplitPos = tempLoopInfo.tndCoreStartKVSplitPos;
    info.isBmm2Output = false;

    info.actS1Size = tempLoopInfo.actS1Size;

    info.actMBaseSize = constInfo.mBaseSize;
    uint32_t remainedGS1Size = tempLoopInfo.actS1Size * constInfo.gSize - tempLoopInfo.gS1Idx;
    if (remainedGS1Size <= constInfo.mBaseSize && remainedGS1Size > 0) {
        info.actMBaseSize = tempLoopInfo.mBasicSizeTail;
    }

    info.isValid = s2LoopIdx < tempLoopInfo.s2LoopTimes;

    if ASCEND_IS_AIV {
        info.mSize = info.actMBaseSize;
        info.mSizeV = (info.mSize <= 16) ? info.mSize : (((info.mSize + 15) / 16 + 1) / 2 * 16);
        info.mSizeVStart = 0;
        if (tmpBlockIdx % 2 == 1) {
            info.mSizeVStart = info.mSizeV;
            info.mSizeV = info.mSize - info.mSizeV;
        }
    }

    info.isChangeBatch = false;

    info.isFirstSInnerLoop = s2LoopIdx == s2Start;
    if (info.isFirstSInnerLoop) {
        tempLoopInfo.bn2IdxInCurCore++;
    }
    info.isLastS2Loop = s2LoopIdx == tempLoopInfo.s2LoopTimes - 1;
    info.bn2IdxInCurCore = tempLoopInfo.bn2IdxInCurCore - 1;
    uint64_t actualSeqQPrefixSum = tempLoopInfo.actQPrefixSum;
    info.tndBIdxOffsetForQ = actualSeqQPrefixSum * constInfo.qHeadNum * headDim;

    uint64_t actualSeqKVPrefixSum = tempLoopInfo.actKVPrefixSum;
    info.tndBIdxOffsetForKV = actualSeqKVPrefixSum * constInfo.kvHeadNum * headDim;

    if (info.isFirstSInnerLoop) {
        uint64_t tndBIdxRopeOffsetForQ = actualSeqQPrefixSum * constInfo.qHeadNum * headDimRope;
        tensorACoreOffset = info.tndBIdxOffsetForQ + info.gS1Idx * headDim;
        tensorARopeCoreOffset = tndBIdxRopeOffsetForQ + info.gS1Idx * headDimRope;

        uint64_t tndBIdxRopeOffsetForK = actualSeqKVPrefixSum * constInfo.kvHeadNum * headDimRope;
        tensorBCoreOffset = info.tndBIdxOffsetForKV + info.n2Idx * headDim;
        tensorBRopeCoreOffset = tndBIdxRopeOffsetForK + info.n2Idx * headDimRope;
        uint64_t s1TokenIdx = info.gS1Idx / constInfo.gSize;
        if (constInfo.sparseMode == 3) {
            threshold = static_cast<int64_t>(tempLoopInfo.nextTokensPerBatch) + s1TokenIdx + 1;
        } else {
            threshold = tempLoopInfo.curActualSeqLenOri;
        }
        if constexpr (LAYOUT_T == SFA_LAYOUT::BSND) {  // B,S1,N2 K
            topKBaseOffset = info.bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.sparseBlockCount +
                             s1TokenIdx * constInfo.kvHeadNum * constInfo.sparseBlockCount +
                             info.n2Idx * constInfo.sparseBlockCount;
        } else if (LAYOUT_T == SFA_LAYOUT::TND) {  // T N2 K
            topKBaseOffset = (actualSeqQPrefixSum + s1TokenIdx) * constInfo.kvHeadNum * constInfo.sparseBlockCount +
                             info.n2Idx * constInfo.sparseBlockCount;
        } else {  // B N2 S1 K
            topKBaseOffset = info.bIdx * constInfo.kvHeadNum * constInfo.qSeqSize * constInfo.sparseBlockCount +
                             info.n2Idx * constInfo.qSeqSize * constInfo.sparseBlockCount +
                             s1TokenIdx * constInfo.sparseBlockCount;
        }
    }
    info.topKBaseOffset = topKBaseOffset;
    info.topkQueryIdx = actualSeqQPrefixSum;
    info.threshold = threshold;
    info.tensorAOffset = tensorACoreOffset;
    info.tensorARopeOffset = tensorARopeCoreOffset;
    info.tensorBOffset = tensorBCoreOffset;
    info.tensorBRopeOffset = tensorBRopeCoreOffset;
    info.attenOutOffset = tensorACoreOffset;

    uint64_t sInnerOffsetDataSize = info.s2Idx * constInfo.s2BaseSize;
    info.s2BatchOffset = s2BatchBaseOffset + sInnerOffsetDataSize;

    info.curActualSeqLenOri = tempLoopInfo.curActualSeqLenOri;
    // 计算实际基本块size
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (tempLoopInfo.curActualSeqLen > sInnerOffsetDataSize) {
            uint64_t rem = tempLoopInfo.curActualSeqLen - sInnerOffsetDataSize;
            uint64_t maxSingle = (info.isLastS2Loop && CanAbsorbS2Tail())
                                     ? static_cast<uint64_t>(constInfo.s2BaseSize + kS2TailAbsorbMax)
                                     : static_cast<uint64_t>(constInfo.s2BaseSize);
            info.actualSingleProcessSInnerSize = (rem > maxSingle) ? maxSingle : rem;
        } else {
            info.actualSingleProcessSInnerSize = 0;
        }
        info.actualSingleProcessSInnerSizeAlign =
            SFAAlign((uint32_t)info.actualSingleProcessSInnerSize, (uint32_t)SFAVectorService<SFAT>::BYTE_BLOCK);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::ComputeMm1(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        matmulService.ComputeMm1(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::ComputeMm2(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        CrossCoreWaitFlag(constInfo.syncV1C2);
        matmulService.ComputeMm2(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V2);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V1);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::Process()
{
    if (aiCoreIdx < usedCoreNum) {
        if ASCEND_IS_AIV {
            vectorService.AllocEventID();
            vectorService.InitSoftmaxDefaultBuffer();
        } else {
            matmulService.AllocEventID();
        }
        ProcessBalance();

        if ASCEND_IS_AIV {
            vectorService.FreeEventID();
        } else {
            matmulService.FreeEventID();
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx)
{
    bIdx = bN2Idx / kvHeadNum;
    n2Idx = bN2Idx % kvHeadNum;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::ProcessBalance()
{
    RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE];
    uint32_t gloop = 0;
    int gS1LoopEnd;
    bool globalLoopStart = true;
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V1);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
        }
    }
    for (uint32_t bN2LoopIdx = constInfo.bN2Start; bN2LoopIdx <= constInfo.bN2End; bN2LoopIdx++) {
        GetBN2Idx(bN2LoopIdx, tempLoopInfo.bIdx, tempLoopInfo.n2Idx);
        GetActualSeqLen(tempLoopInfo.bIdx);  // 获取actualSeqLength及ActualSeqLengthKV
        GetPreNextTokensLeftUp();
        if (tempLoopInfo.actS1Size == 0) {
            continue;
        }
        int gS1SplitNum = (tempLoopInfo.actS1Size * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
        gS1LoopEnd = (bN2LoopIdx == constInfo.bN2End) ? constInfo.gS1End : gS1SplitNum - 1;
        for (uint32_t gS1LoopIdx = constInfo.gS1Start; gS1LoopIdx <= gS1LoopEnd; gS1LoopIdx++) {
            tempLoopInfo.gS1Idx = gS1LoopIdx * constInfo.mBaseSize;
            GetSparseActualSeqLen(tempLoopInfo.bIdx, gS1LoopIdx,
                                  tempLoopInfo.n2Idx);  // TopK值sparse完后的ActualSeqLengthKV
            UpdateInnerLoopCond();

            if (tempLoopInfo.curActSeqLenIsZero) {
                DealActSeqLenIsZero(tempLoopInfo.bIdx, gS1LoopIdx, tempLoopInfo.n2Idx);
            }
            int s2SplitNum = static_cast<int>(CalcS2SplitNum(tempLoopInfo.curActualSeqLen));  // S2切分份数
            bool isEnd = (bN2LoopIdx == constInfo.bN2End) && (gS1LoopIdx == constInfo.gS1End);
            tempLoopInfo.s2LoopTimes = s2SplitNum;
            // 分核修改后需要打开
            // 当前s2是否被切，决定了输出是否要写到attenOut上
            tempLoopInfo.tndIsS2SplitCore =
                ((constInfo.s2Start == 0) && (tempLoopInfo.s2LoopTimes == s2SplitNum)) ? false : true;
            tempLoopInfo.tndCoreStartKVSplitPos = globalLoopStart ? constInfo.coreStartKVSplitPos : 0;
            uint32_t extraLoop = isEnd ? 2 : 0;

            uint32_t curTopKIdx = 0;
            uint64_t curOffsetInSparseBlock = 0;
            for (int s2LoopIdx = constInfo.s2Start; s2LoopIdx < (tempLoopInfo.s2LoopTimes + extraLoop); s2LoopIdx++) {
                // PreloadPipeline loop初始值要求为 PRELOAD_NUM
                PreloadPipeline(gloop, constInfo.s2Start, s2LoopIdx, extraInfo, curTopKIdx, curOffsetInSparseBlock);
                ++gloop;
            }
            globalLoopStart = false;
            constInfo.s2Start = 0;
        }
        constInfo.gS1Start = 0;
    }
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag(constInfo.syncC2V1);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::PreloadPipeline(uint32_t loop, uint64_t s2Start,
                                                                      uint64_t s2LoopIdx,
                                                                      RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE],
                                                                      uint32_t &curTopKIdx,
                                                                      uint64_t &curOffsetInSparseBlock)
{
    RunInfo &extraInfo0 = extraInfo[loop % SFA_PRELOAD_TASK_CACHE_SIZE];        // 本轮任务
    RunInfo &extraInfo2 = extraInfo[(loop + 2) % SFA_PRELOAD_TASK_CACHE_SIZE];  // 上一轮任务
    RunInfo &extraInfo1 = extraInfo[(loop + 1) % SFA_PRELOAD_TASK_CACHE_SIZE];  // 上两轮任务

    CalcParams(loop, s2Start, s2LoopIdx, extraInfo0);
    CalcSinnerTopKBegin(extraInfo0, curTopKIdx, curOffsetInSparseBlock);

    if (extraInfo0.isValid) {
        if ASCEND_IS_AIC {
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreWaitFlag(constInfo.syncV0C1);
            }
            ComputeMm1(extraInfo0);
        } else {
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreWaitFlag(3);
                vectorService.MergeKv(extraInfo0);
                CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
            }
        }
    }
    if (extraInfo2.isValid) {
        if ASCEND_IS_AIV {
            vectorService.ProcessVec1L(extraInfo2);
        }
        if ASCEND_IS_AIC {
            ComputeMm2(extraInfo2);
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            }
        }
    }
    if (extraInfo1.isValid) {
        if ASCEND_IS_AIV {
            vectorService.ProcessVec2L(extraInfo1);
        }
        extraInfo1.isValid = false;
    }
}

template <typename SFAT>
__aicore__ inline uint64_t
SparseFlashAttentionMla<SFAT>::GetBalanceActualSeqLengths(GlobalTensor<int32_t> &actualSeqLengths, uint32_t bIdx)
{
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        if (bIdx > 0) {
            return actualSeqLengths.GetValue(bIdx) - actualSeqLengths.GetValue(bIdx - 1);
        } else if (bIdx == 0) {
            return actualSeqLengths.GetValue(0);
        } else {
            return 0;
        }
    } else {
        if (constInfo.actualLenDimsQ == 0) {
            return constInfo.qSeqSize;
        } else if (constInfo.actualLenDimsQ == 1) {
            return actualSeqLengths.GetValue(0);
        } else {
            return actualSeqLengths.GetValue(bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetAxisStartIdx(uint32_t bN2EndPrev, uint32_t s1GEndPrev,
                                                                      uint32_t s2EndPrev)
{
    uint32_t bEndPrev = bN2EndPrev / kvHeadNum;
    uint32_t actualSeqQPrev = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bEndPrev);
    uint32_t s1GPrevBaseNum = (actualSeqQPrev * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
    constInfo.bN2Start = bN2EndPrev;
    constInfo.gS1Start = s1GEndPrev;

    constInfo.s2Start = 0;
    if (s1GEndPrev >= s1GPrevBaseNum - 1) {  // 上个核把S1G处理完了
        constInfo.gS1Start = 0;
        constInfo.bN2Start++;
    } else {
        constInfo.gS1Start++;
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::CalcSinnerTopKBegin(RunInfo &info, uint32_t &curTopKIdx,
                                                                          uint64_t &curOffsetInSparseBlock)

{
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        return;
    }

    uint64_t thresholdSparseCount = (info.threshold + constInfo.sparseBlockSize - 1) / constInfo.sparseBlockSize;
    uint64_t validCount =
        (constInfo.sparseBlockCount > thresholdSparseCount) ? thresholdSparseCount : constInfo.sparseBlockCount;

    int32_t sparseIndices = topKGm.GetValue(info.topKBaseOffset + curTopKIdx);
    if (sparseIndices == -1 || curTopKIdx == validCount) {
        info.actualSingleProcessSInnerSize = 0;
        info.actualSingleProcessSInnerSizeAlign = 0;
        tempLoopInfo.s2BasicSizeTail = 0;
        if (curTopKIdx == 0) {
            DealActSeqLenIsZero(info.bIdx, info.gS1Idx / constInfo.gSize, tempLoopInfo.n2Idx);
        }
        return;
    }

    uint32_t sparseLen = 0;
    uint64_t blockBegin = sparseIndices * constInfo.sparseBlockSize;
    uint64_t blockEnd = (blockBegin + constInfo.sparseBlockSize > info.threshold)
                            ? info.threshold
                            : blockBegin + constInfo.sparseBlockSize;
    int32_t blockLen = blockEnd - blockBegin;
    sparseLen += (blockLen > static_cast<int32_t>(curOffsetInSparseBlock)) ? blockLen - curOffsetInSparseBlock : 0;

    bool firstVaildFlag = false;
    if (curTopKIdx > 0) {
        info.curTopKIdx = curTopKIdx;
        info.curOffsetInSparseBlock = curOffsetInSparseBlock;
    } else if (curTopKIdx == 0 && sparseLen > 0) {
        info.curTopKIdx = curTopKIdx;
        info.curOffsetInSparseBlock = 0;
        firstVaildFlag = true;
    }

    for (uint64_t topkIdx = curTopKIdx + 1; topkIdx < validCount; topkIdx++) {
        int32_t sparseIndices = topKGm.GetValue(info.topKBaseOffset + topkIdx);
        if (sparseIndices == -1) {
            curTopKIdx = topkIdx;
            curOffsetInSparseBlock = 0;
            break;
        }
        uint64_t blockBegin = sparseIndices * constInfo.sparseBlockSize;
        if (blockBegin >= info.threshold) {
            continue;
        }
        if (firstVaildFlag == false && curTopKIdx == 0) {
            info.curTopKIdx = topkIdx;
            info.curOffsetInSparseBlock = 0;
            firstVaildFlag = true;
        }
        uint64_t blockEnd = (blockBegin + constInfo.sparseBlockSize > info.threshold)
                                ? info.threshold
                                : blockBegin + constInfo.sparseBlockSize;
        uint64_t blockLen = blockEnd - blockBegin;
        sparseLen += blockLen;
        if (sparseLen >= constInfo.s2BaseSize) {
            curTopKIdx = topkIdx;
            curOffsetInSparseBlock = blockLen - (sparseLen - constInfo.s2BaseSize);
            sparseLen = constInfo.s2BaseSize;
            break;
        }

        if (topkIdx == validCount - 1) {
            curTopKIdx = validCount;
            curOffsetInSparseBlock = 0;
        }
    }

    info.actualSingleProcessSInnerSize = sparseLen;
    info.actualSingleProcessSInnerSizeAlign =
        SFAAlign((uint32_t)info.actualSingleProcessSInnerSize, (uint32_t)SFAVectorService<SFAT>::BYTE_BLOCK);
    tempLoopInfo.s2BasicSizeTail = (sparseLen == constInfo.s2BaseSize) ? 0 : sparseLen;
    if (curTopKIdx == 0 && sparseLen == 0) {
        DealActSeqLenIsZero(info.bIdx, info.gS1Idx / constInfo.gSize, tempLoopInfo.n2Idx);
    }
}

#endif  // SPARSE_FLASH_ATTENTION_KERNEL_MLA_H
