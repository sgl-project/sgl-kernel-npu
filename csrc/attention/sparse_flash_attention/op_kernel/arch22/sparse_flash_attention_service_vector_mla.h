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
 * \file sparse_flash_attention_service_vector_mla.h
 * \brief
 */
#ifndef SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H
#define SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../sparse_flash_attention_common.h"

using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

template <typename SFAT>
class SFAVectorService
{
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using KV_T = typename SFAT::kvType;
    using OUT_T = typename SFAT::outputType;
    using UPDATE_T = T;
    using MM1_OUT_T = float;
    using MM2_OUT_T = float;

    __aicore__ inline SFAVectorService(){};
    __aicore__ inline void ProcessVec1L(const RunInfo &info);
    __aicore__ inline void ProcessVec2L(const RunInfo &info);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct ConstInfo &constInfo,
                                      const __gm__ SparseFlashAttentionTilingDataMla *__restrict tilingData);
    __aicore__ inline void InitMm2ResInt32GmGlobalTensor(GlobalTensor<int32_t> mm2ResInt32Gm);
    __aicore__ inline void InitVec0GlobalTensor(const GlobalTensor<int32_t> &kvValidSizeGm,
                                                const GlobalTensor<KV_T> &kvMergeGm,
                                                const GlobalTensor<KV_T> &keyRopeGm, const GlobalTensor<KV_T> &keyGm,
                                                const GlobalTensor<int32_t> &blkTableGm);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
                                                GlobalTensor<int32_t> actualSeqLengthsQGm,
                                                GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> lseMaxFdGm,
                                                GlobalTensor<T> lseSumFdGm, GlobalTensor<int32_t> topKGm,
                                                GlobalTensor<T> softmaxMaxGm, GlobalTensor<T> softmaxSumGm);
    __aicore__ inline void InitVec2GlobalTensor(GlobalTensor<T> accumOutGm, GlobalTensor<UPDATE_T> vec2ResGm,
                                                GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitSoftmaxDefaultBuffer();
    // ================================Base Vector==========================================
    __aicore__ inline void RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    // ================================Vector0==========================================
    __aicore__ inline void MergeKv(const RunInfo &runInfo);
    __aicore__ inline int64_t GetKeyGmOffset(int64_t realS2Idx, const RunInfo &runInfo, int64_t s2IdLimit);
    __aicore__ inline int64_t GetKeyRopeGmOffset(int64_t realS2Idx, const RunInfo &runInfo, int64_t s2IdLimit);
    __aicore__ inline void GetRealS2Idx(int64_t s2GmOffset, int64_t &realS2Idx, int64_t topkGmBaseOffset,
                                        const RunInfo &runInfo);
    __aicore__ inline void CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx1,
                                    int64_t realS2Idx2, const RunInfo &runInfo);
    __aicore__ inline void DequantAndStoreInt8Batch(uint32_t rows, int64_t s2GmStartOffset, int64_t mte3Offset,
                                                    uint32_t pingPong, const RunInfo &runInfo);
    __aicore__ inline void CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size, int64_t s2StartGmOffset,
                                             int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline void SetInfInBlk(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                       uint64_t startId, uint64_t endId);
    __aicore__ inline void SetMidInf(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                     uint64_t startId, uint64_t endId);
    __aicore__ inline void CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx,
                                          int64_t keyBNBOffset, int64_t s2IdLimit, const RunInfo &runInfo);
    // ================================Vector1==========================================
    __aicore__ inline void ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount, uint32_t loopId);
    __aicore__ inline void SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                 LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
                                                 uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                 uint32_t actualColumnCount);
    __aicore__ inline void AmlaVecCompute(const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb,
                                          LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow, uint32_t dealRowCount,
                                          uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void ElewiseCompute(const RunInfo &info, const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                          uint32_t columnCount);
    __aicore__ inline void ProcessAmlaNupdate(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                       LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb);
    __aicore__ inline void CopyFALseToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                         LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb);
    __aicore__ inline void SetBmm2FirstSInnerBias(const RunInfo &info, const MSplitInfo &mSplitInfo);
    // ================================Vecotr2==========================================
    __aicore__ inline void ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t mStartRow,
                                            uint32_t mDealSize);
    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb, uint32_t wsMStart,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                          uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                              uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                             uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline uint64_t CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx);
    __aicore__ inline void GetConfusionTransposeTiling(int64_t numR, int64_t numC, const uint32_t stackBufferSize,
                                                       const uint32_t typeSize, ConfusionTransposeTiling &tiling);

    // BLOCK和REPEAT的字节数
    static constexpr uint64_t BYTE_BLOCK = 32UL;
    static constexpr uint32_t REPEAT_BLOCK_BYTE = 256U;
    // BLOCK和REPEAT的FP32元素数
    static constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(float);
    static constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
    // repeat stride不能超过256
    static constexpr uint32_t REPEATE_STRIDE_UP_BOUND = 256;

private:
    static constexpr bool kInt8Kv = IsSameType<DTYPE_KEY, int8_t>::value;
    static constexpr bool HAS_ROPE = SFAT::hasRope;
    static constexpr uint64_t kKvMergeHeadStride = HAS_ROPE ? 576ULL : 512ULL;
    static constexpr uint32_t kPackedKvRowBytes = HAS_ROPE ? kSfaPackedKvBytes : kSfaPackedKvNoRopeBytes;
    static constexpr uint32_t kPackedStride = (kPackedKvRowBytes + 31U) / 32U * 32U;
    static constexpr uint32_t kMergeRows = 32;
    static constexpr uint32_t kInt8MergeRows = 16;
    static constexpr uint32_t kMaxTopkCache = 512;
    static constexpr uint32_t kMaxBlkTableCache = 2048;
    static constexpr uint32_t kTopkCacheOffset = 512;
    static constexpr bool PAGE_ATTENTION = SFAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SFAT::templateMode;
    static constexpr bool FLASH_DECODE = SFAT::flashDecode;
    static constexpr SFA_LAYOUT LAYOUT_T = SFAT::layout;
    static constexpr SFA_LAYOUT KV_LAYOUT_T = SFAT::kvLayout;

    static constexpr uint64_t MERGE_CACHE_GM_BUF_NUM = 4;
    static constexpr uint32_t kS2WorkspaceStride = 544U;
    static constexpr uint64_t SYNC_INPUT_BUF1_FLAG = 2;
    static constexpr uint64_t SYNC_INPUT_BUF1_PONG_FLAG = 3;
    static constexpr uint64_t SYNC_INPUT_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_INPUT_BUF2_PONG_FLAG = 5;
    static constexpr uint64_t SYNC_OUTPUT_BUF1_FLAG = 4;
    static constexpr uint64_t SYNC_OUTPUT_BUF2_FLAG = 5;
    static constexpr uint64_t SYNC_INPUT_V0BUF_FLAG = 6;
    static constexpr uint32_t INPUT1_BUFFER_OFFSET = 34816U;  // 16 * 544 * sizeof(float) = 34 KiB (for tail-absorb)
    static constexpr uint32_t SOFTMAX_TMP_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_1K;
    static constexpr uint32_t BASE_BLOCK_MAX_ELEMENT_NUM = INPUT1_BUFFER_OFFSET / sizeof(T);  // 34816/4=8704
    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T);                     // 32/4=8
    static constexpr T FLOAT_E_SCALAR = 8388608;
    static constexpr T LN2 = 0.6931471805599453094172;
    static constexpr T RECIP_OF_LN2 = 1 / LN2;
    static constexpr T SOFTMAX_MIN_NUM = -2e38;

    const __gm__ SparseFlashAttentionTilingDataMla *__restrict tilingData;

    uint32_t pingpongFlag = 0U;
    ConstInfo constInfo = {};
    uint32_t sparseBlockShift_ = 0U;
    int64_t sparseBlockMask_ = 0;
    bool kvBlockIsPow2_ = false;
    uint32_t kvBlockShift_ = 0U;
    int64_t kvBlockMask_ = 0;
    uint32_t cachedBlkBatchIdx_ = UINT32_MAX;
    uint32_t cachedBlkCount_ = 0U;
    uint32_t lastSoftmaxRow0_ = 0U;
    uint32_t lastSoftmaxCol0_ = 0U;
    uint32_t lastSoftmaxActCol0_ = 0U;
    uint32_t lastSoftmaxTmpSize0_ = 0U;
    uint32_t lastSoftmaxRow1_ = 0U;
    uint32_t lastSoftmaxCol1_ = 0U;
    uint32_t lastSoftmaxActCol1_ = 0U;
    uint32_t lastSoftmaxTmpSize1_ = 0U;
    uint32_t nextSoftmaxCacheSlot_ = 0U;
    SoftMaxTiling cachedSoftmaxTiling0_{};
    SoftMaxTiling cachedSoftmaxTiling1_{};

    GlobalTensor<int32_t> mm2ResInt32Gm;
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<T> lseSumFdGm;
    GlobalTensor<T> lseMaxFdGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<UPDATE_T> vec2ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<int32_t> blkTableGm_;

    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<KV_T> keyRopeGm_;
    GlobalTensor<KV_T> keyGm_;
    GlobalTensor<int8_t> packedKvGm_;
    GlobalTensor<int32_t> topkGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;

    // ================================Local Buffer区====================================
    TBuf<> inputBuff1;   // 32K
    TBuf<> inputBuff2;   // 16K
    TBuf<> outputBuff1;  // 32K
    TBuf<> outputBuff2;  // 4K

    TBuf<> tmpBuff1;         // 32K
    TBuf<> v0ValidSizeBuff;  // 8K
    TBuf<> blkTableBuff;     // 8K (PA + V_TEMPLATE only)

    TBuf<> nValueBuff;
    TBuf<> cofValueBuff;
    TBuf<> aMlaSumBuff;
    TBuf<> softmaxMaxBuff;         // PRE_LOAD_NUM * 2K
    TBuf<> softmaxExpBuff;         // PRE_LOAD_NUM * 2K
    TBuf<> softmaxSumBuff;         // PRE_LOAD_NUM * 2K
    TBuf<> softmaxMaxDefaultBuff;  // 2K
    TBuf<> softmaxSumDefaultBuff;  // 2K

    LocalTensor<T> softmaxMaxDefaultUb;
    LocalTensor<T> softmaxSumDefaultUb;

    LocalTensor<T> nValueUb;
    LocalTensor<T> cofValueUb;
    LocalTensor<T> aMlaSumUb;
    LocalTensor<T> softmaxMaxUb;
    LocalTensor<T> softmaxSumUb;
    LocalTensor<T> softmaxExpUb;
    LocalTensor<KV_T> kvMergUb_;
    LocalTensor<KV_T> ropeMergUb_;
    LocalTensor<int32_t> v0ValidSizeUb_;
    LocalTensor<int32_t> blkTableUb_;

    __aicore__ inline int64_t GetKeyGmOffsetCached(int64_t realS2Idx, const RunInfo &runInfo, int64_t s2IdLimit);
    __aicore__ inline void GetRealS2IdxCached(int64_t s2GmOffset, int64_t &realS2Idx, int64_t topkGmBaseOffset,
                                              int64_t topkIdxStart, const LocalTensor<int32_t> &topkUb,
                                              const RunInfo &runInfo);
};

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(inputBuff1, INPUT1_BUFFER_OFFSET * 2);            // 2:pingpong (34K * 2 = 68K)
    pipe->InitBuffer(inputBuff2, ConstInfo::BUFFER_SIZE_BYTE_8K * 2);  // 2:pingpong
    pipe->InitBuffer(outputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(outputBuff2, ConstInfo::BUFFER_SIZE_BYTE_4K);

    pipe->InitBuffer(tmpBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(v0ValidSizeBuff, ConstInfo::BUFFER_SIZE_BYTE_8K);
    if constexpr (PAGE_ATTENTION && TEMPLATE_MODE == V_TEMPLATE) {
        pipe->InitBuffer(blkTableBuff, kMaxBlkTableCache * sizeof(int32_t));
    }

    // M_MAX = 512/2vector = 256, 256 * sizeof(T) * N_Buffer
    pipe->InitBuffer(nValueBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(cofValueBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(aMlaSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxExpBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);
    pipe->InitBuffer(softmaxSumDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);

    nValueUb = nValueBuff.Get<T>();
    cofValueUb = cofValueBuff.Get<T>();
    aMlaSumUb = aMlaSumBuff.Get<T>();

    softmaxMaxUb = softmaxMaxBuff.Get<T>();
    softmaxSumUb = softmaxSumBuff.Get<T>();
    softmaxExpUb = softmaxExpBuff.Get<T>();

    softmaxMaxDefaultUb = softmaxMaxDefaultBuff.Get<T>();
    softmaxSumDefaultUb = softmaxSumDefaultBuff.Get<T>();

    kvMergUb_ = inputBuff1.Get<KV_T>();
    ropeMergUb_ = inputBuff2.Get<KV_T>();

    v0ValidSizeUb_ = v0ValidSizeBuff.Get<int32_t>();
    if constexpr (PAGE_ATTENTION && TEMPLATE_MODE == V_TEMPLATE) {
        blkTableUb_ = blkTableBuff.Get<int32_t>();
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitParams(
    const struct ConstInfo &constInfo, const __gm__ SparseFlashAttentionTilingDataMla *__restrict tilingData)
{
    this->constInfo = constInfo;
    this->tilingData = tilingData;
    sparseBlockShift_ = 0U;
    sparseBlockMask_ = 0;
    if (constInfo.sparseBlockSize > 1) {
        int64_t v = constInfo.sparseBlockSize;
        while ((v & 1LL) == 0) {
            v >>= 1;
            ++sparseBlockShift_;
        }
        sparseBlockMask_ = constInfo.sparseBlockSize - 1;
    }
    kvBlockIsPow2_ =
        (constInfo.kvCacheBlockSize > 0) && ((constInfo.kvCacheBlockSize & (constInfo.kvCacheBlockSize - 1)) == 0);
    kvBlockShift_ = 0U;
    kvBlockMask_ = 0;
    if (kvBlockIsPow2_) {
        int64_t v = constInfo.kvCacheBlockSize;
        while ((v & 1LL) == 0) {
            v >>= 1;
            ++kvBlockShift_;
        }
        kvBlockMask_ = constInfo.kvCacheBlockSize - 1;
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitMm2ResInt32GmGlobalTensor(GlobalTensor<int32_t> mm2ResInt32Gm)
{
    this->mm2ResInt32Gm = mm2ResInt32Gm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitVec0GlobalTensor(const GlobalTensor<int32_t> &kvValidSizeGm,
                                                                    const GlobalTensor<KV_T> &kvMergeGm,
                                                                    const GlobalTensor<KV_T> &keyRopeGm,
                                                                    const GlobalTensor<KV_T> &keyGm,
                                                                    const GlobalTensor<int32_t> &blkTableGm)
{
    this->kvMergeGm_ = kvMergeGm;
    this->keyRopeGm_ = keyRopeGm;
    this->keyGm_ = keyGm;
    if constexpr (kInt8Kv) {
        packedKvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(keyGm.GetPhyAddr(0)));
    }
    this->blkTableGm_ = blkTableGm;
    this->kvValidSizeGm_ = kvValidSizeGm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitVec1GlobalTensor(
    GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm, GlobalTensor<int32_t> actualSeqLengthsQGm,
    GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> lseMaxFdGm, GlobalTensor<T> lseSumFdGm,
    GlobalTensor<int32_t> topKGm, GlobalTensor<T> softmaxMaxGm, GlobalTensor<T> softmaxSumGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->actualSeqLengthsQGm = actualSeqLengthsQGm;
    this->actualSeqLengthsKVGm = actualSeqLengthsKVGm;
    this->lseMaxFdGm = lseMaxFdGm;
    this->lseSumFdGm = lseSumFdGm;
    this->topkGm_ = topKGm;
    this->softmaxMaxGm = softmaxMaxGm;
    this->softmaxSumGm = softmaxSumGm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitVec2GlobalTensor(GlobalTensor<T> accumOutGm,
                                                                    GlobalTensor<UPDATE_T> vec2ResGm,
                                                                    GlobalTensor<MM2_OUT_T> mm2ResGm,
                                                                    GlobalTensor<OUT_T> attentionOutGm)
{
    this->accumOutGm = accumOutGm;
    this->vec2ResGm = vec2ResGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::AllocEventID()
{
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::FreeEventID()
{
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitSoftmaxDefaultBuffer()
{
    Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
    Duplicate(softmaxSumDefaultUb, ConstInfo::FLOAT_ZERO, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyFALseToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                             LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb)

{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint64_t baseOffset = mSplitInfo.nBufferStartM / 2;
    size_t size = mSplitInfo.vecDealM;

    bool hasSelectedKv = info.actualSingleProcessSInnerSize != 0;
    int64_t offset = 0;
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {  // lse layout为N2 T G
        uint64_t actualSeqQTotal = (info.bIdx <= 0) ? 0 : actualSeqLengthsQGm.GetValue(constInfo.batchSize - 1);
        uint64_t actualSeqQPrefixSum = (info.bIdx <= 0) ? 0 : actualSeqLengthsQGm.GetValue(info.bIdx - 1);
        const uint64_t queryIndex = actualSeqQPrefixSum + info.gS1Idx / constInfo.gSize;
        offset += info.n2Idx * actualSeqQTotal * constInfo.gSize + queryIndex * constInfo.gSize +
                  mSplitInfo.nBufferStartM + mSplitInfo.vecStartM;
        if constexpr (kInt8Kv) {
            // The scheduled KV length can be nonzero when this query's entire Top-K is padding.
            const uint64_t topkOffset = (queryIndex * constInfo.kvHeadNum + info.n2Idx) * constInfo.sparseBlockCount;
            hasSelectedKv = hasSelectedKv && topkGm_.GetValue(topkOffset) >= 0;
        }
    } else {
        offset += info.bIdx * constInfo.kvHeadNum * constInfo.qSeqSize * constInfo.gSize +
                  info.n2Idx * constInfo.qSeqSize * constInfo.gSize + info.gS1Idx / constInfo.gSize * constInfo.gSize +
                  mSplitInfo.nBufferStartM + mSplitInfo.vecStartM;
    }

    if (hasSelectedKv) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = sizeof(T) * size;
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        size_t alignedSize = (sizeof(T) * size + 31) / 32 * 32 / sizeof(T);
        LocalTensor<T> tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(tmp, softmaxMaxUb[baseOffset], alignedSize);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopyPad(softmaxMaxGm[offset], tmp, dataCopyParams);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);

        tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(tmp, softmaxSumUb[baseOffset], alignedSize);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopyPad(softmaxSumGm[offset], tmp, dataCopyParams);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    } else {
        matmul::InitOutput<T>(softmaxSumGm[offset], size, ConstInfo::FLOAT_ZERO);
        matmul::InitOutput<T>(softmaxMaxGm[offset], size, kInt8Kv ? ConstInfo::FLOAT_ZERO : SOFTMAX_MIN_NUM);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ComputeLogSumExpAndCopyToGm(const RunInfo &info,
                                                                           const MSplitInfo &mSplitInfo,
                                                                           LocalTensor<T> &softmaxSumUb,
                                                                           LocalTensor<T> &softmaxMaxUb)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint64_t baseOffset = mSplitInfo.nBufferStartM / 2;
    size_t size = mSplitInfo.vecDealM * FP32_BLOCK_ELEMENT_NUM;
    uint64_t accumTmpOutNum = CalcAccumOffset(info.bIdx, info.gS1Idx);
    uint64_t offset = (accumTmpOutNum * constInfo.kvHeadNum * constInfo.mBaseSize +               // taskoffset
                       info.tndCoreStartKVSplitPos * constInfo.kvHeadNum * constInfo.mBaseSize +  // 份数offset
                       mSplitInfo.nBufferStartM + mSplitInfo.vecStartM) *
                      FP32_BLOCK_ELEMENT_NUM;  // m轴offset
    if (info.actualSingleProcessSInnerSize != 0) {
        LocalTensor<T> tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        Brcb(tmp, softmaxSumUb[baseOffset], (mSplitInfo.vecDealM + 7) / 8, {1, 8});
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(lseSumFdGm[offset], tmp, size);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);

        tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        Brcb(tmp, softmaxMaxUb[baseOffset], (mSplitInfo.vecDealM + 7) / 8, {1, 8});
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(lseMaxFdGm[offset], tmp, size);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    } else {
        matmul::InitOutput<T>(lseSumFdGm[offset], size, ConstInfo::FLOAT_ZERO);
        matmul::InitOutput<T>(lseMaxFdGm[offset], size, SOFTMAX_MIN_NUM);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ElewiseCompute(const RunInfo &info, const LocalTensor<T> &mmResUb,
                                                              uint32_t dealRowCount, uint32_t columnCount)
{
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.scaleValue), dealRowCount * columnCount);
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        // v0的无效值判断
        uint64_t s2ValidSizeFirstPart = v0ValidSizeUb_.GetValue(128 + info.loop % MERGE_CACHE_GM_BUF_NUM);
        uint64_t s2ValidSizeSecondPart = v0ValidSizeUb_.GetValue(256 + info.loop % MERGE_CACHE_GM_BUF_NUM);

        int64_t s2ProcessSize = info.actualSingleProcessSInnerSize;
        int64_t s2Pair = CeilDiv(s2ProcessSize, 2L * constInfo.sparseBlockSize);
        int64_t s2Mid = CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize;
        if (s2Mid > s2ProcessSize) {
            s2Mid = s2ProcessSize;
        }
        if (unlikely(s2ValidSizeFirstPart < s2Mid)) {
            int64_t s2StartCeilAlign = CeilAlign(s2ValidSizeFirstPart, 8);
            int64_t s2MidFloorAlign = s2Mid / 8 * 8;
            // 场景一 s2Mid > s2ValidSizeFirstPart + oneBlk
            // 可以推导出s2StartCeilAlign < s2Mid   第一阶段取到s2StartCeilAlign
            // s2StartCeilAlign <= s2MidFloorAlign 第二阶段取到s2MidFloorAlign
            // 场景二 s2Mid <= s2ValidSizeFirstPart + oneBlk
            // 可以推导出 s2StartCeilAlign >= s2Mid 第一阶段取到mid
            // s2StartCeilAlign > s2MidFloorAlign 第二阶段取到s2StartCeilAlign
            SetInfInBlk(mmResUb, dealRowCount, columnCount, s2ValidSizeFirstPart,
                        s2StartCeilAlign >= s2Mid ? s2Mid : s2StartCeilAlign);
            SetMidInf(mmResUb, dealRowCount, columnCount, s2StartCeilAlign, s2MidFloorAlign);
            SetInfInBlk(mmResUb, dealRowCount, columnCount,
                        s2StartCeilAlign <= s2MidFloorAlign ? s2MidFloorAlign : s2StartCeilAlign, s2Mid);
        }
        if (unlikely(s2ValidSizeSecondPart < s2ProcessSize - s2Mid)) {
            // 场景一 s2Mid + s2ValidSizeSecondPart > s2ProcessSize + oneBlk
            // 可以推导出 s2StartCeilAlign < s2ProcessSize 第一阶段取到s2StartCeilAlign
            // s2StartCeilAlign <= s2EndFloorAlign 第二阶段取到s2EndFloorAlign
            // 场景二 s2Mid + s2ValidSizeSecondPart <= s2ProcessSize + oneBlk
            // 可以推导出 s2StartCeilAlign >= s2ProcessSize 第一阶段取到s2ProcessSize
            // s2StartCeilAlign > s2EndFloorAlign 第二阶段取到s2StartCeilAlign
            int64_t s2StartCeilAlign = CeilAlign(s2Mid + s2ValidSizeSecondPart, 8);
            int64_t s2EndFloorAlign = s2ProcessSize / 8 * 8;
            SetInfInBlk(mmResUb, dealRowCount, columnCount, s2Mid + s2ValidSizeSecondPart,
                        s2StartCeilAlign >= s2ProcessSize ? s2ProcessSize : s2StartCeilAlign);
            SetMidInf(mmResUb, dealRowCount, columnCount, s2StartCeilAlign, s2EndFloorAlign);
            SetInfInBlk(mmResUb, dealRowCount, columnCount,
                        s2StartCeilAlign <= s2EndFloorAlign ? s2EndFloorAlign : s2StartCeilAlign, s2ProcessSize);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SetInfInBlk(const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                                           uint32_t columnCount, uint64_t startId, uint64_t endId)
{
    //       startId     endId
    // x x x   0      0   0     x x x
    // 从startId到endId部分置-inf, endId、startId为endId一个blk内部的下标
    if (startId >= endId) {
        return;
    }

    uint64_t startFloorAlignSize = startId / BLOCK_ELEMENT_NUM * BLOCK_ELEMENT_NUM;
    uint64_t notComputePreMaskOneBlk = (1 << (startId - startFloorAlignSize)) - 1;
    uint64_t notComputePostMaskOneBlk = ~((1 << (endId - startFloorAlignSize)) - 1);
    uint64_t notComputeMaskOneBlk = notComputePreMaskOneBlk ^ notComputePostMaskOneBlk;

    uint64_t maskOneBlk = ~notComputeMaskOneBlk;
    uint64_t mask[1] = {maskOneBlk};
    for (int i = 1; i < 8; i++) {
        mask[0] = mask[0] | (maskOneBlk << (i * 8));
    }
    for (uint64_t rowId = 0; rowId < dealRowCount; rowId += 8) {
        Duplicate(mmResUb[rowId * columnCount + startFloorAlignSize], SOFTMAX_MIN_NUM, mask, 1, CeilDiv(columnCount, 8),
                  0);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SetMidInf(const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                                         uint32_t columnCount, uint64_t startId, uint64_t endId)
{
    if (startId >= endId) {
        return;
    }
    // startId        endId
    //    0      ...    0
    // 从startId到endId部分置-inf, startId、endId为32B对齐的下标
    for (uint64_t rowId = 0; rowId < dealRowCount; rowId++) {
        Duplicate(mmResUb[rowId * columnCount + startId], SOFTMAX_MIN_NUM, endId - startId);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                     LocalTensor<T> &mmResUb,
                                                                     LocalTensor<uint8_t> &softmaxTmpUb,
                                                                     uint32_t startRow, uint32_t dealRowCount,
                                                                     uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> inSumTensor;
    LocalTensor<T> inMaxTensor;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    if (info.isFirstSInnerLoop) {
        inMaxTensor = softmaxMaxDefaultUb;
        inSumTensor = softmaxSumDefaultUb;
    } else {
        uint32_t inIdx = (info.loop - 1) % (constInfo.preLoadNum);
        inMaxTensor = softmaxMaxUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
        inSumTensor = softmaxSumUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
    }
    if (actualColumnCount != 0) {
        uint32_t tmpSize = softmaxTmpUb.GetSize();
        SoftMaxShapeInfo srcShape{dealRowCount, columnCount, dealRowCount, actualColumnCount};
        SoftMaxTiling curTiling;
        if (dealRowCount == lastSoftmaxRow0_ && columnCount == lastSoftmaxCol0_ &&
            actualColumnCount == lastSoftmaxActCol0_ && tmpSize == lastSoftmaxTmpSize0_) {
            curTiling = cachedSoftmaxTiling0_;
        } else if (dealRowCount == lastSoftmaxRow1_ && columnCount == lastSoftmaxCol1_ &&
                   actualColumnCount == lastSoftmaxActCol1_ && tmpSize == lastSoftmaxTmpSize1_) {
            curTiling = cachedSoftmaxTiling1_;
        } else {
            curTiling = SoftMaxFlashV2TilingFunc(srcShape, sizeof(T), sizeof(T), tmpSize, true, false);
            if (nextSoftmaxCacheSlot_ == 0U) {
                cachedSoftmaxTiling0_ = curTiling;
                lastSoftmaxRow0_ = dealRowCount;
                lastSoftmaxCol0_ = columnCount;
                lastSoftmaxActCol0_ = actualColumnCount;
                lastSoftmaxTmpSize0_ = tmpSize;
            } else {
                cachedSoftmaxTiling1_ = curTiling;
                lastSoftmaxRow1_ = dealRowCount;
                lastSoftmaxCol1_ = columnCount;
                lastSoftmaxActCol1_ = actualColumnCount;
                lastSoftmaxTmpSize1_ = tmpSize;
            }
            nextSoftmaxCacheSlot_ ^= 1U;
        }
        SoftmaxFlashV2<T, true, true, false, false, SFA_SOFTMAX_FLASHV2_CFG_WITHOUT_BRC>(
            mmResUb, softmaxSumUb[softmaxOutOffset], softmaxMaxUb[softmaxOutOffset], mmResUb,
            softmaxExpUb[softmaxOutOffset], inSumTensor, inMaxTensor, softmaxTmpUb, curTiling, srcShape);
    } else {
        uint32_t dealRowCountAlign = SFAAlign(dealRowCount, FP32_BLOCK_ELEMENT_NUM);
        DataCopy(softmaxSumUb[softmaxOutOffset], inSumTensor, dealRowCountAlign);
        PipeBarrier<PIPE_V>();
        DataCopy(softmaxMaxUb[softmaxOutOffset], inMaxTensor, dealRowCountAlign);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::AmlaVecCompute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                              LocalTensor<T> &mmResUb,
                                                              LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow,
                                                              uint32_t dealRowCount, uint32_t columnCount,
                                                              uint32_t actualColumnCount)
{
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t calCount = dealRowCount;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    // compute n(i)
    LocalTensor<T> nTmp = softmaxTmpUb.template ReinterpretCast<T>();
    LocalTensor<T> nUpdateTmp = nTmp[SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Muls(nTmp, softmaxMaxUb[softmaxOutOffset], ((T)(-1.0)) * RECIP_OF_LN2, calCount);

    PipeBarrier<PIPE_V>();
    Cast(nTmp, nTmp, RoundMode::CAST_ROUND, calCount);
    PipeBarrier<PIPE_V>();

    uint32_t prOutIdx = (info.loop - 1) % (constInfo.preLoadNum);
    uint32_t PreSoftmaxOutOffset = prOutIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    // n(i) - n(i-1)
    if (info.isFirstSInnerLoop) {
        Duplicate(nUpdateTmp, ConstInfo::FLOAT_ZERO, calCount);  // n1=n0
    } else {
        Sub(nUpdateTmp, nTmp, nValueUb[PreSoftmaxOutOffset], calCount);
    }
    PipeBarrier<PIPE_V>();
    // update n(i), DataCopy not support when calCount is not align 32B, so use Adds
    Adds(nValueUb[softmaxOutOffset], nTmp, ConstInfo::FLOAT_ZERO, calCount);
    PipeBarrier<PIPE_V>();

    // update softmax res
    LocalTensor<T> nUpdateTmp2 = nTmp[2 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    LocalTensor<KV_T> nTmp_KvT = nTmp[3 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)].template ReinterpretCast<KV_T>();
    LocalTensor<T> tmpCofUb = nTmp[4 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    LocalTensor<T> epsUb = nTmp[5 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Muls(nUpdateTmp2, softmaxMaxUb[softmaxOutOffset], RECIP_OF_LN2, calCount);
    PipeBarrier<PIPE_V>();
    Add(nTmp, nUpdateTmp2, nTmp, calCount);
    PipeBarrier<PIPE_V>();
    Muls(nTmp, nTmp, LN2, calCount);
    PipeBarrier<PIPE_V>();
    Exp(nTmp, nTmp, calCount);
    PipeBarrier<PIPE_V>();
    Cast(nTmp_KvT, nTmp, RoundMode::CAST_ROUND, calCount);  // fp32->fp16/bf16
    PipeBarrier<PIPE_V>();
    Cast(nUpdateTmp2, nTmp_KvT, RoundMode::CAST_NONE, calCount);  // fp16/bf16->fp32
    PipeBarrier<PIPE_V>();
    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        Mul(aMlaSumUb[softmaxOutOffset], softmaxSumUb[softmaxOutOffset], nUpdateTmp2, calCount);
    }
    if (actualColumnCount == 0) {
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        return;
    }
    LocalTensor<T> nTmp3 = nTmp[6 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Brcb(nTmp3, nUpdateTmp2, (dealRowCount + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    RowMuls(mmResUb, mmResUb, nTmp3, dealRowCount, columnCount, actualColumnCount);

    Div(tmpCofUb, nTmp, nUpdateTmp2, calCount);  // cof(i)=tmpS32/tmpS16
    if (info.isFirstSInnerLoop) {
        Duplicate(cofValueUb[softmaxOutOffset], (T)1.0, calCount);  // cof_0=1
        PipeBarrier<PIPE_V>();
        Div(epsUb, cofValueUb[softmaxOutOffset], tmpCofUb, calCount);  // 1 / cof(i)
    } else {
        PipeBarrier<PIPE_V>();
        Div(epsUb, cofValueUb[PreSoftmaxOutOffset], tmpCofUb, calCount);  // cof(i - 1) / cof(i)
    }
    PipeBarrier<PIPE_V>();

    Adds(cofValueUb[softmaxOutOffset], tmpCofUb, ConstInfo::FLOAT_ZERO, calCount);  // store cof(i)
    Adds(epsUb, epsUb, (T)(-1.0), calCount);                                        // cof(i - 1) / cof(i) - 1
    PipeBarrier<PIPE_V>();
    Muls(epsUb, epsUb, (T)1.5, calCount);  // (cof(i - 1) - cof(i)) / cof(i) * 1.5

    Maxs(nUpdateTmp, nUpdateTmp, (T)(-30.0), calCount);  // N = max(n(i) - n(i-1), -30)
    PipeBarrier<PIPE_V>();
    Adds(epsUb, epsUb, (T)(0.000001), calCount);
    PipeBarrier<PIPE_V>();
    Add(nUpdateTmp, nUpdateTmp, epsUb, calCount);
    PipeBarrier<PIPE_V>();
    Muls(nUpdateTmp, nUpdateTmp, FLOAT_E_SCALAR, calCount);  // N = N * pow(2, 23)
    PipeBarrier<PIPE_V>();

    // nUpdate int32 out
    LocalTensor<int32_t> tmQue = outputBuff2.Get<int32_t>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    LocalTensor<int32_t> nInt32Out = tmQue[startRow];  // 缓存nUpdate

    Cast(nInt32Out, nUpdateTmp, RoundMode::CAST_ROUND, dealRowCount);
    PipeBarrier<PIPE_V>();

    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                    uint32_t startRow, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t loopId)
{
    uint32_t computeSize = dealRowCount * columnCount;
    uint64_t inOutGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.mmResUbSize +
                             (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow) * columnCount;
    LocalTensor<MM1_OUT_T> mmResUb = inputBuff1.Get<MM1_OUT_T>();
    mmResUb = mmResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM1_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    DataCopy(mmResUb, mm1ResGm[inOutGmOffset], computeSize);
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (loopId == 0) {
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    ElewiseCompute(info, mmResUb, dealRowCount, columnCount);

    PipeBarrier<PIPE_V>();
    LocalTensor<T> tmpAFloorUb = tmpBuff1.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();

    SoftmaxFlashV2Compute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                          info.actualSingleProcessSInnerSize);

    PipeBarrier<PIPE_V>();
    AmlaVecCompute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                   info.actualSingleProcessSInnerSize);

    PipeBarrier<PIPE_V>();
    LocalTensor<KV_T> tmpMMResCastTensor = outputBuff1.Get<KV_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);

    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, computeSize);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(vec1ResGm[inOutGmOffset], tmpMMResCastTensor, computeSize);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SetBmm2FirstSInnerBias(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    uint32_t mSplitSize = 16U;
    uint64_t baseoffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                          (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM) * constInfo.headDim;
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    LocalTensor<int32_t> tmpTensor = outputBuff1.Get<int32_t>();
    Duplicate(tmpTensor, static_cast<int32_t>(394264576),
              mSplitSize * constInfo.headDim);  // 394264576 : fp32下2^(-80)的二进制表示对应的int32数值
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    for (uint32_t loop = 0; loop < loopCount; loop++) {
        DataCopy(mm2ResInt32Gm[baseoffset + loop * mSplitSize * constInfo.headDim], tmpTensor,
                 mSplitSize * constInfo.headDim);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessAmlaNupdate(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    if (info.isFirstSInnerLoop) {
        SetBmm2FirstSInnerBias(info, mSplitInfo);
        return;
    }

    LocalTensor<int32_t> nUpdateTensor = outputBuff2.Get<int32_t>();  // shape:1/2*s1*g
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);

    constexpr uint32_t dGroupSize = 128U;
    constexpr uint32_t mSplitSize =
        64U;  // tmpQue size 32KB，一次只能处理64个N，最大保存的数据大小：64*128*sizeof(int32)
    constexpr uint32_t ONE_BLOCK_SIZE = 32U;  // 32B

    uint32_t subMSize = SFAAlign(mSplitInfo.vecDealM, 16U);
    uint16_t elementPerBlock = ONE_BLOCK_SIZE / sizeof(int32_t);  // 单个datablock的元素数，int32_t类型的为32/4=8
    uint32_t loopCount = (subMSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = subMSize - (loopCount - 1) * mSplitSize;  // 尾块

    for (uint32_t loop = 0, processMSize = mSplitSize; loop < loopCount; loop++) {
        if (loop == (loopCount - 1)) {
            processMSize = tailSplitSize;
        }
        LocalTensor<int32_t> tmpQue = outputBuff1.Get<int32_t>();

        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
        // (m,1)单次brcb扩充成(m,8), 重复16次, 扩充为(m,128)
        for (uint32_t i = 0; i < dGroupSize / elementPerBlock; i++) {
            Brcb(tmpQue[i * elementPerBlock], nUpdateTensor[loop * mSplitSize],
                 static_cast<uint8_t>((processMSize + elementPerBlock - 1) / elementPerBlock),
                 {static_cast<uint16_t>(
                      dGroupSize / elementPerBlock),  // 单次迭代内，目的操作数不同datablock间地址步长,单位为datablock
                  static_cast<uint16_t>(dGroupSize)});  // 相邻迭代间，目的操作数相同datablock地址步长
        }

        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);

        uint64_t baseoffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                              (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + loop * mSplitSize) * constInfo.headDim;

        SetAtomicAdd<int32_t>();
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = static_cast<uint16_t>(processMSize);
        dataCopyParams.blockLen = dGroupSize * sizeof(int32_t) / ONE_BLOCK_SIZE;  // 每个block是128个元素，单位为32B
        dataCopyParams.srcStride = 0;  // 前面一个数据块的尾与后面数据块的头的间隔
        dataCopyParams.dstStride =
            static_cast<uint16_t>((constInfo.headDim - dGroupSize) * sizeof(int32_t) / ONE_BLOCK_SIZE);  // 单位为32B
        for (uint32_t i = 0; i < constInfo.headDim / dGroupSize; i++) {                                  // 4=512/128
            DataCopy(mm2ResInt32Gm[baseoffset + i * dGroupSize], tmpQue, dataCopyParams);
        }
        SetAtomicNone();
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint32_t mSplitSize = info.actualSingleProcessSInnerSize == 0
                              ? 16
                              : BASE_BLOCK_MAX_ELEMENT_NUM / info.actualSingleProcessSInnerSizeAlign;
    // 1. 向下8对齐是因为UB操作至少32B
    // 2. info.actualSingleProcessSInnerSizeAlign最大512, mSplitSize可以确保最小为16
    mSplitSize = mSplitSize / 8 * 8;

    if (mSplitSize > mSplitInfo.vecDealM) {
        mSplitSize = mSplitInfo.vecDealM;
    }
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mSplitInfo.vecDealM - (loopCount - 1) * mSplitSize;

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = 256 * sizeof(int32_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        DataCopyPadExtParams<int32_t> padParams;
        // 额外偏移128个元素，避免不同loop下v0和v1互相影响
        DataCopyPad(v0ValidSizeUb_[128], kvValidSizeGm_[info.loop % MERGE_CACHE_GM_BUF_NUM * (128 * 2)], dataCopyParams,
                    padParams);
        SetFlag<HardEvent::MTE2_S>(0);
        if (unlikely(loopCount == 0)) {
            // scalar同步影响较大，挪到循环内部进行
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm1ResBaseBlock(info, mSplitInfo, i * mSplitSize, dealSize, info.actualSingleProcessSInnerSizeAlign, i);
        pingpongFlag ^= 1;  // pingpong 0 1切换
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::GetRealS2Idx(int64_t s2GmOffset, int64_t &realS2Idx,
                                                            int64_t topkGmBaseOffset, const RunInfo &runInfo)
{
    int64_t topkGmIdx = (s2GmOffset + runInfo.s2Idx * constInfo.s2BaseSize) >> sparseBlockShift_;
    if (unlikely(topkGmIdx >= constInfo.sparseBlockCount)) {
        realS2Idx = -1;
        return;
    }
    if (constInfo.sparseBlockSize == 1) {
        realS2Idx = topkGm_.GetValue(topkGmBaseOffset + topkGmIdx);
    } else {
        realS2Idx = (static_cast<int64_t>(topkGm_.GetValue(topkGmBaseOffset + topkGmIdx)) << sparseBlockShift_) +
                    ((s2GmOffset + runInfo.s2Idx * constInfo.s2BaseSize) & sparseBlockMask_);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::GetRealS2IdxCached(int64_t s2GmOffset, int64_t &realS2Idx,
                                                                  int64_t topkGmBaseOffset, int64_t topkIdxStart,
                                                                  const LocalTensor<int32_t> &topkUb,
                                                                  const RunInfo &runInfo)
{
    int64_t s2Linear = s2GmOffset + runInfo.s2Idx * constInfo.s2BaseSize;
    int64_t topkGmIdx = (constInfo.sparseBlockSize == 1) ? s2Linear : (s2Linear >> sparseBlockShift_);
    if (unlikely(topkGmIdx >= constInfo.sparseBlockCount)) {
        realS2Idx = -1;
        return;
    }
    int64_t cacheIdx = topkGmIdx - topkIdxStart;
    int32_t topkVal = (cacheIdx >= 0 && cacheIdx < static_cast<int64_t>(kMaxTopkCache))
                          ? topkUb.GetValue(cacheIdx)
                          : topkGm_.GetValue(topkGmBaseOffset + topkGmIdx);
    if (constInfo.sparseBlockSize == 1) {
        realS2Idx = static_cast<int64_t>(topkVal);
    } else {
        realS2Idx = (static_cast<int64_t>(topkVal) << sparseBlockShift_) + (s2Linear & sparseBlockMask_);
    }
}

template <typename SFAT>
__aicore__ inline int64_t SFAVectorService<SFAT>::GetKeyGmOffset(int64_t realS2Idx, const RunInfo &runInfo,
                                                                 int64_t s2IdLimit)
{
    return GetKeyGmOffsetCached(realS2Idx, runInfo, s2IdLimit);
}

template <typename SFAT>
__aicore__ inline int64_t SFAVectorService<SFAT>::GetKeyGmOffsetCached(int64_t realS2Idx, const RunInfo &runInfo,
                                                                       int64_t s2IdLimit)
{
    if (realS2Idx < 0 || realS2Idx >= s2IdLimit) {
        return -1;
    }
    int64_t realKeyGmOffset = 0;
    if constexpr (PAGE_ATTENTION) {
        int64_t blkTableIdx = 0;
        int64_t blkTableOffset = 0;
        if (kvBlockIsPow2_) {
            blkTableIdx = realS2Idx >> kvBlockShift_;
            blkTableOffset = realS2Idx & kvBlockMask_;
        } else {
            blkTableIdx = realS2Idx / constInfo.kvCacheBlockSize;
            blkTableOffset = realS2Idx % constInfo.kvCacheBlockSize;
        }
        int64_t blkId = 0;
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            if (blkTableIdx >= 0 && blkTableIdx < static_cast<int64_t>(cachedBlkCount_)) {
                blkId = static_cast<int64_t>(blkTableUb_.GetValue(blkTableIdx));
            } else {
                blkId = static_cast<int64_t>(
                    blkTableGm_.GetValue(static_cast<uint64_t>(runInfo.bIdx) * constInfo.maxBlockNumPerBatch +
                                         static_cast<uint64_t>(blkTableIdx)));
            }
        } else {
            blkId = static_cast<int64_t>(
                blkTableGm_.GetValue(static_cast<uint64_t>(runInfo.bIdx) * constInfo.maxBlockNumPerBatch +
                                     static_cast<uint64_t>(blkTableIdx)));
        }
        if (kvBlockIsPow2_) {
            realKeyGmOffset = (blkId << kvBlockShift_) * static_cast<int64_t>(constInfo.kvHeadNum) + blkTableOffset;
        } else {
            realKeyGmOffset =
                blkId * static_cast<int64_t>(constInfo.kvCacheBlockSize) * static_cast<int64_t>(constInfo.kvHeadNum) +
                blkTableOffset;
        }
    } else {
        realKeyGmOffset =
            (runInfo.tensorBOffset + realS2Idx * constInfo.kvHeadNum * constInfo.headDim) / constInfo.headDim;
    }
    return realKeyGmOffset;
}

template <typename SFAT>
__aicore__ inline int64_t SFAVectorService<SFAT>::GetKeyRopeGmOffset(int64_t realS2Idx, const RunInfo &runInfo,
                                                                     int64_t s2IdLimit)
{
    if (realS2Idx < 0 || realS2Idx >= s2IdLimit) {
        return -1;
    }
    int64_t realKeyRopeGmOffset = 0;
    realKeyRopeGmOffset =
        (runInfo.tensorBRopeOffset + realS2Idx * constInfo.kvHeadNum * constInfo.headDimRope) / constInfo.headDimRope;
    return realKeyRopeGmOffset;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                              int64_t realS2Idx, int64_t keyBNBOffset,
                                                              int64_t s2IdLimit, const RunInfo &runInfo)
{
    if (keyBNBOffset < 0) {
        return;
    }
    int64_t validS2Count =
        (realS2Idx + constInfo.sparseBlockSize > s2IdLimit ? s2IdLimit - realS2Idx : constInfo.sparseBlockSize);
    DataCopyExtParams intriParams;
    intriParams.blockLen = validS2Count * constInfo.headDim * sizeof(KV_T);
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 + (mte2Size - mte3Size) * constInfo.headDim],
                keyGm_[keyBNBOffset * constInfo.headDim], intriParams, padParams);
    intriParams.blockLen = validS2Count * constInfo.headDimRope * sizeof(KV_T);

    DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 + (mte2Size - mte3Size) * constInfo.headDimRope],
                keyRopeGm_[keyBNBOffset * constInfo.headDimRope], intriParams, padParams);
    mte2Size += validS2Count;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                        int64_t realS2Idx1, int64_t realS2Idx2, const RunInfo &runInfo)
{
    int64_t s2IdLimit = runInfo.curActualSeqLenOri;
    if (constInfo.sparseMode == 3) {
        s2IdLimit = runInfo.curActualSeqLenOri - runInfo.actS1Size + runInfo.gS1Idx / constInfo.gSize + 1;
    }

    int64_t keyOffset1 = GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
    int64_t keyOffset2 = GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
    if (unlikely(keyOffset1 < 0 && keyOffset2 < 0)) {
        return;
    }

    if constexpr (kInt8Kv) {
        const uint32_t rowBytes = kPackedKvRowBytes;
        const uint8_t padding = (32U - rowBytes % 32U) % 32U;
        const DataCopyExtParams copy{1, rowBytes, 0, 0, 0};
        const DataCopyPadExtParams<int8_t> pad{true, 0, padding, 0};
        auto packed = inputBuff1.Get<int8_t>()[mergeMte3Idx % 2 * INPUT1_BUFFER_OFFSET];
        const int64_t offsets[] = {keyOffset1, keyOffset2};
        for (int64_t offset : offsets) {
            if (offset >= 0) {
                DataCopyPad(packed[(mte2Size - mte3Size) * kPackedStride],
                            packedKvGm_[offset * static_cast<int64_t>(rowBytes)], copy, pad);
                ++mte2Size;
            }
        }
        return;
    }

    int64_t keySrcStride = 0;
    int64_t keyRopeSrcStride = 0;
    if constexpr (PAGE_ATTENTION) {
        int64_t blkTableSrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) : (keyOffset2 - keyOffset1)) -
                                     constInfo.sparseBlockSize);
        keySrcStride = blkTableSrcStride * constInfo.headDim * sizeof(KV_T);
        keyRopeSrcStride = blkTableSrcStride * constInfo.headDimRope * sizeof(KV_T);
    } else {
        int64_t keyRopeOffset1 = GetKeyRopeGmOffset(realS2Idx1, runInfo, s2IdLimit);
        int64_t keyRopeOffset2 = GetKeyRopeGmOffset(realS2Idx2, runInfo, s2IdLimit);
        keySrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) : (keyOffset2 - keyOffset1)) -
                        constInfo.sparseBlockSize) *
                       constInfo.headDim * sizeof(KV_T);
        keyRopeSrcStride =
            ((keyRopeOffset1 > keyRopeOffset2 ? (keyRopeOffset1 - keyRopeOffset2) : (keyRopeOffset2 - keyRopeOffset1)) -
             constInfo.sparseBlockSize) *
            constInfo.headDimRope * sizeof(KV_T);
    }

    if (unlikely(keySrcStride >= INT32_MAX || keySrcStride < 0 ||
                 (!PAGE_ATTENTION && (keyRopeSrcStride >= INT32_MAX || keyRopeSrcStride < 0)) ||
                 realS2Idx1 + constInfo.sparseBlockSize >= s2IdLimit ||
                 realS2Idx2 + constInfo.sparseBlockSize >= s2IdLimit)) {
        // stride溢出、stride为负数、s2超长等异常场景，还原成2条搬运指令
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx1, keyOffset1, s2IdLimit, runInfo);
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx2, keyOffset2, s2IdLimit, runInfo);
    } else {
        DataCopyExtParams intriParams;
        intriParams.blockLen = constInfo.sparseBlockSize * constInfo.headDim * sizeof(KV_T);
        intriParams.blockCount = (keyOffset1 >= 0) + (keyOffset2 >= 0);
        intriParams.dstStride = 0;
        intriParams.srcStride = keySrcStride;
        DataCopyPadExtParams<KV_T> padParams;

        int64_t startGmOffset = keyOffset1 > -1 ? keyOffset1 : keyOffset2;
        if (keyOffset2 > -1 && keyOffset2 < keyOffset1) {
            startGmOffset = keyOffset2;
        }
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 + (mte2Size - mte3Size) * constInfo.headDim],
                    keyGm_[startGmOffset * constInfo.headDim], intriParams, padParams);

        intriParams.blockLen = constInfo.sparseBlockSize * constInfo.headDimRope * sizeof(KV_T);
        intriParams.dstStride = 0;
        intriParams.srcStride = keyRopeSrcStride;
        DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 + (mte2Size - mte3Size) * constInfo.headDimRope],
                    keyRopeGm_[startGmOffset * constInfo.headDimRope], intriParams, padParams);
        mte2Size += ((keyOffset1 > -1) + (keyOffset2 > -1)) * constInfo.sparseBlockSize;
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::DequantAndStoreInt8Batch(uint32_t rows, int64_t s2GmStartOffset,
                                                                        int64_t mte3Offset, uint32_t pingPong,
                                                                        const RunInfo &runInfo)
{
    // Single-pass 16-row INT8 dequant:
    //   inputBuff1[pingPong][0..16KB)     : packed INT8 rows (<= 16 * 672 = 10.75 KB)
    //   inputBuff1[pingPong][16KB..32KB)  : widened FP16 -> output BF16 latent (16 * 512 * 2 = 16 KB)
    //   tmpBuff1 (32 KB)                  : FP32 scratch (16 * 512 * 4 = 32 KB)
    WaitFlag<AscendC::HardEvent::MTE2_V>(pingPong);
    constexpr uint32_t latentDim = kSfaPackedKvLatentDim;
    constexpr uint32_t tile = kSfaPackedKvQuantBlockSize;
    const uint32_t totalElems = rows * latentDim;
    auto packed = inputBuff1.Get<int8_t>()[pingPong * INPUT1_BUFFER_OFFSET];
    auto widened =
        inputBuff1.Get<half>()[(pingPong * INPUT1_BUFFER_OFFSET + ConstInfo::BUFFER_SIZE_BYTE_16K) / sizeof(half)];
    LocalTensor<KV_T> latent =
        inputBuff1.Get<KV_T>()[(pingPong * INPUT1_BUFFER_OFFSET + ConstInfo::BUFFER_SIZE_BYTE_16K) / sizeof(KV_T)];
    LocalTensor<KV_T> rope = ropeMergUb_[pingPong * kMergeRows * kSfaPackedKvRopeDim];
    auto scratch = tmpBuff1.Get<float>();
    // The first 8 KiB of inputBuff2 contain the two RoPE tiles.
    auto broadcastScales = inputBuff2.Get<float>()[ConstInfo::BUFFER_SIZE_BYTE_8K / sizeof(float)];
    auto scaleRows = broadcastScales[1280];
    for (uint32_t offset = 0; offset < latentDim; offset += tile) {
        Cast(widened[offset], packed[offset], RoundMode::CAST_NONE, tile, static_cast<uint8_t>(rows),
             {1, 1, latentDim * sizeof(half) / BYTE_BLOCK, kPackedStride / BYTE_BLOCK});
    }
    const uint32_t rowBytes = kPackedKvRowBytes;
    auto scale = packed[rowBytes - kSfaPackedKvScaleBytes].template ReinterpretCast<float>();
    const DataCopyParams scaleCopy{static_cast<uint16_t>(rows), 1, kPackedStride / BYTE_BLOCK - 1, 0};
    DataCopy(scaleRows, scale, scaleCopy);
    PipeBarrier<PIPE_V>();
    Brcb(broadcastScales, scaleRows, static_cast<uint8_t>(rows), {1, 4});
    PipeBarrier<PIPE_V>();

    Cast(scratch, widened, RoundMode::CAST_NONE, totalElems);
    PipeBarrier<PIPE_V>();
    for (uint32_t tileIdx = 0; tileIdx < latentDim / tile; ++tileIdx) {
        const uint32_t tileOff = tileIdx * tile;
        const uint32_t scaleOff = tileIdx * 8U;
        Mul(scratch[tileOff], scratch[tileOff], broadcastScales[scaleOff], FP32_REPEAT_ELEMENT_NUM,
            static_cast<uint8_t>(rows), {1, 1, 0, 64, 64, 4});
        Mul(scratch[tileOff + FP32_REPEAT_ELEMENT_NUM], scratch[tileOff + FP32_REPEAT_ELEMENT_NUM],
            broadcastScales[scaleOff], FP32_REPEAT_ELEMENT_NUM, static_cast<uint8_t>(rows), {1, 1, 0, 64, 64, 4});
    }
    PipeBarrier<PIPE_V>();
    Cast(latent, scratch, RoundMode::CAST_RINT, totalElems);
    if constexpr (HAS_ROPE) {
        auto inputRope = packed[latentDim].template ReinterpretCast<KV_T>();
        Copy(rope, inputRope, kSfaPackedKvRopeDim, static_cast<uint8_t>(rows),
             {1, 1, kSfaPackedKvRopeDim * sizeof(KV_T) / BYTE_BLOCK, kPackedStride / BYTE_BLOCK});
    }
    SetFlag<AscendC::HardEvent::V_MTE3>(pingPong);
    WaitFlag<AscendC::HardEvent::V_MTE3>(pingPong);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = rows;
    dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    DataCopyPad(kvMergeGm_[runInfo.loop % 4 * kS2WorkspaceStride * kKvMergeHeadStride +
                           (s2GmStartOffset + mte3Offset) * constInfo.headDim],
                latent, dataCopyParams);
    if constexpr (HAS_ROPE) {
        dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
        DataCopyPad(
            kvMergeGm_[runInfo.loop % 4 * kS2WorkspaceStride * kKvMergeHeadStride +
                       kS2WorkspaceStride * constInfo.headDim + (s2GmStartOffset + mte3Offset) * constInfo.headDimRope],
            rope, dataCopyParams);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size,
                                                                 int64_t s2GmStartOffset, int64_t mergeMte3Idx,
                                                                 const RunInfo &runInfo)
{
    if (mte2Size <= mte3Size) {
        return;
    }
    const uint32_t rows = mte2Size - mte3Size;
    const uint32_t pingPong = mergeMte3Idx % 2;
    LocalTensor<KV_T> latent = kvMergUb_[pingPong * kMergeRows * kSfaPackedKvLatentDim];
    LocalTensor<KV_T> rope = ropeMergUb_[pingPong * kMergeRows * kSfaPackedKvRopeDim];
    if constexpr (kInt8Kv) {
        SetFlag<AscendC::HardEvent::MTE2_V>(pingPong);
        DequantAndStoreInt8Batch(rows, s2GmStartOffset, mte3Size, pingPong, runInfo);
    } else {
        SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = rows;
        dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(kvMergeGm_[runInfo.loop % 4 * kS2WorkspaceStride * kKvMergeHeadStride +
                               (s2GmStartOffset + mte3Size) * constInfo.headDim],
                    latent, dataCopyParams);

        if constexpr (HAS_ROPE) {
            dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
            DataCopyPad(kvMergeGm_[runInfo.loop % 4 * kS2WorkspaceStride * kKvMergeHeadStride +
                                   kS2WorkspaceStride * constInfo.headDim +
                                   (s2GmStartOffset + mte3Size) * constInfo.headDimRope],
                        rope, dataCopyParams);
        }
    }
}

// b s1 k
template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::MergeKv(const RunInfo &runInfo)
{
    int64_t s2ProcessSize = runInfo.actualSingleProcessSInnerSize;
    int64_t s2Pair = CeilDiv(s2ProcessSize, 2L * constInfo.sparseBlockSize);
    int64_t topkGmBaseOffset = static_cast<int64_t>(runInfo.topKBaseOffset);

    int64_t mergeMte3Idx = 0;
    int64_t mte2Size = 0;
    int64_t mte3Size = 0;
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);

    int64_t s2GmStartOffset = GetSubBlockIdx() == 0 ? 0 : CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize;
    int64_t s2GmLimit = GetSubBlockIdx() == 0 ? CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize : s2ProcessSize;
    if (s2GmLimit > s2ProcessSize) {
        s2GmLimit = s2ProcessSize;
    }

    const bool useUbCache = kInt8Kv || (PAGE_ATTENTION && constInfo.sparseBlockSize == 1);
    const int64_t s2Base = runInfo.s2Idx * constInfo.s2BaseSize;
    int64_t topkIdxStart = 0;
    LocalTensor<int32_t> topkUb = v0ValidSizeUb_[kTopkCacheOffset];
    if (useUbCache) {
        topkIdxStart = (constInfo.sparseBlockSize == 1) ? (s2GmStartOffset + s2Base)
                                                        : ((s2GmStartOffset + s2Base) >> sparseBlockShift_);
        int64_t topkIdxEnd = (constInfo.sparseBlockSize == 1) ? (s2GmLimit - 1 + s2Base)
                                                              : ((s2GmLimit - 1 + s2Base) >> sparseBlockShift_);
        const int64_t maxTopkIdx = static_cast<int64_t>(constInfo.sparseBlockCount) - 1;
        if (topkIdxEnd > maxTopkIdx) {
            topkIdxEnd = maxTopkIdx;
        }
        bool needMte2Wait = false;
        if constexpr (PAGE_ATTENTION) {
            if (runInfo.bIdx != cachedBlkBatchIdx_) {
                uint32_t copyCnt = constInfo.maxBlockNumPerBatch < kMaxBlkTableCache ? constInfo.maxBlockNumPerBatch
                                                                                     : kMaxBlkTableCache;
                if (copyCnt > 0) {
                    DataCopyExtParams blkCopy{1, copyCnt * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
                    DataCopyPadExtParams<int32_t> blkPad{false, 0, 0, 0};
                    DataCopyPad(blkTableUb_,
                                blkTableGm_[static_cast<uint64_t>(runInfo.bIdx) * constInfo.maxBlockNumPerBatch],
                                blkCopy, blkPad);
                    needMte2Wait = true;
                }
                cachedBlkBatchIdx_ = runInfo.bIdx;
                cachedBlkCount_ = copyCnt;
            }
        }
        if (topkIdxStart <= topkIdxEnd && s2GmStartOffset < s2GmLimit) {
            uint32_t topkCount = static_cast<uint32_t>(topkIdxEnd - topkIdxStart + 1);
            if (topkCount > kMaxTopkCache) {
                topkCount = kMaxTopkCache;
            }
            DataCopyExtParams topkCopy{1, topkCount * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> topkPad{false, 0, 0, 0};
            DataCopyPad(topkUb, topkGm_[topkGmBaseOffset + topkIdxStart], topkCopy, topkPad);
            needMte2Wait = true;
        }
        if (needMte2Wait) {
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }

#define APPEND_KV_RUN(KEY_OFF, CNT)                                                               \
    do {                                                                                          \
        const int64_t _keyOff = (KEY_OFF);                                                        \
        const uint32_t _cnt = (CNT);                                                              \
        if (canCoalesce && numRuns > 0U &&                                                        \
            runGmStarts[numRuns - 1U] + static_cast<int64_t>(runLens[numRuns - 1U]) == _keyOff) { \
            runLens[numRuns - 1U] = static_cast<uint16_t>(runLens[numRuns - 1U] + _cnt);          \
        } else {                                                                                  \
            runGmStarts[numRuns] = _keyOff;                                                       \
            runUbStarts[numRuns] = static_cast<uint16_t>(batchCount);                             \
            runLens[numRuns] = static_cast<uint16_t>(_cnt);                                       \
            numRuns++;                                                                            \
        }                                                                                         \
        batchCount += _cnt;                                                                       \
    } while (0)

    if constexpr (kInt8Kv) {
        if (constInfo.sparseBlockSize == 1) {
            int64_t s2IdLimit = runInfo.curActualSeqLenOri;
            if (constInfo.sparseMode == 3) {
                s2IdLimit = runInfo.curActualSeqLenOri - runInfo.actS1Size + runInfo.gS1Idx / constInfo.gSize + 1;
            }
            const uint32_t rowBytes = kPackedKvRowBytes;
            const uint8_t padding = (32U - rowBytes % 32U) % 32U;
            const DataCopyPadExtParams<int8_t> pad{true, 0, padding, 0};
            const bool canFastPa = PAGE_ATTENTION && kvBlockIsPow2_ && (constInfo.kvHeadNum == 1ULL);
            const bool canCoalesce = (constInfo.kvHeadNum == 1ULL);
            const uint32_t kvMask32 = static_cast<uint32_t>(kvBlockMask_);
            const uint32_t kvShift32 = kvBlockShift_;
            const int64_t s2Limit32 = s2IdLimit;
            const uint64_t blkTableRowBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo.maxBlockNumPerBatch;
            const uint32_t limitU = static_cast<uint32_t>(s2GmLimit);
            const uint32_t s2BaseU = static_cast<uint32_t>(s2Base);
            const uint32_t topkStartU = static_cast<uint32_t>(topkIdxStart);
            const uint32_t spCountU = constInfo.sparseBlockCount;

            bool hasPending = false;
            uint32_t pendingPingPong = 0U;
            uint32_t pendingRows = 0U;
            int64_t pendingMte3Offset = 0;
            uint32_t lastBlkIdx = UINT32_MAX;
            int64_t lastBlkBase = 0;

            for (uint32_t batchStart = static_cast<uint32_t>(s2GmStartOffset); batchStart < limitU;
                 batchStart += kInt8MergeRows) {
                const uint32_t batchEnd =
                    (batchStart + kInt8MergeRows < limitU) ? (batchStart + kInt8MergeRows) : limitU;
                const uint32_t pingPong = static_cast<uint32_t>(mergeMte3Idx) & 1U;
                auto packed = inputBuff1.Get<int8_t>()[pingPong * INPUT1_BUFFER_OFFSET];
                uint32_t batchCount = 0U;
                bool hitNegTopk = false;
                int64_t runGmStarts[kInt8MergeRows];
                uint16_t runUbStarts[kInt8MergeRows];
                uint16_t runLens[kInt8MergeRows];
                uint32_t numRuns = 0U;

                // Phase 1: pure scalar UB index resolution & run coalescing (no DataCopyPad).
                uint32_t pos = batchStart;
                while (pos < batchEnd) {
                    const uint32_t topkGmIdx = pos + s2BaseU;
                    if (unlikely(topkGmIdx >= spCountU)) {
                        hitNegTopk = true;
                        break;
                    }
                    const uint32_t cacheIdx = topkGmIdx - topkStartU;
                    const int32_t t0 = (cacheIdx < kMaxTopkCache) ? topkUb.GetValue(cacheIdx)
                                                                  : topkGm_.GetValue(topkGmBaseOffset + topkGmIdx);
                    if (unlikely(t0 < 0)) {
                        hitNegTopk = true;
                        break;
                    }
                    int64_t keyOffset = -1;
                    if (likely(canFastPa)) {
                        if (likely(static_cast<int64_t>(t0) < s2Limit32)) {
                            const uint32_t blkIdx = static_cast<uint32_t>(t0) >> kvShift32;
                            if (unlikely(blkIdx != lastBlkIdx)) {
                                const int64_t blkId =
                                    (blkIdx < cachedBlkCount_)
                                        ? static_cast<int64_t>(blkTableUb_.GetValue(blkIdx))
                                        : static_cast<int64_t>(blkTableGm_.GetValue(blkTableRowBase + blkIdx));
                                lastBlkIdx = blkIdx;
                                lastBlkBase = blkId << kvShift32;
                            }
                            keyOffset = lastBlkBase + static_cast<int64_t>(static_cast<uint32_t>(t0) & kvMask32);
                        }
                    } else {
                        keyOffset = GetKeyGmOffsetCached(static_cast<int64_t>(t0), runInfo, s2IdLimit);
                    }
                    if (likely(keyOffset >= 0)) {
                        APPEND_KV_RUN(keyOffset, 1U);
                    }
                    pos += 1U;
                }
                // Phase 2: pure PIPE_MTE2 burst issuing (no UB GetValue calls).
                if (batchCount > 0U) {
                    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(pingPong);
                    for (uint32_t r = 0U; r < numRuns; ++r) {
                        const DataCopyExtParams copy{runLens[r], rowBytes, 0, 0, 0};
                        DataCopyPad(packed[runUbStarts[r] * kPackedStride],
                                    packedKvGm_[runGmStarts[r] * static_cast<int64_t>(rowBytes)], copy, pad);
                    }
                    SetFlag<AscendC::HardEvent::MTE2_V>(pingPong);
                    if (hasPending) {
                        DequantAndStoreInt8Batch(pendingRows, s2GmStartOffset, pendingMte3Offset, pendingPingPong,
                                                 runInfo);
                        SetFlag<AscendC::HardEvent::MTE3_MTE2>(pendingPingPong);
                        mte3Size += pendingRows;
                    }
                    pendingPingPong = pingPong;
                    pendingRows = batchCount;
                    pendingMte3Offset = mte2Size;
                    mte2Size += batchCount;
                    hasPending = true;
                    mergeMte3Idx++;
                }
                if (hitNegTopk) {
                    break;
                }
            }
            if (hasPending) {
                DequantAndStoreInt8Batch(pendingRows, s2GmStartOffset, pendingMte3Offset, pendingPingPong, runInfo);
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(pendingPingPong);
                mte3Size += pendingRows;
            }
        } else {
            int64_t s2IdxArray0 = -1;
            int64_t s2IdxArray1 = -1;
            bool needWaitMte3ToMte2 = true;
            for (int64_t s2GmOffsetArray = s2GmStartOffset; s2GmOffsetArray < s2GmLimit;
                 s2GmOffsetArray += 2 * constInfo.sparseBlockSize) {
                if (needWaitMte3ToMte2) {
                    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
                    needWaitMte3ToMte2 = false;
                }
                GetRealS2IdxCached(s2GmOffsetArray, s2IdxArray0, topkGmBaseOffset, topkIdxStart, topkUb, runInfo);
                if (unlikely(s2IdxArray0 < 0)) {
                    CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                    mte3Size = mte2Size;
                    SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
                    mergeMte3Idx++;
                    break;
                }
                GetRealS2IdxCached(s2GmOffsetArray + constInfo.sparseBlockSize, s2IdxArray1, topkGmBaseOffset,
                                   topkIdxStart, topkUb, runInfo);
                CopyInKv(mte2Size, mte3Size, mergeMte3Idx, s2IdxArray0, s2IdxArray1, runInfo);
                if ((mte2Size - mte3Size + 2 * constInfo.sparseBlockSize > kInt8MergeRows) ||
                    s2GmOffsetArray + 2 * constInfo.sparseBlockSize >= s2GmLimit) {
                    CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                    mte3Size = mte2Size;
                    SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
                    mergeMte3Idx++;
                    needWaitMte3ToMte2 = true;
                }
            }
        }
    } else if (PAGE_ATTENTION && constInfo.sparseBlockSize == 1) {
        int64_t s2IdLimit = runInfo.curActualSeqLenOri;
        if (constInfo.sparseMode == 3) {
            s2IdLimit = runInfo.curActualSeqLenOri - runInfo.actS1Size + runInfo.gS1Idx / constInfo.gSize + 1;
        }
        const bool canFastPa = kvBlockIsPow2_ && (constInfo.kvHeadNum == 1ULL);
        const bool canCoalesce = (constInfo.kvHeadNum == 1ULL);
        const uint32_t kvMask32 = static_cast<uint32_t>(kvBlockMask_);
        const uint32_t kvShift32 = kvBlockShift_;
        const int64_t s2Limit32 = s2IdLimit;
        const uint64_t blkTableRowBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo.maxBlockNumPerBatch;
        const uint32_t limitU = static_cast<uint32_t>(s2GmLimit);
        const uint32_t s2BaseU = static_cast<uint32_t>(s2Base);
        const uint32_t topkStartU = static_cast<uint32_t>(topkIdxStart);
        const uint32_t spCountU = constInfo.sparseBlockCount;
        const uint32_t latentRowBytes = static_cast<uint32_t>(constInfo.headDim * sizeof(KV_T));
        const uint32_t ropeRowBytes = static_cast<uint32_t>(constInfo.headDimRope * sizeof(KV_T));
        const DataCopyPadExtParams<KV_T> padNone{false, 0, 0, 0};

        uint32_t lastBlkIdx = UINT32_MAX;
        int64_t lastBlkBase = 0;

        for (uint32_t batchStart = static_cast<uint32_t>(s2GmStartOffset); batchStart < limitU;
             batchStart += kMergeRows) {
            const uint32_t batchEnd = (batchStart + kMergeRows < limitU) ? (batchStart + kMergeRows) : limitU;
            const uint32_t pingPong = static_cast<uint32_t>(mergeMte3Idx) & 1U;
            uint32_t batchCount = 0U;
            bool hitNegTopk = false;
            int64_t runGmStarts[kMergeRows];
            uint16_t runUbStarts[kMergeRows];
            uint16_t runLens[kMergeRows];
            uint32_t numRuns = 0U;

            // Phase 1: pure scalar UB index resolution & run coalescing (no DataCopyPad).
            uint32_t pos = batchStart;
            while (pos < batchEnd) {
                const uint32_t topkGmIdx = pos + s2BaseU;
                if (unlikely(topkGmIdx >= spCountU)) {
                    hitNegTopk = true;
                    break;
                }
                const uint32_t cacheIdx = topkGmIdx - topkStartU;
                const int32_t t0 = (cacheIdx < kMaxTopkCache) ? topkUb.GetValue(cacheIdx)
                                                              : topkGm_.GetValue(topkGmBaseOffset + topkGmIdx);
                if (unlikely(t0 < 0)) {
                    hitNegTopk = true;
                    break;
                }
                int64_t keyOffset = -1;
                if (likely(canFastPa)) {
                    if (likely(static_cast<int64_t>(t0) < s2Limit32)) {
                        const uint32_t blkIdx = static_cast<uint32_t>(t0) >> kvShift32;
                        if (unlikely(blkIdx != lastBlkIdx)) {
                            const int64_t blkId =
                                (blkIdx < cachedBlkCount_)
                                    ? static_cast<int64_t>(blkTableUb_.GetValue(blkIdx))
                                    : static_cast<int64_t>(blkTableGm_.GetValue(blkTableRowBase + blkIdx));
                            lastBlkIdx = blkIdx;
                            lastBlkBase = blkId << kvShift32;
                        }
                        keyOffset = lastBlkBase + static_cast<int64_t>(static_cast<uint32_t>(t0) & kvMask32);
                    }
                } else {
                    keyOffset = GetKeyGmOffsetCached(static_cast<int64_t>(t0), runInfo, s2IdLimit);
                }
                if (likely(keyOffset >= 0)) {
                    APPEND_KV_RUN(keyOffset, 1U);
                }
                pos += 1U;
            }
            // Phase 2: pure PIPE_MTE2 burst issuing (no UB GetValue calls).
            if (batchCount > 0U) {
                WaitFlag<AscendC::HardEvent::MTE3_MTE2>(pingPong);
                for (uint32_t r = 0U; r < numRuns; ++r) {
                    const DataCopyExtParams copyLatent{runLens[r], latentRowBytes, 0, 0, 0};
                    DataCopyPad(kvMergUb_[pingPong * kMergeRows * constInfo.headDim +
                                          static_cast<uint64_t>(runUbStarts[r]) * constInfo.headDim],
                                keyGm_[runGmStarts[r] * static_cast<int64_t>(constInfo.headDim)], copyLatent, padNone);
                    if constexpr (HAS_ROPE) {
                        const DataCopyExtParams copyRope{runLens[r], ropeRowBytes, 0, 0, 0};
                        DataCopyPad(ropeMergUb_[pingPong * kMergeRows * constInfo.headDimRope +
                                                static_cast<uint64_t>(runUbStarts[r]) * constInfo.headDimRope],
                                    keyRopeGm_[runGmStarts[r] * static_cast<int64_t>(constInfo.headDimRope)], copyRope,
                                    padNone);
                    }
                }
                mte2Size += batchCount;
                CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                mte3Size = mte2Size;
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(pingPong);
                mergeMte3Idx++;
            }
            if (hitNegTopk) {
                break;
            }
        }
    } else {
        int64_t s2IdxArray0 = -1;
        int64_t s2IdxArray1 = -1;
        bool needWaitMte3ToMte2 = true;
        for (int64_t s2GmOffsetArray = s2GmStartOffset; s2GmOffsetArray < s2GmLimit;
             s2GmOffsetArray += 2 * constInfo.sparseBlockSize) {
            if (needWaitMte3ToMte2) {
                WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
                needWaitMte3ToMte2 = false;
            }
            GetRealS2Idx(s2GmOffsetArray, s2IdxArray0, topkGmBaseOffset, runInfo);
            if (unlikely(s2IdxArray0 < 0)) {
                CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                mte3Size = mte2Size;
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
                mergeMte3Idx++;
                break;
            }
            GetRealS2Idx(s2GmOffsetArray + constInfo.sparseBlockSize, s2IdxArray1, topkGmBaseOffset, runInfo);
            CopyInKv(mte2Size, mte3Size, mergeMte3Idx, s2IdxArray0, s2IdxArray1, runInfo);
            if ((mte2Size - mte3Size + 2 * constInfo.sparseBlockSize > 32) ||
                s2GmOffsetArray + 2 * constInfo.sparseBlockSize >= s2GmLimit) {
                CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                mte3Size = mte2Size;
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
                mergeMte3Idx++;
                needWaitMte3ToMte2 = true;
            }
        }
    }
#undef APPEND_KV_RUN

    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);

    if (unlikely(s2GmStartOffset + mte2Size < s2GmLimit)) {
        SetFlag<AscendC::HardEvent::MTE3_V>(0);
        WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        Duplicate(kvMergUb_, static_cast<KV_T>(0.0), constInfo.headDim);
        SetFlag<AscendC::HardEvent::V_MTE3>(0);
        WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        for (int64_t s2GmOffset = s2GmStartOffset + mte2Size; s2GmOffset < s2GmLimit; s2GmOffset++) {
            DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * kS2WorkspaceStride * kKvMergeHeadStride +
                                   s2GmOffset * constInfo.headDim],
                        kvMergUb_, dataCopyParams);
        }
        if constexpr (HAS_ROPE) {
            dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
            for (int64_t s2GmOffset = s2GmStartOffset + mte2Size; s2GmOffset < s2GmLimit; s2GmOffset++) {
                DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * kS2WorkspaceStride * kKvMergeHeadStride +
                                       kS2WorkspaceStride * constInfo.headDim + s2GmOffset * constInfo.headDimRope],
                            kvMergUb_, dataCopyParams);
            }
        }
    }
    v0ValidSizeUb_.SetValue(runInfo.loop % MERGE_CACHE_GM_BUF_NUM, mte2Size);
    SetFlag<AscendC::HardEvent::S_MTE3>(1);
    WaitFlag<AscendC::HardEvent::S_MTE3>(1);
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = 128 * sizeof(int32_t);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(kvValidSizeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * (128 * 2) + GetSubBlockIdx() * 128],
                v0ValidSizeUb_, dataCopyParams);
    SetFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
    return;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec1L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM
                                                              : (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }

        CrossCoreWaitFlag(constInfo.syncC1V1);
        // vec1 compute
        ProcessVec1SingleBuf(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C2);
        CrossCoreWaitFlag(constInfo.syncC2V1);
        // add nUpdate to mm2ResGm
        if (info.actualSingleProcessSInnerSize != 0) {
            ProcessAmlaNupdate(info, mSplitInfo);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1NupdateC2);
        }
        // move lse for flash decode or FA
        if (info.s2Idx == info.curSInnerLoopTimes - 1 && (constInfo.returnSoftmaxLse || info.tndIsS2SplitCore)) {
            uint32_t outIdx = info.loop % (constInfo.preLoadNum);
            auto sumTensor = softmaxSumUb[outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
            auto maxTensor = softmaxMaxUb[outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
            if (constInfo.returnSoftmaxLse) {
                CopyFALseToGm(info, mSplitInfo, sumTensor, maxTensor);
            }
            if (info.tndIsS2SplitCore) {
                if constexpr (FLASH_DECODE) {
                    ComputeLogSumExpAndCopyToGm(info, mSplitInfo, sumTensor, maxTensor);
                }
            }
        }
    }
}

template <typename SFAT>
__aicore__ inline uint64_t SFAVectorService<SFAT>::CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx)
{
    return 0;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (info.s2Idx + 1 != info.curSInnerLoopTimes) {
        return;
    }
    if (mSplitInfo.vecDealM == 0) {
        return;
    }

    ProcessVec2Inner(info, mSplitInfo, 0, mSplitInfo.vecDealM);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec2L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM
                                                              : (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }
        CrossCoreWaitFlag(constInfo.syncC2V2);
        ProcessVec2SingleBuf(info, mSplitInfo);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                uint32_t mStartRow, uint32_t mDealSize)
{
    uint32_t mSplitSize = (ConstInfo::BUFFER_SIZE_BYTE_32K / sizeof(T)) / constInfo.headDim;
    if (mSplitSize > mDealSize) {
        mSplitSize = mDealSize;
    }

    uint32_t loopCount = (mDealSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mDealSize - (loopCount - 1) * mSplitSize;
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm2ResBaseBlock(info, mSplitInfo, i * mSplitSize + mStartRow, dealSize, constInfo.headDim,
                             constInfo.headDim);
        pingpongFlag ^= 1;  // pingpong 0 1切换
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::GetConfusionTransposeTiling(int64_t numR, int64_t numC,
                                                                           const uint32_t stackBufferSize,
                                                                           const uint32_t typeSize,
                                                                           ConfusionTransposeTiling &tiling)
{
    (void)stackBufferSize;
    uint32_t blockSize = ONE_BLK_SIZE / typeSize;
    uint32_t height = numC;
    uint32_t width = numR;
    uint32_t highBlock = height / BLOCK_CUBE;
    uint32_t stride = height * blockSize * typeSize / ONE_BLK_SIZE;
    uint32_t repeat = width / blockSize;

    tiling.param0 = blockSize;
    tiling.param1 = height;
    tiling.param2 = width;
    tiling.param3 = highBlock;
    tiling.param4 = stride;
    tiling.param5 = repeat;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                                 uint32_t wsMStart, uint32_t dealRowCount,
                                                                 uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> tmp = outputBuff1.Get<T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(tmp, bmm2ResUb, columnCount * dealRowCount);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    uint64_t accumTmpOutNum = CalcAccumOffset(info.bIdx, info.gS1Idx);
    uint64_t offset =
        accumTmpOutNum * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim +               // taskoffset
        info.tndCoreStartKVSplitPos * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim +  // 份数offset
        wsMStart * actualColumnCount;                                                                  // m轴offset
    GlobalTensor<T> dst = accumOutGm[offset];
    if (info.actualSingleProcessSInnerSize == 0) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = dealRowCount;
        dataCopyParams.blockLen = actualColumnCount * sizeof(T);
        dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(dst, tmp, dataCopyParams);
    } else {
        matmul::InitOutput<T>(dst, dealRowCount * actualColumnCount, ConstInfo::FLOAT_ZERO);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb,
                                                                    uint32_t wsMStart, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[info.attenOutOffset + wsMStart * actualColumnCount], attenOutUb, dataCopyParams);
    return;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                                  uint32_t wsMStart, uint32_t dealRowCount,
                                                                  uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputBuff1.Get<OUT_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    if constexpr (IsSameType<OUT_T, bfloat16_t>::value) {  // bf16 采取四舍六入五成双模式
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, dealRowCount * columnCount);
    } else {
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, dealRowCount * columnCount);
    }

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    Bmm2DataCopyOutTrans(info, tmpBmm2ResCastTensor, wsMStart, dealRowCount, columnCount, actualColumnCount);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                              uint32_t wsMStart, uint32_t dealRowCount,
                                                              uint32_t columnCount, uint32_t actualColumnCount)
{
    if constexpr (FLASH_DECODE) {
        if (info.tndIsS2SplitCore) {
            Bmm2FDDataCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        } else {
            Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        }
    } else {
        Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                    uint32_t startRow, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t mStart = mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow;
    uint64_t srcGmOffset =
        (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + mStart * columnCount;
    LocalTensor<MM2_OUT_T> tmpBmm2ResUb = inputBuff1.Get<MM2_OUT_T>();
    tmpBmm2ResUb = tmpBmm2ResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    DataCopy(tmpBmm2ResUb, mm2ResGm[srcGmOffset], vec2ComputeSize);

    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    // 将绝对值大于1e10的数置为0
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    bmm2ResUb.SetSize(vec2ComputeSize);
    LocalTensor<T> absBmm2ResUb = bmm2ResUb.template ReinterpretCast<T>();
    Abs(absBmm2ResUb, tmpBmm2ResUb, vec2ComputeSize);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint8_t> cmpMaskUb = absBmm2ResUb.template ReinterpretCast<uint8_t>();
    CompareScalar(cmpMaskUb, absBmm2ResUb, (T)1e10, CMPMODE::LE, vec2ComputeSize);
    PipeBarrier<PIPE_V>();
    Select(tmpBmm2ResUb, cmpMaskUb, tmpBmm2ResUb, ConstInfo::FLOAT_ZERO, SELMODE::VSEL_TENSOR_SCALAR_MODE,
           vec2ComputeSize);
    PipeBarrier<PIPE_V>();
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t idx = info.loop % (constInfo.preLoadNum);
    LocalTensor<T> tmpSumUb = v0ValidSizeBuff.Get<T>()[384];  // sumUb用临时内存 16 * 32B  = 512B
    Brcb(tmpSumUb, aMlaSumUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset], (dealRowCount + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    RowDivs(bmm2ResUb, tmpBmm2ResUb, tmpSumUb, dealRowCount, columnCount, actualColumnCount);
    PipeBarrier<PIPE_V>();
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    Bmm2ResCopyOut(info, bmm2ResUb, mStart, dealRowCount, columnCount, actualColumnCount);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub,
                                                       LocalTensor<float> src1Ub, uint32_t dealRowCount,
                                                       uint32_t columnCount, uint32_t actualColumnCount)
{
    // divs by row, 每行的元素除以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] / src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount], src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    uint32_t dtypeMask = FP32_REPEAT_ELEMENT_NUM;
    uint32_t dLoop = actualColumnCount / dtypeMask;
    uint32_t dRemain = actualColumnCount % dtypeMask;

    BinaryRepeatParams repeatParamsDiv;
    repeatParamsDiv.src0BlkStride = 1;
    repeatParamsDiv.src1BlkStride = 0;
    repeatParamsDiv.dstBlkStride = 1;
    repeatParamsDiv.src0RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsDiv.src1RepStride = 1;
    repeatParamsDiv.dstRepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    uint32_t columnRepeatCount = dLoop;
    if (columnRepeatCount <= dealRowCount) {
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dLoop; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub, dtypeMask, dealRowCount, repeatParamsDiv);
            offset += dtypeMask;
        }
    } else {
        BinaryRepeatParams columnRepeatParams;
        columnRepeatParams.src0BlkStride = 1;
        columnRepeatParams.src1BlkStride = 0;
        columnRepeatParams.dstBlkStride = 1;
        columnRepeatParams.src0RepStride = 8;  // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
        columnRepeatParams.src1RepStride = 0;
        columnRepeatParams.dstRepStride = 8;  // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dealRowCount; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub[i * FP32_BLOCK_ELEMENT_NUM], dtypeMask, columnRepeatCount,
                columnRepeatParams);
            offset += columnCount;
        }
    }
    if (dRemain > 0) {
        Div(dstUb[dLoop * dtypeMask], src0Ub[dLoop * dtypeMask], src1Ub, dRemain, dealRowCount, repeatParamsDiv);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub,
                                                       LocalTensor<T> src1Ub, uint32_t dealRowCount,
                                                       uint32_t columnCount, uint32_t actualColumnCount)
{
    // muls by row, 每行的元素乘以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] * src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount] src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    // dealRowCount is repeat times, must be less 256
    uint32_t repeatElementNum = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockElementNum = FP32_BLOCK_ELEMENT_NUM;

    if constexpr (std::is_same<T, half>::value) {
        // 此限制由于每个repeat至多连续读取256B数据
        repeatElementNum = FP32_REPEAT_ELEMENT_NUM * 2;  // 256/4 * 2=128
        blockElementNum = FP32_BLOCK_ELEMENT_NUM * 2;    // 32/4 * 2 = 16
    }

    // 每次只能连续读取256B的数据进行计算，故每次只能处理256B/sizeof(dType)=
    // 列方向分dLoop次，每次处理8列数据
    uint32_t dLoop = actualColumnCount / repeatElementNum;
    uint32_t dRemain = actualColumnCount % repeatElementNum;
    // REPEATE_STRIDE_UP_BOUND=256， 此限制由于src0RepStride数据类型为uint8之多256个datablock间距
    if (columnCount < REPEATE_STRIDE_UP_BOUND * blockElementNum) {
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = columnCount / blockElementNum;
        repeatParams.src1RepStride = 1;
        repeatParams.dstRepStride = columnCount / blockElementNum;

        // 如果以列为repeat所处理的次数小于行处理次数，则以列方式处理。反之则以行进行repeat处理
        if (dLoop <= dealRowCount) {
            uint32_t offset = 0;
            for (uint32_t i = 0; i < dLoop; i++) {
                Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRowCount, repeatParams);
                offset += repeatElementNum;
            }
        } else {
            BinaryRepeatParams columnRepeatParams;
            columnRepeatParams.src0BlkStride = 1;
            columnRepeatParams.src1BlkStride = 0;
            columnRepeatParams.dstBlkStride = 1;
            columnRepeatParams.src0RepStride = 8;  // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            columnRepeatParams.src1RepStride = 0;
            columnRepeatParams.dstRepStride = 8;  // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum,
                    dLoop, columnRepeatParams);
            }
        }

        // 最后一次完成[dealRowCount, dRemain] * [dealRowCount, blockElementNum] 只计算有效部分
        if (dRemain > 0) {
            Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRowCount,
                repeatParams);
        }
    } else {
        BinaryRepeatParams repeatParams;
        repeatParams.src0RepStride = 8;  // 每个repeat为256B数据，正好8个datablock
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        // 每次计算一行，共计算dealRowCount行
        for (uint32_t i = 0; i < dealRowCount; i++) {
            // 计算一行中的dLoop个repeat, 每个repeat计算256/block_size 个data_block
            Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum, dLoop,
                repeatParams);
            //  计算一行中的尾块
            if (dRemain > 0) {
                Mul(dstUb[i * columnCount + dLoop * repeatElementNum],
                    src0Ub[i * columnCount + dLoop * repeatElementNum], src1Ub[i * blockElementNum], dRemain, 1,
                    repeatParams);
            }
        }
    }
}

#endif  // SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H
