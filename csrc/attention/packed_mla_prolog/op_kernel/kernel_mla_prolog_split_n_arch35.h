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
 * \file kernel_mla_prolog_split_n_arch35.h
 * \brief
 */

#ifndef KERNEL_MLA_PROLOG_SPLIT_N_ARCH35_H
#define KERNEL_MLA_PROLOG_SPLIT_N_ARCH35_H

#include "mla_prolog_comm_arch35.h"
#include "mla_prolog_vector_comm_arch35.h"
#include "service_matmul_arch35.h"
#include "service_rms_norm_arch35.h"
#include "service_gather_sin_cos_arch35.h"
#include "service_rotary_position_embedding_arch35.h"
#include "service_scatter_cache_arch35.h"
#include "packed_mla_prolog_tiling_data.h"

namespace PackedMlaProlog
{
template <typename MLAPT> class MlaPrologVecS1CubS2
{
public:
    using mmInputType = typename MLAPT::mmInputType;
    using mmQcQrInputType = typename MLAPT::mmQcQrInputType;
    using mmQnInputType = typename MLAPT::mmQnInputType;
    using mmCqOutputType = typename MLAPT::mmCqOutputType;
    using mmCkvKrOutputType = typename MLAPT::mmCkvKrOutputType;
    using mmQcQrOutputType = typename MLAPT::mmQcQrOutputType;
    using mmQnOutputType = typename MLAPT::mmQnOutputType;
    using rmsNormGammaType = typename MLAPT::rmsNormGammaType;
    using rmsNormComputType = typename MLAPT::rmsNormComputType;
    using rmsNormCqOutputType = typename MLAPT::rmsNormCqOutputType;
    using rmsNormCkvOutputType = typename MLAPT::rmsNormCkvOutputType;
    using ropeComputType = typename MLAPT::ropeComputType;
    using ropeSinCosType = typename MLAPT::ropeSinCosType;
    using ropeOutputType = typename MLAPT::ropeOutputType;
    using kvCacheType = typename MLAPT::kvCacheType;
    using krCacheType = typename MLAPT::krCacheType;
    using dequantScaleQNormType = typename MLAPT::dequantScaleQNormType;
    using dequantScaleType = typename MLAPT::dequantScaleType;

    MMParams mmCqParam_;
    MMParams mmCkvKrParam_;
    MMParams mmQcQrParam_;
    MMParams mmQnParam_;

    __aicore__ inline MlaPrologVecS1CubS2(TPipe* pipe, const optiling::MlaPrologTilingData* __restrict tilingData,
                                          const optiling::MlaPrologBaseParams* __restrict baseParams)
        : pipe_(pipe), tilingData_(tilingData), baseParams_(baseParams)
    {
    }

    __aicore__ inline void Init(__gm__ uint8_t* tokenX, __gm__ uint8_t* weightDq, __gm__ uint8_t* weightUqQr,
                                __gm__ uint8_t* weightUk, __gm__ uint8_t* weightDkvKr, __gm__ uint8_t* rmsnormGammaCq,
                                __gm__ uint8_t* rmsnormGammaCkv, __gm__ uint8_t* ropeSin, __gm__ uint8_t* ropeCos,
                                __gm__ uint8_t* kvCache, __gm__ uint8_t* cacheIndex, __gm__ uint8_t* dequantScaleX,
                                __gm__ uint8_t* dequantScaleWDq, __gm__ uint8_t* deqScaleQcQrW,
                                __gm__ uint8_t* dequantScaleWDkvkr, __gm__ uint8_t* queryOut,
                                __gm__ uint8_t* queryRopeOut, __gm__ uint8_t* queryNormOut,
                                __gm__ uint8_t* dequantScaleQNormOut, __gm__ uint8_t* workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyGlobalParams();
    __aicore__ inline void WorkspaceInit(__gm__ uint8_t* workspace);
    __aicore__ inline void MmParamInit();
    __aicore__ inline void MmCqParamInit();
    __aicore__ inline void MmCkvKrParamInit();
    __aicore__ inline void MmQcQrParamInit();
    __aicore__ inline void MmQnParamInit();
    __aicore__ inline void CubeBufferInit();
    __aicore__ inline void VectorBufferInit();
    __aicore__ inline void UpdateStepBatchParams(int64_t curStepBatchSize);
    __aicore__ inline void ComputeAicOffset(AicOffset& aicOffset, int64_t numHeadOffset);
    __aicore__ inline void ComputeAivOffset(AivOffset& aivOffset, int64_t batchOffset);
    __aicore__ inline void AicProcess(AicOffset& aicOffset, int64_t batchOffset, int64_t mmQnLoops);
    __aicore__ inline void AivProcess(AivOffset& aivOffset, int64_t batchOffset, int64_t curStepBatchSize,
                                      int64_t numHeadOffset, int64_t mmQnLoops);
    template <typename T, typename O, typename S>
    __aicore__ inline void
    MatmulSplitN(const GlobalTensor<O>& tensorResGm, const GlobalTensor<T>& tensorAGm, const GlobalTensor<T>& tensorBGm,
                 const MMParams& mmPara, const UsedBlockParams& mmBlockParams,
                 const GlobalTensor<S>& tensorAScaleGm = {}, const GlobalTensor<S>& tensorBScaleGm = {});
    __aicore__ inline void MatmulQcQr(AicOffset& aicOffset);
    __aicore__ inline void MatmulQcQrLoadA(AicOffset& aicOffset);
    __aicore__ inline void MatmulQcQrSplitN(AicOffset& aicOffset, bool isAFullLoad, uint32_t nInput,
                                            uint32_t nL1SplitSize, uint32_t nL1loops);
    __aicore__ inline void MatmulQnWeightPreload(int64_t weightUkOffset);
    __aicore__ inline void MatmulQn(int64_t qcOffset, int64_t weightUkOffset, int64_t qnResOffset, int64_t mmQnLoops);
    __aicore__ inline void CopyInSinCos(int64_t tokenIndex, int64_t curVecToken, int64_t batchOffset,
                                        int64_t curStepBatchSize);
    __aicore__ inline void RmsNormCq(int64_t tokenIndex, int64_t rmsNormCqOffset, int64_t rmsNormCqResOffset,
                                     int64_t curVecToken, int64_t curBlockTokenOffset);
    __aicore__ inline void RmsNormCqProcess(LocalTensor<rmsNormCqOutputType>& outputLocal,
                                            LocalTensor<dequantScaleType>& dequantScaleQcQr,
                                            LocalTensor<float>& dequantScaleXLocal, LocalTensor<uint8_t>& shareTmpUb,
                                            int64_t tokenIndex, int64_t rmsNormCqOffset, int64_t rmsNormCqResOffset,
                                            int64_t curVecTokenIdx, uint64_t dequantScaleCqElementNum);
    __aicore__ inline void CopyDequantScaleCq(uint64_t dequantScaleCqElementNum,
                                              LocalTensor<dequantScaleType>& dequantScaleQcQr, int64_t curVecToken,
                                              int64_t curBlockTokenOffset);
    __aicore__ inline void CopyQueryNormScale(int64_t stepTokenIndex, LocalTensor<dequantScaleType>& dequantScaleQcQr,
                                              int64_t curVecToken);
    __aicore__ inline void RopeAndScatterPackedKv(LocalTensor<float>& dequantScaleXLocal,
                                                  LocalTensor<uint8_t>& shareTmpUb,
                                                  LocalTensor<typename MLAPT::ropeComputType>& cosLocalCkvKr,
                                                  LocalTensor<typename MLAPT::ropeComputType>& sinLocalCkvKr,
                                                  CkvkrParams ropeAndScatterKrParams);
    __aicore__ inline void RmsNormCkv(LocalTensor<float>& dequantScaleXLocal, LocalTensor<uint8_t>& shareTmpUb,
                                      CkvkrParams rmsNormAndScatterCkvParams);
    __aicore__ inline void RmsNormRopeScatterCkvKr(int64_t tokenIndex, int64_t rmsNormCkvOffset, int64_t ropeKrOffset,
                                                   int64_t curVecToken);
    __aicore__ inline void CastQcQrSplitN(const CastQcQrSplitNParams& castQcQrSplitN);
    __aicore__ inline void RopeQrSplitN(const RopeQrSplitNParams& ropeQrSplitNParams);
    __aicore__ inline void DequantAndRopeSplitNSyncMMQcQr(int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset,
                                                          int64_t ropeQrOffset, int64_t ropeQrResOffset);
    __aicore__ inline void DequantRopeSplitNDequantLoop(int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset,
                                                        uint32_t colQc, uint32_t colQr, uint32_t colOffsetCube,
                                                        uint32_t srcStride, uint32_t dstStride, uint32_t& inputOffset,
                                                        uint32_t& outputOffset, uint32_t totalDequantLoops,
                                                        bool needSparseSync, uint32_t& colOffsetVec,
                                                        uint32_t& dequantLoopCount);
    __aicore__ inline void DequantRopeSplitNRopeLoop(int64_t ropeQrOffset, int64_t ropeQrResOffset, uint32_t colQc,
                                                     uint32_t colQr, uint32_t colOffsetCube, uint32_t ropeDstStride,
                                                     uint32_t ropeCnt, int64_t ropeStride, uint32_t& inputOffsetRope,
                                                     uint32_t& outputOffsetRope, uint32_t& deqScaleOffset,
                                                     uint32_t deQuantScaleCqOffset, uint32_t& colOffsetRope);

    TPipe* pipe_;
    const optiling::MlaPrologTilingData* __restrict tilingData_;
    const optiling::MlaPrologBaseParams* __restrict baseParams_;
    uint32_t blockIdx_ = 0U;
    uint32_t cubeBlockIdx_ = 0U; // AIV上使用AIC的blockIdx
    int64_t vectorRow_ = 1;
    int64_t curVectorBlockNum_;
    int64_t vectorCoreNum_;
    uint64_t dequantScaleCqSize_ = 1;
    uint32_t curStepVecFrontToken_;
    uint32_t curStepVecFrontListNum_;
    uint32_t curStepVecBackToken_;
    uint32_t cvRatio_ = 2U;

    struct DequantTool {
        GlobalTensor<dequantScaleType> deQuantScaleCqGm_;
        __aicore__ inline DequantTool() {}
    };

    // 算子分组开关
    DequantTool dequantTool_;

    // GM
    GlobalTensor<mmInputType> tokenXGm_;
    GlobalTensor<mmInputType> weightDqGm_;
    GlobalTensor<mmQcQrInputType> weightUqQrGm_;
    GlobalTensor<mmQnInputType> weightUkGm_;
    GlobalTensor<mmInputType> weightDkvKrGm_;
    GlobalTensor<int64_t> cacheIndexGm_;
    GlobalTensor<rmsNormGammaType> rmsnormGammaCqGm_;
    GlobalTensor<rmsNormGammaType> rmsnormGammaCkvGm_;
    GlobalTensor<ropeSinCosType> ropeSinGm_;
    GlobalTensor<ropeSinCosType> ropeCosGm_;
    GlobalTensor<kvCacheType> kvCacheGm_;
    GlobalTensor<ropeOutputType> qrOutGm_;

    GlobalTensor<dequantScaleType> dequantScaleXGm_;
    GlobalTensor<dequantScaleType> dequantScaleWDqGm_;
    GlobalTensor<dequantScaleType> dequantScaleWDkvkrGm_;
    GlobalTensor<dequantScaleType> deqScaleQcQrW_; // per-channel反量化参数
    GlobalTensor<rmsNormCqOutputType> rmsNormCqResGm_;
    GlobalTensor<mmCqOutputType> mmCqResGm_;
    GlobalTensor<mmCkvKrOutputType> mmCkvKrResGm_;
    GlobalTensor<mmQcQrOutputType> mmQcQrResGm_;
    GlobalTensor<mmQnInputType> mmQcQrResDequantGm_;
    GlobalTensor<mmQnOutputType> mmQnResGm_;
    GlobalTensor<dequantScaleQNormType> dequantScaleQNormGm_;

    // UB
    TBuf<TPosition::VECCALC> sincosBuffer_;
    TBuf<TPosition::VECCALC> shareBuffer_;
    TBuf<TPosition::VECCALC> rmsnormGammaCqBuffer_;
    TBuf<TPosition::VECCALC> rmsnormGammaCkvBuffer_;
    LocalTensor<ropeComputType> cosLocal_;
    LocalTensor<ropeComputType> sinLocal_;
    LocalTensor<float> dequantScaleWDkvKrLocal_;
    LocalTensor<float> dequantScaleWDqLocal_;
    LocalTensor<rmsNormGammaType> rmsnormGammaCqLocal_;
    LocalTensor<rmsNormGammaType> rmsnormGammaCkvLocal_;
    LocalTensor<float> smoothScaleCqLocal_;

    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::B1> bBufL1_;
    LocalTensor<mmInputType> aL1Tensor_;
    LocalTensor<mmInputType> bL1Tensor_;
    MMBufParams bufParam_;
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::CO1> cBufL0_;
};

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::Init(
    __gm__ uint8_t* tokenX, __gm__ uint8_t* weightDq, __gm__ uint8_t* weightUqQr, __gm__ uint8_t* weightUk,
    __gm__ uint8_t* weightDkvKr, __gm__ uint8_t* rmsnormGammaCq, __gm__ uint8_t* rmsnormGammaCkv,
    __gm__ uint8_t* ropeSin, __gm__ uint8_t* ropeCos, __gm__ uint8_t* kvCache, __gm__ uint8_t* cacheIndex,
    __gm__ uint8_t* dequantScaleX, __gm__ uint8_t* dequantScaleWDq, __gm__ uint8_t* deqScaleQcQrW,
    __gm__ uint8_t* dequantScaleWDkvkr, __gm__ uint8_t* queryOut, __gm__ uint8_t* queryRopeOut,
    __gm__ uint8_t* queryNormOut, __gm__ uint8_t* dequantScaleQNormOut, __gm__ uint8_t* workspace)
{
    cvRatio_ = GetSubBlockNum();
    blockIdx_ = GetBlockIdx();
    if ASCEND_IS_AIC {
        cubeBlockIdx_ = blockIdx_;
    } else {
        cubeBlockIdx_ = blockIdx_ / cvRatio_;
    }
    curVectorBlockNum_ = static_cast<int64_t>(baseParams_->stepBatchSize);
    vectorCoreNum_ = static_cast<int64_t>(baseParams_->vectorBlockNum);
    // GM
    tokenXGm_.SetGlobalBuffer((__gm__ mmInputType*)tokenX);
    weightDqGm_.SetGlobalBuffer((__gm__ mmInputType*)weightDq);         // NZ
    weightUqQrGm_.SetGlobalBuffer((__gm__ mmQcQrInputType*)weightUqQr); // NZ
    weightUkGm_.SetGlobalBuffer((__gm__ mmQnInputType*)weightUk);
    weightDkvKrGm_.SetGlobalBuffer((__gm__ mmInputType*)weightDkvKr); // NZ
    rmsnormGammaCqGm_.SetGlobalBuffer((__gm__ rmsNormGammaType*)rmsnormGammaCq);
    rmsnormGammaCkvGm_.SetGlobalBuffer((__gm__ rmsNormGammaType*)rmsnormGammaCkv);
    ropeCosGm_.SetGlobalBuffer((__gm__ ropeSinCosType*)ropeCos);
    ropeSinGm_.SetGlobalBuffer((__gm__ ropeSinCosType*)ropeSin);
    cacheIndexGm_.SetGlobalBuffer((__gm__ int64_t*)cacheIndex);
    kvCacheGm_.SetGlobalBuffer((__gm__ kvCacheType*)kvCache);
    mmQnResGm_.SetGlobalBuffer((__gm__ mmQnOutputType*)queryOut);
    qrOutGm_.SetGlobalBuffer((__gm__ ropeOutputType*)queryRopeOut);
    dequantScaleQNormGm_.SetGlobalBuffer((__gm__ dequantScaleQNormType*)dequantScaleQNormOut);
    rmsNormCqResGm_.SetGlobalBuffer((__gm__ mmQcQrInputType*)queryNormOut);
    dequantScaleXGm_.SetGlobalBuffer((__gm__ dequantScaleType*)dequantScaleX);
    dequantScaleWDqGm_.SetGlobalBuffer((__gm__ dequantScaleType*)dequantScaleWDq);
    dequantScaleWDkvkrGm_.SetGlobalBuffer((__gm__ dequantScaleType*)dequantScaleWDkvkr);
    deqScaleQcQrW_.SetGlobalBuffer((__gm__ dequantScaleType*)deqScaleQcQrW);
    MmParamInit();
    WorkspaceInit(workspace);
    if ASCEND_IS_AIV {
        VectorBufferInit();
    } else {
        CubeBufferInit();
    }
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MmParamInit()
{
    MmCqParamInit();
    MmCkvKrParamInit();
    MmQcQrParamInit();
    MmQnParamInit();
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MmCqParamInit()
{
    mmCqParam_.m = baseParams_->stepBatchSize;
    if (cubeBlockIdx_ == baseParams_->mm1BlockNum - 1) {
        mmCqParam_.n = baseParams_->headSizeCq - baseParams_->mm1SingleCoreN * cubeBlockIdx_;
    } else {
        mmCqParam_.n = baseParams_->mm1SingleCoreN;
    }
    mmCqParam_.k = baseParams_->headSizeX;
    mmCqParam_.needSetOrgShape = 1;
    mmCqParam_.orgM = mmCqParam_.m;
    mmCqParam_.orgN = mmCqParam_.n;
    mmCqParam_.orgKc = baseParams_->headSizeCq;
    mmCqParam_.orgKa = mmCqParam_.k;
    mmCqParam_.orgKb = mmCqParam_.k;
    mmCqParam_.baseN = 64;
    mmCqParam_.baseK =
        (sizeof(mmInputType) == ONE_BYTE_TYPE_SIZE) ? 256 : 128; // 128KB / (128 max baseN * 4 stepK * sizeof(type))
    mmCqParam_.stepK = 4;
    if ((mmCqParam_.k / mmCqParam_.baseK) % mmCqParam_.stepK != 0) {
        mmCqParam_.stepK = 3;
    }
    mmCqParam_.kScale = mmCqParam_.k / FP8_E4M3_BLOCK_SIZE;
    mmCqParam_.kL1StepSize = mmCqParam_.baseK * mmCqParam_.stepK;
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MmCkvKrParamInit()
{
    mmCkvKrParam_.m = baseParams_->stepBatchSize;
    if (cubeBlockIdx_ == baseParams_->mm2BlockNum - 1) {
        mmCkvKrParam_.n =
            baseParams_->headSizeCkv + baseParams_->headSizeKr - baseParams_->mm2SingleCoreN * cubeBlockIdx_;
    } else {
        mmCkvKrParam_.n = baseParams_->mm2SingleCoreN;
    }
    mmCkvKrParam_.k = baseParams_->headSizeX;
    mmCkvKrParam_.needSetOrgShape = 1;
    mmCkvKrParam_.orgM = mmCkvKrParam_.m;
    mmCkvKrParam_.orgN = mmCkvKrParam_.n;
    mmCkvKrParam_.orgKa = mmCkvKrParam_.k;
    mmCkvKrParam_.orgKb = mmCkvKrParam_.k;
    mmCkvKrParam_.orgKc = (baseParams_->headSizeCkv + baseParams_->dimHeadRope); // 576
    mmCkvKrParam_.baseK =
        (sizeof(mmInputType) == ONE_BYTE_TYPE_SIZE) ? 256 : 128; // 128KB / (128 max baseN * 4 stepK * sizeof(type))
    mmCkvKrParam_.baseN = 128;
    mmCkvKrParam_.stepK = 4;
    if ((mmCkvKrParam_.k / mmCkvKrParam_.baseK) % mmCkvKrParam_.stepK != 0) {
        mmCkvKrParam_.stepK = 3;
    }
    mmCkvKrParam_.kL1StepSize = mmCkvKrParam_.baseK * mmCkvKrParam_.stepK;
    mmCkvKrParam_.kScale = mmCkvKrParam_.k / FP8_E4M3_BLOCK_SIZE;
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MmQcQrParamInit()
{
    mmQcQrParam_.m = baseParams_->stepBatchSize;
    if (cubeBlockIdx_ == baseParams_->mm3BlockNum - 1) {
        mmQcQrParam_.n =
            baseParams_->headSizeQc + baseParams_->headSizeQr - baseParams_->mm3SingleCoreN * cubeBlockIdx_;
    } else {
        mmQcQrParam_.n = baseParams_->mm3SingleCoreN;
    }

    mmQcQrParam_.k = baseParams_->headSizeCq;
    mmQcQrParam_.needSetOrgShape = 1;
    mmQcQrParam_.orgM = mmQcQrParam_.m;
    mmQcQrParam_.orgN = mmQcQrParam_.n;
    mmQcQrParam_.orgKa = mmQcQrParam_.k;
    mmQcQrParam_.orgKb = mmQcQrParam_.k;
    mmQcQrParam_.orgKc = (baseParams_->headSizeQc + baseParams_->headSizeQr);
    mmQcQrParam_.baseK = (sizeof(mmQcQrInputType) == ONE_BYTE_TYPE_SIZE) ? 128 : 64;
    // MX scales share L1 with B. Keep the 128-column QcQr tile.
    mmQcQrParam_.baseN = 128;
    mmQcQrParam_.stepK = 4;
    mmQcQrParam_.kL1StepSize = mmQcQrParam_.baseK * mmQcQrParam_.stepK;
    mmQcQrParam_.kScale = mmQcQrParam_.k / FP8_E4M3_BLOCK_SIZE;
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MmQnParamInit()
{
    mmQnParam_.m = baseParams_->stepBatchSize;
    mmQnParam_.n = baseParams_->headSizeCkv; // 512
    mmQnParam_.k = baseParams_->dimHeadSizeQc;
    mmQnParam_.needSetOrgShape = 1;
    mmQnParam_.orgN = mmQnParam_.n;
    mmQnParam_.orgM = mmQnParam_.m;
    mmQnParam_.orgKa = baseParams_->headSizeQc;
    mmQnParam_.orgKc = baseParams_->headSizeCkv * baseParams_->numHeadSize;
    mmQnParam_.orgKb = baseParams_->dimHeadSizeQc;
    mmQnParam_.baseK = 128;
    mmQnParam_.baseN = 128;
    mmQnParam_.stepK = 1;
    if ((mmQnParam_.k > mmQnParam_.baseK) && (mmQnParam_.k % mmQnParam_.baseK != 0)) {
        mmQnParam_.baseK = 64;
        mmQnParam_.stepK = 3; // support D = 192
    }
    mmQnParam_.kScale = mmQnParam_.k / FP8_E4M3_BLOCK_SIZE;
    mmQnParam_.kL1StepSize = mmQnParam_.baseK * mmQnParam_.stepK;
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::VectorBufferInit()
{
    // 暂存已分配UB大小，其余为shareBuffer
    uint64_t usedBytes = 0;
    uint64_t rmsnormGammaCqSize = baseParams_->headSizeCq * sizeof(rmsNormGammaType);
    pipe_->InitBuffer(rmsnormGammaCqBuffer_, rmsnormGammaCqSize);
    rmsnormGammaCqLocal_ = rmsnormGammaCqBuffer_.Get<rmsNormGammaType>();
    usedBytes += rmsnormGammaCqSize;

    uint64_t rmsnormGammaCkvSize = baseParams_->headSizeCkv * sizeof(rmsNormGammaType);
    pipe_->InitBuffer(rmsnormGammaCkvBuffer_, rmsnormGammaCkvSize); // [1, 512] bf16
    rmsnormGammaCkvLocal_ = rmsnormGammaCkvBuffer_.Get<rmsNormGammaType>();
    usedBytes += rmsnormGammaCkvSize;

    uint64_t sincosSize = 0;
    sincosSize = 2 * baseParams_->dimHeadRope * sizeof(ropeComputType) *
                 ((baseParams_->stepBatchSize + cvRatio_ - 1) / cvRatio_);
    pipe_->InitBuffer(sincosBuffer_, sincosSize);
    usedBytes += sincosSize;
    cosLocal_ = sincosBuffer_.Get<ropeComputType>();
    sinLocal_ = cosLocal_[baseParams_->dimHeadRope * ((baseParams_->stepBatchSize + cvRatio_ - 1) / cvRatio_)];

    // 由于shareBuffer属于各个vector操作临时申请内存的区域内存使用不固定，建议shareBuffer始终放在最后
    // 防止写入shareBuffer越界导致前面固定申请的UB内存被踩。
    pipe_->InitBuffer(shareBuffer_, MAX_UB_SIZE - usedBytes);
    CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_CKVKR);
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::CubeBufferInit()
{
    // cube相关Buffer初始化
    pipe_->InitBuffer(aBufL1_, L1_A_SIZE * 2);
    pipe_->InitBuffer(bBufL1_, L1_B_SIZE * 2);

    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT1);
    aL1Tensor_ = aBufL1_.Get<mmInputType>();
    bL1Tensor_ = bBufL1_.Get<mmInputType>();
    bufParam_.aL1BufAddr = aBufL1_.GetBufferAddr(aL1Tensor_.GetBufferHandle());
    bufParam_.bL1BufAddr = bBufL1_.GetBufferAddr(bL1Tensor_.GetBufferHandle());

    pipe_->InitBuffer(aBufL0_, L0A_PP_SIZE * 2); // 64K
    pipe_->InitBuffer(bBufL0_, L0B_PP_SIZE * 2); // 64K
    pipe_->InitBuffer(cBufL0_, L0C_PP_SIZE * 2); // 128K

    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);

    SetFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT);

    bufParam_.aL0BufAddr = aBufL0_.GetBufferAddr(aBufL0_.Get<mmInputType>().GetBufferHandle());
    bufParam_.bL0BufAddr = bBufL0_.GetBufferAddr(bBufL0_.Get<mmInputType>().GetBufferHandle());
    bufParam_.cL0BufAddr = cBufL0_.GetBufferAddr(cBufL0_.Get<float>().GetBufferHandle());
}

// Scratch holds E8M0 Cq scales, FP32 CkvKr/Cq/QcQr and BF16 Qc.
template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::WorkspaceInit(__gm__ uint8_t* workspace)
{
    int64_t workspaceOffset = 0;
    dequantScaleCqSize_ = baseParams_->headSizeCq / FP8_E4M3_BLOCK_SIZE;
    dequantScaleCqSize_ = Align(dequantScaleCqSize_, BYTE_BLOCK);
    dequantTool_.deQuantScaleCqGm_.SetGlobalBuffer((__gm__ dequantScaleType*)(workspace + workspaceOffset));
    workspaceOffset += baseParams_->stepBatchSize * dequantScaleCqSize_;

    mmCkvKrResGm_.SetGlobalBuffer((__gm__ mmCkvKrOutputType*)(workspace + workspaceOffset));
    workspaceOffset += static_cast<int64_t>(baseParams_->stepBatchSize) *
                       static_cast<int64_t>(baseParams_->headSizeCkv + baseParams_->dimHeadRope) *
                       static_cast<int64_t>(sizeof(mmCkvKrOutputType));

    mmCqResGm_.SetGlobalBuffer((__gm__ mmCqOutputType*)(workspace + workspaceOffset));

    workspaceOffset += static_cast<int64_t>(baseParams_->stepBatchSize) *
                       static_cast<int64_t>(baseParams_->headSizeCq) * static_cast<int64_t>(sizeof(mmCqOutputType));

    mmQcQrResGm_.SetGlobalBuffer((__gm__ mmQcQrOutputType*)(workspace + workspaceOffset));
    workspaceOffset += static_cast<int64_t>(baseParams_->stepBatchSize) *
                       static_cast<int64_t>(baseParams_->headSizeQc + baseParams_->headSizeQr) *
                       static_cast<int64_t>(sizeof(mmQcQrOutputType));

    mmQcQrResDequantGm_.SetGlobalBuffer((__gm__ mmQnInputType*)(workspace + workspaceOffset));
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::UpdateStepBatchParams(int64_t curStepBatchSize)
{
    mmCqParam_.m = curStepBatchSize;
    mmCkvKrParam_.m = curStepBatchSize;
    mmQcQrParam_.m = curStepBatchSize;
    mmQnParam_.m = curStepBatchSize;
    curVectorBlockNum_ = curStepBatchSize;
}

// One pipeline per token step. Cq normalization produces MXFP8 plus E8M0 scales
// while Cube runs CkvKr. Each AIV then writes a single packed cache row.
// The QcQr projection feeds a split BF16 cast / RoPE, then Wuk produces BF16 Q.
template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::Process()
{
    int64_t numHeadOffset = cubeBlockIdx_ * baseParams_->mm4SingleCoreBatch;
    int64_t mmQnLoops;
    if (cubeBlockIdx_ == baseParams_->mm4BlockNum - 1) {
        mmQnLoops = static_cast<int64_t>(baseParams_->numHeadSize) - numHeadOffset;
    } else {
        mmQnLoops = static_cast<int64_t>(baseParams_->mm4SingleCoreBatch);
    }

    // AIC的offset参数
    AicOffset aicOffset;
    ComputeAicOffset(aicOffset, numHeadOffset);

    // AIV的offset参数
    AivOffset aivOffset;
    ComputeAivOffset(aivOffset, 0);

    int64_t bsSize = static_cast<int64_t>(baseParams_->tokenSize);
    // 需要考虑BS合轴的尾块情况
    for (int64_t batchOffset = 0; batchOffset < bsSize;
         batchOffset += static_cast<int64_t>(baseParams_->stepBatchSize)) {
        int64_t curStepBatchSize = bsSize - batchOffset;
        if (curStepBatchSize < static_cast<int64_t>(baseParams_->stepBatchSize)) {
            UpdateStepBatchParams(curStepBatchSize); // 320 - 256
            if (batchOffset != 0) {
                ComputeAivOffset(aivOffset, batchOffset);
            }
        } else {
            curStepBatchSize = static_cast<int64_t>(baseParams_->stepBatchSize);
        }
        if ASCEND_IS_AIC {
            AicProcess(aicOffset, batchOffset, mmQnLoops);
        }
        if ASCEND_IS_AIV {
            AivProcess(aivOffset, batchOffset, curStepBatchSize, numHeadOffset, mmQnLoops);
        }
    }
    if ASCEND_IS_AIC {
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT1);

        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);
        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);

        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);

        WaitFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT);
        CrossCoreWaitFlag(FINISH_VEC_CKVKR);
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::AicProcess(AicOffset& aicOffset, int64_t batchOffset,
                                                              int64_t mmQnLoops)
{
    int64_t tokenXOffset = batchOffset * static_cast<int64_t>(baseParams_->headSizeX);
    int64_t dequantScaleXOffset = batchOffset * static_cast<int64_t>(baseParams_->headSizeX) / 32;
    GlobalTensor<dequantScaleType> scaleAGm{};
    GlobalTensor<dequantScaleType> scaleBGmDq{};
    GlobalTensor<dequantScaleType> scaleBGmDkvKr{};
    scaleAGm = dequantScaleXGm_[dequantScaleXOffset];
    scaleBGmDq = dequantScaleWDqGm_[aicOffset.dequantScaleWDqOffset];
    scaleBGmDkvKr = dequantScaleWDkvkrGm_[aicOffset.dequantScaleWDkvKrOffset];
    // MatmulCq ──> RmsNorm(Cq)

    MatmulSplitN<mmInputType, mmCqOutputType, dequantScaleType>(
        mmCqResGm_[aicOffset.cqResOffset], tokenXGm_[tokenXOffset], weightDqGm_[aicOffset.weightDqOffset], mmCqParam_,
        UsedBlockParams{0, baseParams_->mm1BlockNum}, scaleAGm, scaleBGmDq);
    CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FINISH_MM_CQ);
    // MatmulCkvKr ──> RmsNorm(Ckv)
    //            └──> Rope(Kr)

    CrossCoreWaitFlag(FINISH_VEC_CKVKR);
    MatmulSplitN<mmInputType, mmCkvKrOutputType, dequantScaleType>(
        mmCkvKrResGm_[aicOffset.ckvKrResOffset], tokenXGm_[tokenXOffset], weightDkvKrGm_[aicOffset.weightDkvKrOffset],
        mmCkvKrParam_, UsedBlockParams{0, baseParams_->mm2BlockNum}, scaleAGm, scaleBGmDkvKr);
    CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FINISH_MM_CKVKR);
    CrossCoreWaitFlag(FINISH_VEC_RMSNORM_CQ);

    MatmulQcQr(aicOffset);
    WaitFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT); // FP8场景下Scale不做db，需要等scale用完才能做mmQn
    MatmulQnWeightPreload(aicOffset.weightUkOffset);
    MatmulQn(aicOffset.qcOffset, aicOffset.weightUkOffset, aicOffset.qnResOffset, mmQnLoops);
    SetFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT); // FP8场景下Scale不做db，需要mmQn用完才能做下一轮
    // MatmulQn的结果直接输出到 queryOut, qnOffset需要按Batch轴偏移
    aicOffset.qnResOffset += static_cast<int64_t>(baseParams_->stepBatchSize) *
                             static_cast<int64_t>(baseParams_->headSizeCkv) *
                             static_cast<int64_t>(baseParams_->numHeadSize);
    aicOffset.rmsNormCqResOffset +=
        static_cast<int64_t>(baseParams_->stepBatchSize) * static_cast<int64_t>(baseParams_->headSizeCq);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::AivProcess(AivOffset& aivOffset, int64_t batchOffset,
                                                              int64_t curStepBatchSize, int64_t numHeadOffset,
                                                              int64_t mmQnLoops)
{
    int64_t tokenIndex = batchOffset + aivOffset.curBlockTokenOffset;
    int64_t rmsNormCqResOffset =
        baseParams_->queryNormFlag == 1U ? tokenIndex * baseParams_->headSizeCq : aivOffset.rmsNormCqOffset;

    if (batchOffset == 0) {
        // 只需要搬运一次
        CopyGlobalParams();
    }
    CopyInSinCos(tokenIndex, aivOffset.curVecToken, batchOffset, curStepBatchSize);
    CrossCoreWaitFlag(FINISH_MM_CQ);
    WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);
    RmsNormCq(tokenIndex, aivOffset.rmsNormCqOffset, rmsNormCqResOffset, aivOffset.curVecToken,
              aivOffset.curBlockTokenOffset);
    // 由于RmsNormCq和MatmulQcQr的分核策略不一样，需要等所有vector上的RmsNormCq执行完成后才能启动MatmulQcQr
    // 需要所有vector核上的RmsNormCq执行完成后，才发起MatmulQcQr的执行
    WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);

    CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_RMSNORM_CQ);
    CrossCoreWaitFlag(FINISH_MM_CKVKR);
    WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);
    RmsNormRopeScatterCkvKr(tokenIndex, aivOffset.rmsNormCkvOffset, aivOffset.ropeKrOffset, aivOffset.curVecToken);
    CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_CKVKR);

    DequantAndRopeSplitNSyncMMQcQr(aivOffset.mmQnPreDequantOffset, aivOffset.mmQnPreDequantResOffset,
                                   aivOffset.ropeQrOffset, aivOffset.ropeQrResOffset);
    aivOffset.ropeQrResOffset += static_cast<int64_t>(baseParams_->stepBatchSize) * baseParams_->headSizeQr;
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::ComputeAicOffset(AicOffset& aicOffset, int64_t numHeadOffset)
{
    aicOffset.cqResOffset = baseParams_->mm1SingleCoreN * blockIdx_;
    aicOffset.weightDqOffset = static_cast<int64_t>(baseParams_->headSizeX) * aicOffset.cqResOffset;
    aicOffset.dequantScaleWDqOffset = static_cast<int64_t>(baseParams_->headSizeX) / 32 * aicOffset.cqResOffset;

    aicOffset.ckvKrResOffset = baseParams_->mm2SingleCoreN * blockIdx_; //  (512 + 64) / 9 * idx  = 64 * idx
    aicOffset.weightDkvKrOffset = static_cast<int64_t>(baseParams_->headSizeX) * aicOffset.ckvKrResOffset;
    aicOffset.dequantScaleWDkvKrOffset = static_cast<int64_t>(baseParams_->headSizeX) / 32 * aicOffset.ckvKrResOffset;

    aicOffset.qcQrResOffset = baseParams_->mm3SingleCoreN * blockIdx_;
    aicOffset.weightUqQrOffset = static_cast<int64_t>(baseParams_->headSizeCq) * aicOffset.qcQrResOffset;
    aicOffset.dequantScaleWuqqrOffset = aicOffset.weightUqQrOffset / 32;

    if (cubeBlockIdx_ < baseParams_->mm4BlockNum) {
        aicOffset.qcOffset = static_cast<int64_t>(baseParams_->dimHeadSizeQc) * numHeadOffset;
        aicOffset.weightUkOffset = static_cast<int64_t>(baseParams_->dimHeadSizeQc) *
                                   static_cast<int64_t>(baseParams_->headSizeCkv) * numHeadOffset; // (128 * 512) * idx
        aicOffset.qnResOffset = static_cast<int64_t>(baseParams_->headSizeCkv) * numHeadOffset;    // BS, N, Dq
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::ComputeAivOffset(AivOffset& aivOffset, int64_t batchOffset)
{
    curStepVecBackToken_ = curVectorBlockNum_ / static_cast<uint32_t>(vectorCoreNum_);
    curStepVecFrontListNum_ = curVectorBlockNum_ % static_cast<uint32_t>(vectorCoreNum_);
    curStepVecFrontToken_ = curStepVecFrontListNum_ == 0 ? curStepVecBackToken_ : curStepVecBackToken_ + 1;

    aivOffset.curVecToken = blockIdx_ < curStepVecFrontListNum_ ? curStepVecFrontToken_ : curStepVecBackToken_;
    aivOffset.curBlockTokenOffset = blockIdx_ < curStepVecFrontListNum_
                                        ? blockIdx_ * aivOffset.curVecToken
                                        : blockIdx_ * aivOffset.curVecToken + curStepVecFrontListNum_;
    aivOffset.rmsNormCqOffset = baseParams_->headSizeCq * aivOffset.curBlockTokenOffset;
    aivOffset.rmsNormCkvOffset =
        (baseParams_->headSizeCkv + baseParams_->dimHeadRope) * aivOffset.curBlockTokenOffset; // (512 + 64) * idx
    aivOffset.ropeKrOffset = baseParams_->headSizeCkv + aivOffset.rmsNormCkvOffset;            // 512 + (512 + 64) * idx
    // 以下的Offset均是与batchOffset无关的，仅初始化一次即可。
    if (batchOffset == 0) {
        aivOffset.mmQnPreDequantOffset = baseParams_->mm3SingleCoreN * cubeBlockIdx_; // qcQrResOffset
        aivOffset.mmQnPreDequantResOffset = baseParams_->mm3SingleCoreN /
                                            (baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) *
                                            baseParams_->dimHeadSizeQc * cubeBlockIdx_;
        aivOffset.ropeQrOffset = aivOffset.mmQnPreDequantOffset + baseParams_->dimHeadSizeQc;
        aivOffset.ropeQrResOffset =
            (baseParams_->mm3SingleCoreN / (baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope)) *
            baseParams_->dimHeadRope * cubeBlockIdx_;
    }
}

template <typename MLAPT>
template <typename T, typename O, typename S>
__aicore__ inline void
MlaPrologVecS1CubS2<MLAPT>::MatmulSplitN(const GlobalTensor<O>& tensorResGm, const GlobalTensor<T>& tensorAGm,
                                         const GlobalTensor<T>& tensorBGm, const MMParams& mmPara,
                                         const UsedBlockParams& mmBlockParams, const GlobalTensor<S>& tensorAScaleGm,
                                         const GlobalTensor<S>& tensorBScaleGm)
{
    if (blockIdx_ < mmBlockParams.blockStartIdx || blockIdx_ >= mmBlockParams.blockEndIdx) {
        return;
    }
    uint32_t totalN = mmPara.n;
    uint32_t splitSizeN = mmPara.baseN;
    uint32_t nLoops = CeilDivT(totalN, splitSizeN);
    uint32_t tailN = splitSizeN;
    for (int64_t nIdx = 0; nIdx < nLoops; nIdx++) {
        if (nIdx == nLoops - 1) {
            tailN = totalN - (nLoops - 1) * splitSizeN;
        }
        MatmulSplitK<T, O, S>(tensorResGm, tensorAGm, tensorBGm, mmPara, bufParam_, nIdx * splitSizeN, tailN,
                              tensorAScaleGm, tensorBScaleGm);
    }
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQcQr(AicOffset& aicOffset)
{
    if (blockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    // RmsNorm(Cq) ──> MatmulQcQr ──> MatmulQn
    //                           └──> Rope(Qr)

    constexpr uint32_t mSize =
        (sizeof(mmQcQrInputType) == sizeof(int8_t)) ? INT8_AFULLLOAD_MAX_MSIZE : BF16_AFULLLOAD_MAX_MSIZE;
    bool isAFullLoad = (mmQcQrParam_.m <= mSize) ? true : false;

    uint32_t nInput = mmQcQrParam_.n;
    uint32_t nL1SplitSize = mmQcQrParam_.baseN;
    uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
    if (isAFullLoad) {
        MatmulQcQrLoadA(aicOffset);
    }
    MatmulQcQrSplitN(aicOffset, isAFullLoad, nInput, nL1SplitSize, nL1loops);
    if (isAFullLoad) {
        SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (bufParam_.aL1BufIter & 1u));
        bufParam_.aL1BufIter++;
    }
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQcQrLoadA(AicOffset& aicOffset)
{
    uint32_t offsetL1B = L1_B_SIZE / 2 / sizeof(rmsNormCqOutputType); // 2表示scale起始地址固定从L1B上ping的64k开始
    WaitFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT);
    LoadL1AAndScale<rmsNormCqOutputType, dequantScaleType, false, true>(
        rmsNormCqResGm_[aicOffset.rmsNormCqResOffset], dequantTool_.deQuantScaleCqGm_[aicOffset.dequantScaleCqOffset],
        mmQcQrParam_.m, mmQcQrParam_.k, mmQcQrParam_.k, mmQcQrParam_.kScale, offsetL1B, bufParam_);
    SetFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT);
    WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (bufParam_.aL1BufIter & 1u));
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQcQrSplitN(AicOffset& aicOffset, bool isAFullLoad,
                                                                    uint32_t nInput, uint32_t nL1SplitSize,
                                                                    uint32_t nL1loops)
{
    uint32_t tailSplitSize = nL1SplitSize;
    for (int64_t nIdx = 0; nIdx < nL1loops; nIdx++) {
        if (nIdx == nL1loops - 1) {
            tailSplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
        }
        if (isAFullLoad) {
            MatmulSplitK<rmsNormCqOutputType, mmQcQrOutputType, dequantScaleType, true, true>(
                mmQcQrResGm_[aicOffset.qcQrResOffset], rmsNormCqResGm_[aicOffset.rmsNormCqResOffset],
                weightUqQrGm_[aicOffset.weightUqQrOffset], mmQcQrParam_, bufParam_, nIdx * nL1SplitSize, tailSplitSize,
                dequantTool_.deQuantScaleCqGm_[aicOffset.dequantScaleCqOffset],
                deqScaleQcQrW_[aicOffset.dequantScaleWuqqrOffset]);
        } else {
            MatmulSplitK<rmsNormCqOutputType, mmQcQrOutputType, dequantScaleType, false, true>(
                mmQcQrResGm_[aicOffset.qcQrResOffset], rmsNormCqResGm_[aicOffset.rmsNormCqResOffset],
                weightUqQrGm_[aicOffset.weightUqQrOffset], mmQcQrParam_, bufParam_, nIdx * nL1SplitSize, tailSplitSize,
                dequantTool_.deQuantScaleCqGm_[aicOffset.dequantScaleCqOffset],
                deqScaleQcQrW_[aicOffset.dequantScaleWuqqrOffset]);
        }
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FINISH_MM_QCQR_SPLIT_N);
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnWeightPreload(int64_t weightUkOffset)
{
    uint32_t maxBlockIdx = baseParams_->mm4BlockNum;
    if (blockIdx_ >= maxBlockIdx) {
        return;
    }
    if (mmQnParam_.k > mmQnParam_.baseK) {
        return;
    }
    int64_t weightOffset = weightUkOffset;
    LoadL1B<mmQnInputType, DataFormat::ND, false>(weightUkGm_[weightOffset], mmQnParam_.n, mmQnParam_.n, mmQnParam_.k,
                                                  mmQnParam_.k, bufParam_);
    WaitFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + (bufParam_.bL1BufIter & 1u));
    weightOffset += static_cast<int64_t>(baseParams_->dimHeadSizeQc) * static_cast<int64_t>(baseParams_->headSizeCkv);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQn(int64_t qcOffset, int64_t weightUkOffset,
                                                            int64_t qnResOffset, int64_t subLoopTimes)
{
    uint32_t maxBlockIdx = baseParams_->mm4BlockNum;
    if (blockIdx_ >= maxBlockIdx) {
        return;
    }
    // MatmulQcQr ──> MatmulQn ──> query_out
    // [32, 128] * [128, 512] = [32, 512]
    // [32, 2, 128] * [2, 128, 512] = [32, 2, 512]
    bool needSparseSync = subLoopTimes > MAX_SYNC_FLAG_COUNT;
    for (int64_t i = 0; i < subLoopTimes; i++) {
        if (!needSparseSync || i % 2 == 0 || i == subLoopTimes - 1) {
            CrossCoreWaitFlag(FINISH_VEC_DEQUANT_QC_SPLIT_N);
        }
        if (unlikely(mmQnParam_.baseK < mmQnParam_.k)) {
            uint32_t nInput = baseParams_->headSizeCkv;
            uint32_t nL1SplitSize = mmQnParam_.baseN;
            uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
            uint32_t subNL1SplitSize = nL1SplitSize;
            for (int64_t nL1 = 0; nL1 < nL1loops; nL1++) {
                if (nL1 == nL1loops - 1) {
                    subNL1SplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
                }
                MatmulSplitK<mmQnInputType, mmQnOutputType, dequantScaleType, false, false, false, DataFormat::ND>(
                    mmQnResGm_[qnResOffset], mmQcQrResDequantGm_[qcOffset], weightUkGm_[weightUkOffset], mmQnParam_,
                    bufParam_, nL1 * nL1SplitSize, subNL1SplitSize);
            }
        } else {
            if (i < 1) {
                MatmulFullLoad<mmQnInputType, mmQnOutputType, dequantScaleType, true, true>(
                    mmQnResGm_[qnResOffset], mmQcQrResDequantGm_[qcOffset], weightUkGm_[weightUkOffset], mmQnParam_,
                    bufParam_);
            } else {
                MatmulFullLoad<mmQnInputType, mmQnOutputType, dequantScaleType, false, true>(
                    mmQnResGm_[qnResOffset], mmQcQrResDequantGm_[qcOffset], weightUkGm_[weightUkOffset], mmQnParam_,
                    bufParam_);
            }
        }
        qcOffset += static_cast<int64_t>(baseParams_->dimHeadSizeQc);
        weightUkOffset +=
            static_cast<int64_t>(baseParams_->dimHeadSizeQc) * static_cast<int64_t>(baseParams_->headSizeCkv);
        qnResOffset += static_cast<int64_t>(baseParams_->headSizeCkv);
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::CopyInSinCos(int64_t tokenIndex, int64_t curVecToken,
                                                                int64_t batchOffset, int64_t curStepBatchSize)
{
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    // 如果是切N场景，mm3的每个C核都会做rope
    if (cubeBlockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    // 如果curStepBatchSize是偶数，则两个核平分；如果curStepBatchSize是奇数，则奇数核比偶数核多分一个
    // >> 1 是将curStepBatchSize分到每个vec核上；
    uint32_t subBlockIdx_ = blockIdx_ % cvRatio_;
    int64_t offset = (curStepBatchSize / cvRatio_) * subBlockIdx_ + batchOffset;
    GatherSinCos<ropeSinCosType, ropeComputType>(cosLocal_, sinLocal_, ropeCosGm_, ropeSinGm_, offset,
                                                 (curStepBatchSize + cvRatio_ - 1) / cvRatio_, shareTmpUb, vectorRow_,
                                                 baseParams_->dimHeadRope);
}

template <typename MLAPT> __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::CopyGlobalParams()
{
    // rmsnormGammaCq
    DataCopy(rmsnormGammaCqLocal_, rmsnormGammaCqGm_, baseParams_->headSizeCq);

    // rmsnormGammaCkv
    DataCopy(rmsnormGammaCkvLocal_, rmsnormGammaCkvGm_, baseParams_->headSizeCkv);
}

/**
 * @brief RmsNormCq流程，融合了dynamicquant
          内部所需空间约为 curVecToken(128) * 8*4 + 8*4 + (4*vectorRow_*baseParams_->headSizeCq + 8)*4 = 28.0625K
 */
template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormCq(int64_t tokenIndex, int64_t rmsNormCqOffset,
                                                             int64_t rmsNormCqResOffset, int64_t curVecToken,
                                                             int64_t curBlockTokenOffset)
{
    if (curVecToken == 0) {
        return;
    }
    if (blockIdx_ >= curVectorBlockNum_) {
        return;
    }
    uint64_t dequantScaleXSize = 1;
    dequantScaleXSize = baseParams_->headSizeX / FP8_E4M3_BLOCK_SIZE;
    uint64_t dequantScaleCqElementNum = dequantScaleCqSize_ / sizeof(dequantScaleType);
    uint64_t dequantScaleXElementNum = Align(dequantScaleXSize, BYTE_BLOCK) / sizeof(float);
    int64_t stepTokenIndex = tokenIndex;
    LocalTensor<rmsNormCqOutputType> outputLocal = shareBuffer_.Get<rmsNormCqOutputType>();
    LocalTensor<dequantScaleType> dequantScaleQcQr =
        outputLocal[baseParams_->headSizeCq].template ReinterpretCast<dequantScaleType>();
    LocalTensor<float> dequantScaleXLocal =
        dequantScaleQcQr[curVecToken * dequantScaleCqElementNum].template ReinterpretCast<float>();
    LocalTensor<uint8_t> shareTmpUb = dequantScaleXLocal[dequantScaleXElementNum].template ReinterpretCast<uint8_t>();
    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
        RmsNormCqProcess(outputLocal, dequantScaleQcQr, dequantScaleXLocal, shareTmpUb, tokenIndex, rmsNormCqOffset,
                         rmsNormCqResOffset, curVecTokenIdx, dequantScaleCqElementNum);
        rmsNormCqOffset += static_cast<int64_t>(baseParams_->headSizeCq);
        rmsNormCqResOffset += static_cast<int64_t>(baseParams_->headSizeCq);
        tokenIndex++;
    }

    CopyDequantScaleCq(dequantScaleCqElementNum, dequantScaleQcQr, curVecToken, curBlockTokenOffset);
    CopyQueryNormScale(stepTokenIndex, dequantScaleQcQr, curVecToken);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormCqProcess(
    LocalTensor<rmsNormCqOutputType>& outputLocal, LocalTensor<dequantScaleType>& dequantScaleQcQr,
    LocalTensor<float>& dequantScaleXLocal, LocalTensor<uint8_t>& shareTmpUb, int64_t tokenIndex,
    int64_t rmsNormCqOffset, int64_t rmsNormCqResOffset, int64_t curVecTokenIdx, uint64_t dequantScaleCqElementNum)
{
    // MatmulCq ──> RmsNorm(Cq) ──> MatmulQcQr
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    // dequantScaleXGm_  [BS , 1] 每个每个token对应一个系数，此处扩展为一个DataBlock
    uint64_t scaleOffset = curVecTokenIdx * dequantScaleCqElementNum;
    RmsNormParam rmsNormParams = {
        baseParams_->reciprocalCq,         // reciprocal
        baseParams_->epsilonCq,            // epsilon
        static_cast<uint32_t>(vectorRow_), // row
        baseParams_->headSizeCq,           // col
        baseParams_->qcQrScale,            // scale
        baseParams_->isQcQrScaleEnable,    // isScaleEnable
    };
    RmsNormDynamicQuant<mmCqOutputType, rmsNormGammaType, float, rmsNormComputType, rmsNormCqOutputType,
                        dequantScaleType>(outputLocal, dequantScaleQcQr[scaleOffset], mmCqResGm_[rmsNormCqOffset],
                                          rmsnormGammaCqLocal_, smoothScaleCqLocal_, dequantScaleWDqLocal_,
                                          dequantScaleXLocal, shareTmpUb, rmsNormParams, false);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    // RmsNorm(Cq)的结果拷进mmCqResGm_中，用于MatmulQcQr的A矩阵
    DataCopy(rmsNormCqResGm_[rmsNormCqResOffset], outputLocal, baseParams_->headSizeCq);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::CopyDequantScaleCq(uint64_t dequantScaleCqElementNum,
                                                                      LocalTensor<dequantScaleType>& dequantScaleQcQr,
                                                                      int64_t curVecToken, int64_t curBlockTokenOffset)
{
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dequantTool_.deQuantScaleCqGm_[curBlockTokenOffset * dequantScaleCqElementNum], dequantScaleQcQr,
             curVecToken * dequantScaleCqElementNum);
}
template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::CopyQueryNormScale(int64_t stepTokenIndex,
                                                                      LocalTensor<dequantScaleType>& dequantScaleQcQr,
                                                                      int64_t curVecToken)
{
    DataCopyPad(
        dequantScaleQNormGm_[stepTokenIndex * static_cast<uint16_t>((baseParams_->headSizeCq / FP8_E4M3_BLOCK_SIZE))],
        dequantScaleQcQr,
        {static_cast<uint16_t>(curVecToken),
         static_cast<uint16_t>(sizeof(dequantScaleQNormType) * (baseParams_->headSizeCq / FP8_E4M3_BLOCK_SIZE)), 0, 0});
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormCkv(LocalTensor<float>& dequantScaleXLocal,
                                                              LocalTensor<uint8_t>& shareTmpUb,
                                                              CkvkrParams rmsNormAndScatterCkvParams)
{
    // Reserve the whole packed BF16 row before the scratch space. RMSNorm only writes the CKV prefix.
    LocalTensor<kvCacheType> ckvOutLocal = shareTmpUb.ReinterpretCast<kvCacheType>();
    const uint32_t outputCols = baseParams_->dtileSize;
    uint32_t ckvOutSize = vectorRow_ * outputCols * sizeof(kvCacheType);
    LocalTensor<uint8_t> ckvNormTmpUb = shareTmpUb[ckvOutSize].template ReinterpretCast<uint8_t>();

    RmsNormParam ckvNormParams = {
        baseParams_->reciprocalCkv,        // reciprocal
        baseParams_->epsilonCkv,           // epsilon
        static_cast<uint32_t>(vectorRow_), // row
        baseParams_->headSizeCkv,          // col
        baseParams_->kcScale,              // scale
        baseParams_->isKcScaleEnable,      // isScaleEnable
    };
    RmsNormNormal<mmCkvKrOutputType, rmsNormGammaType, rmsNormComputType, rmsNormCkvOutputType, dequantScaleType>(
        ckvOutLocal, mmCkvKrResGm_[rmsNormAndScatterCkvParams.offset], rmsnormGammaCkvLocal_, dequantScaleWDkvKrLocal_,
        dequantScaleXLocal, ckvNormTmpUb, ckvNormParams);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RopeAndScatterPackedKv(LocalTensor<float>& dequantScaleXLocal,
                                                                          LocalTensor<uint8_t>& shareTmpUb,
                                                                          LocalTensor<ropeComputType>& cosLocalCkvKr,
                                                                          LocalTensor<ropeComputType>& sinLocalCkvKr,
                                                                          CkvkrParams ropeAndScatterKrParams)
{
    const uint32_t krOffset = baseParams_->headSizeCkv;
    LocalTensor<krCacheType> krOutLocal = shareTmpUb.ReinterpretCast<krCacheType>()[krOffset];
    LocalTensor<uint8_t> krRopeTmpUb = krOutLocal[baseParams_->dimHeadRope].template ReinterpretCast<uint8_t>();
    int64_t krStride = static_cast<int64_t>(baseParams_->headSizeCkv + baseParams_->headSizeKr); // 512 + 64

    LocalTensor<ropeComputType> cosKrLocal;
    LocalTensor<ropeComputType> sinKrLocal;
    cosKrLocal = cosLocalCkvKr[baseParams_->dimHeadRope * ropeAndScatterKrParams.curVecTokenIdx];
    sinKrLocal = sinLocalCkvKr[baseParams_->dimHeadRope * ropeAndScatterKrParams.curVecTokenIdx];
    Rectangle krRopeParams{
        static_cast<uint32_t>(vectorRow_),               // row
        static_cast<uint32_t>(baseParams_->dimHeadRope), // col
        static_cast<uint32_t>(krStride)                  // stride
    };
    RotaryPosEmbPerTensor<mmCkvKrOutputType, ropeComputType, krCacheType, false, MLAPT::enableRope>(
        krOutLocal, mmCkvKrResGm_[ropeAndScatterKrParams.offset], cosKrLocal, sinKrLocal, krRopeTmpUb, krRopeParams);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    // Refuse out-of-range physical slots, including padding indices.
    const int64_t slot = cacheIndexGm_(ropeAndScatterKrParams.tokenIndex);
    if (slot >= 0 && slot < static_cast<int64_t>(baseParams_->blockNum) * baseParams_->blockSize) {
        ScatterCache<kvCacheType, false>(kvCacheGm_, shareTmpUb.ReinterpretCast<kvCacheType>(),
                                         ScatterCacheParams{baseParams_->blockSize, slot, vectorRow_,
                                                            baseParams_->dtileSize, baseParams_->dtileSize,
                                                            static_cast<int64_t>(baseParams_->kvCacheStride0)});
    }

    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormRopeScatterCkvKr(int64_t tokenIndex, int64_t rmsNormCkvOffset,
                                                                           int64_t ropeKrOffset, int64_t curVecToken)
{
    if (curVecToken == 0) {
        return;
    }
    if (blockIdx_ >= curVectorBlockNum_) {
        return;
    }
    LocalTensor<float> xDeqScaleLocal = shareBuffer_.Get<float>();
    LocalTensor<ropeComputType> cosLocalKr =
        xDeqScaleLocal[FP32_BLOCK_ELEMENT_NUM].template ReinterpretCast<ropeComputType>();
    LocalTensor<ropeComputType> sinLocalKr = cosLocalKr[baseParams_->dimHeadRope * curVecToken];
    LocalTensor<uint8_t> krTmpUb =
        sinLocalKr[baseParams_->dimHeadRope * curVecToken].template ReinterpretCast<uint8_t>();
    GatherSinCos<ropeSinCosType, ropeComputType>(cosLocalKr, sinLocalKr, ropeCosGm_, ropeSinGm_, tokenIndex,
                                                 curVecToken, krTmpUb, vectorRow_, baseParams_->dimHeadRope);
    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        CkvkrParams ckvScatterParams{tokenIndex, rmsNormCkvOffset, curVecTokenIdx, 0, 0, 0};

        CkvkrParams krScatterParams{tokenIndex, ropeKrOffset, curVecTokenIdx, 0, 0, 0};

        RmsNormCkv(xDeqScaleLocal, krTmpUb, ckvScatterParams);
        // RoPE loads its input into the scratch space just consumed by RMSNorm.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        RopeAndScatterPackedKv(xDeqScaleLocal, krTmpUb, cosLocalKr, sinLocalKr, krScatterParams);

        tokenIndex += 1;
        rmsNormCkvOffset += static_cast<int64_t>(baseParams_->headSizeCkv + baseParams_->dimHeadRope);
        ropeKrOffset += static_cast<int64_t>(baseParams_->headSizeCkv + baseParams_->dimHeadRope);
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RopeQrSplitN(const RopeQrSplitNParams& ropeQrSplitNParams)
{
    uint32_t ropeCnt = ropeQrSplitNParams.ropeCnt;
    uint32_t colQr = baseParams_->dimHeadRope;
    DataCopyParams outputRopeParams{
        static_cast<uint16_t>(ropeCnt), static_cast<uint16_t>(colQr * sizeof(ropeOutputType) / ALIGN_BLOCK_SIZE), 0,
        static_cast<uint16_t>(ropeQrSplitNParams.ropeDstStride * sizeof(ropeOutputType) / ALIGN_BLOCK_SIZE)};

    Rectangle ropeParams{
        ropeCnt,                                             // row
        colQr,                                               // col
        static_cast<uint32_t>(ropeQrSplitNParams.ropeStride) // stride
    };

    GlobalTensor<mmQcQrOutputType> inputGmRope = mmQcQrResGm_[ropeQrSplitNParams.ropeQrOffset];
    GlobalTensor<ropeOutputType> outputGmRope = qrOutGm_[ropeQrSplitNParams.ropeQrResOffset];

    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    LocalTensor<ropeOutputType> outputLocalRope = shareTmpUb.ReinterpretCast<ropeOutputType>();
    LocalTensor<uint8_t> ropeShareTmpUb = outputLocalRope[ropeCnt * colQr].template ReinterpretCast<uint8_t>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    RotaryPosEmbPerHead<mmQcQrOutputType, ropeComputType, ropeOutputType, false, MLAPT::enableRope>(
        outputLocalRope, inputGmRope[ropeQrSplitNParams.inputOffsetRope], cosLocal_[ropeQrSplitNParams.sinCosOffset],
        sinLocal_[ropeQrSplitNParams.sinCosOffset], ropeShareTmpUb, ropeParams, ropeQrSplitNParams.ropeStride);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

    DataCopy(outputGmRope[ropeQrSplitNParams.outputOffsetRope], outputLocalRope, outputRopeParams);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::CastQcQrSplitN(const CastQcQrSplitNParams& castQcQrSplitN)
{
    uint32_t row = mmQcQrParam_.m;
    uint32_t colQc = baseParams_->dimHeadSizeQc;
    uint32_t colQcSingle = colQc / cvRatio_;
    uint32_t count = row * colQcSingle;

    DataCopyParams inputCopyParams{
        static_cast<uint16_t>(row), static_cast<uint16_t>(colQcSingle * sizeof(mmQcQrOutputType) / ALIGN_BLOCK_SIZE),
        static_cast<uint16_t>(castQcQrSplitN.srcStride * sizeof(mmQcQrOutputType) / ALIGN_BLOCK_SIZE), 0};

    DataCopyParams outputCopyParams{
        static_cast<uint16_t>(row), static_cast<uint16_t>(colQcSingle * sizeof(mmQnInputType) / ALIGN_BLOCK_SIZE), 0,
        static_cast<uint16_t>(castQcQrSplitN.dstStride * sizeof(mmQnInputType) / ALIGN_BLOCK_SIZE)};

    GlobalTensor<mmQcQrOutputType> inputGm = mmQcQrResGm_[castQcQrSplitN.mmQnPreCastOffset];
    GlobalTensor<mmQnInputType> outputGm = mmQcQrResDequantGm_[castQcQrSplitN.mmQnPreCastResOffset];

    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    LocalTensor<mmQcQrOutputType> inputLocal = shareTmpUb.ReinterpretCast<mmQcQrOutputType>();
    LocalTensor<mmQnInputType> outputLocal = inputLocal.template ReinterpretCast<mmQnInputType>();

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    DataCopy(inputLocal, inputGm[castQcQrSplitN.inputOffset], inputCopyParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    // cast
    Cast(outputLocal, inputLocal, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    // copy out
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(outputGm[castQcQrSplitN.outputOffset], outputLocal, outputCopyParams);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::DequantAndRopeSplitNSyncMMQcQr(int64_t mmQnPreDequantOffset,
                                                                                  int64_t mmQnPreDequantResOffset,
                                                                                  int64_t ropeQrOffset,
                                                                                  int64_t ropeQrResOffset)
{
    if (cubeBlockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    // mmQcQr一个C核算stepBatchSize * singleN，每两个V核做对应C核输出的Qc部分的dequant
    // singleN一定整除(dimHeadSizeQc + dimHeadSizeQc)，保证dequant能找到dimHeadSizeQc部分的起始位置
    uint32_t subBlockIdx_ = blockIdx_ % cvRatio_;
    uint32_t colCube = mmQcQrParam_.baseN;
    uint32_t colQc = baseParams_->dimHeadSizeQc;
    uint32_t colQr = baseParams_->dimHeadRope;
    uint32_t oriCol = mmQcQrParam_.n;
    uint32_t colOffsetCube = 0;

    // DequantSplitN参数
    uint32_t srcStride = baseParams_->headSizeQc + baseParams_->headSizeQr - baseParams_->dimHeadSizeQc / cvRatio_;
    uint32_t dstStride = baseParams_->headSizeQc - baseParams_->dimHeadSizeQc / cvRatio_;
    uint32_t colQcSingle = colQc / cvRatio_;
    uint32_t colOffsetVec = 0;
    uint32_t inputOffset = subBlockIdx_ * colQcSingle;
    uint32_t outputOffset = inputOffset;

    // RopeQrSplitN参数
    uint32_t ropeDstStride = baseParams_->headSizeQr - colQr;
    // CV1:2和1:1，M轴方向切成2块处理
    uint32_t ropeCntDown = mmQcQrParam_.m / 2;
    // cv1:1时，为了防止UB内存溢出，每次处理一半的数量
    uint32_t ropeCnt = cvRatio_ == 1 ? ropeCntDown : (mmQcQrParam_.m + subBlockIdx_) / cvRatio_;
    int64_t ropeStride = static_cast<int64_t>(baseParams_->numHeadSize) * static_cast<int64_t>(colQc + colQr);
    uint32_t inputOffsetRope = ropeCntDown * subBlockIdx_ * ropeStride;
    uint32_t outputOffsetRope = ropeCntDown * subBlockIdx_ * baseParams_->headSizeQr;
    uint32_t deqScaleOffset = 0;
    uint32_t colOffsetRope = 0;
    uint32_t deQuantScaleCqOffset = ropeCntDown * subBlockIdx_ * FP32_BLOCK_ELEMENT_NUM;
    // cube一次处理row*colCube，对应的两个vec一次处理row*colQc，两vec之间切colQc
    // 等cube生产足够数据了以后，vec开始消费
    uint32_t dequantLoopCount = 0;
    uint32_t totalDequantLoops = CeilDiv(oriCol, (colQc + colQr));
    bool needSparseSync = totalDequantLoops > MAX_SYNC_FLAG_COUNT;
    while (colOffsetCube < oriCol) { // 循环CeilDiv(oriCol, colCube)次
        colOffsetCube += colCube;
        if (colOffsetCube > oriCol) { // 当oriCol不被colCube整除时，mm最后一个base块需要刷新col end
            colOffsetCube = oriCol;
        }
        CrossCoreWaitFlag(FINISH_MM_QCQR_SPLIT_N);
        DequantRopeSplitNDequantLoop(mmQnPreDequantOffset, mmQnPreDequantResOffset, colQc, colQr, colOffsetCube,
                                     srcStride, dstStride, inputOffset, outputOffset, totalDequantLoops, needSparseSync,
                                     colOffsetVec, dequantLoopCount);
        DequantRopeSplitNRopeLoop(ropeQrOffset, ropeQrResOffset, colQc, colQr, colOffsetCube, ropeDstStride, ropeCnt,
                                  ropeStride, inputOffsetRope, outputOffsetRope, deqScaleOffset, deQuantScaleCqOffset,
                                  colOffsetRope);
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::DequantRopeSplitNDequantLoop(
    int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset, uint32_t colQc, uint32_t colQr,
    uint32_t colOffsetCube, uint32_t srcStride, uint32_t dstStride, uint32_t& inputOffset, uint32_t& outputOffset,
    uint32_t totalDequantLoops, bool needSparseSync, uint32_t& colOffsetVec, uint32_t& dequantLoopCount)
{
    // DequantSplitN
    while (colOffsetVec + colQc <= colOffsetCube) { // 循环singleNumHeadSize次
        CastQcQrSplitN(CastQcQrSplitNParams{mmQnPreDequantOffset, mmQnPreDequantResOffset, inputOffset, outputOffset,
                                            srcStride, dstStride});
        if (!needSparseSync || dequantLoopCount % 2 == 0 || dequantLoopCount == totalDequantLoops - 1) {
            CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_DEQUANT_QC_SPLIT_N);
        }
        dequantLoopCount++;
        colOffsetVec += (colQc + colQr);
        inputOffset += (colQc + colQr);
        outputOffset += colQc;
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::DequantRopeSplitNRopeLoop(
    int64_t ropeQrOffset, int64_t ropeQrResOffset, uint32_t colQc, uint32_t colQr, uint32_t colOffsetCube,
    uint32_t ropeDstStride, uint32_t ropeCnt, int64_t ropeStride, uint32_t& inputOffsetRope, uint32_t& outputOffsetRope,
    uint32_t& deqScaleOffset, uint32_t deQuantScaleCqOffset, uint32_t& colOffsetRope)
{
    // RopeQrSplitN
    while ((colOffsetRope + colQc + colQr) <= colOffsetCube) {
        RopeQrSplitN(RopeQrSplitNParams{ropeQrOffset, ropeQrResOffset, inputOffsetRope, deqScaleOffset,
                                        outputOffsetRope, ropeStride, ropeDstStride, deQuantScaleCqOffset, 0, ropeCnt});
        colOffsetRope += (colQc + colQr);
        inputOffsetRope += (colQc + colQr);
        deqScaleOffset += (colQc + colQr);
        outputOffsetRope += colQr;
    }
}

} // namespace PackedMlaProlog

#endif // MLA_PROLOG_VEC_S1_CUB_S2_H
