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
 * \file vf_flash_decode_arch35.h
 * \brief
 */
#ifndef MY_FLASH_DECODE_ARCH35_H
#define MY_FLASH_DECODE_ARCH35_H

#include "kernel_tensor.h"

constexpr float FLT_ZERO = 0;
// The FA softmax maximum uses -FLT_MAX_NEW as the fully masked row sentinel.
constexpr float FLT_MAX_NEW = 3.402823466e+38F;

enum class SinkInjectStage : uint8_t {
    AT_FA_PROLOGUE,
    AT_FD_EPILOGUE,
};

namespace FaVectorApi {
// bf16->fp32
static constexpr Reg::CastTrait castTraitFp16_32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// 处理循环splitKVIndex=0的场景，vregDst需要置0
template <typename T>
__simd_vf__ void ReduceFinalRes_0_VF(__ubuf__ T* dstUb, __ubuf__ T* lseUb, __ubuf__ T* accumOutUb, uint16_t k,
                                     uint16_t z, uint32_t dealNum1Reg, uint32_t repStride, const uint16_t floatRepSize,
                                     const uint16_t dLoops, uint32_t dealRowCount, uint32_t splitKVIndex)
{
    Reg::RegTensor<T> vregDst;
    Reg::RegTensor<T> vregLse;
    Reg::RegTensor<T> vregAccumOut;
    uint32_t n = dealNum1Reg;
    Reg::MaskReg pregTailN = Reg::UpdateMask<T>(n);

    for (k = 0; k < static_cast<uint16_t>(dealRowCount); k++) { // repeat g

        Reg::LoadAlign<T, Reg::LoadDist::DIST_BLK>(vregLse,
                                                   (__ubuf__ float*&)lseUb + splitKVIndex * dealRowCount * 8 + k * 8);
        for (z = 0; z < dLoops; z++) {
            // splitKVIndex=0的场景，vregDst不需要load，直接置0
            Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregDst, FLT_ZERO, pregTailN);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(
                vregAccumOut, (__ubuf__ float*&)accumOutUb + k * repStride * 8 + z * floatRepSize);
            Reg::Mul<T, Reg::MaskMergeMode::ZEROING>(vregAccumOut, vregLse, vregAccumOut, pregTailN);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregDst, vregDst, vregAccumOut, pregTailN);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(
                (__ubuf__ float*&)dstUb + k * repStride * 8 + z * floatRepSize, vregDst, pregTailN);
        }
    }
}

template <typename T>
__aicore__ inline void ReduceFinalRes_0(LocalTensor<T>& dstLocal, LocalTensor<T>& lseLocal,
                                        LocalTensor<T>& accumOutLocal, uint32_t dealRowCount, uint64_t headDimAlignFp32,
                                        uint32_t splitKVIndex)
{
    __ubuf__ T* dstUb = (__ubuf__ T*)dstLocal.GetPhyAddr();
    __ubuf__ T* lseUb = (__ubuf__ T*)lseLocal.GetPhyAddr();
    __ubuf__ T* accumOutUb = (__ubuf__ T*)accumOutLocal.GetPhyAddr();
    uint16_t z = 0;
    uint16_t k = 0;
    const uint16_t floatRepSize = 64;
    const uint16_t dLoops = headDimAlignFp32 / floatRepSize;
    uint32_t dealNum1Reg = 256 / sizeof(float);
    uint32_t repStride = headDimAlignFp32 / 8;

    ReduceFinalRes_0_VF<T>(dstUb, lseUb, accumOutUb, k, z, dealNum1Reg, repStride, floatRepSize, dLoops, dealRowCount,
                           splitKVIndex);
}

// 处理循环splitKVIndex>0的场景，reg_dst需要先从dstUb中load之前的结果，再进行add
template <typename T>
__simd_vf__ void ReduceFinalRes_Rest_VF(__ubuf__ T* dstUb, __ubuf__ T* lseUb, __ubuf__ T* accumOutUb, uint16_t k,
                                        uint16_t z, uint32_t dealNum1Reg, uint32_t repStride,
                                        const uint16_t floatRepSize, const uint16_t dLoops, uint32_t dealRowCount,
                                        uint32_t splitKVIndex)
{
    Reg::RegTensor<T> vregDst;
    Reg::RegTensor<T> vregLse;
    Reg::RegTensor<T> vregAccumOut;
    uint32_t n = dealNum1Reg;
    Reg::MaskReg pregTailN = Reg::UpdateMask<T>(n);
    uint32_t stride = (0x1 << 16) | 0x8;

    for (k = 0; k < static_cast<uint16_t>(dealRowCount); k++) { // repeat g
        Reg::LoadAlign<T, Reg::LoadDist::DIST_BLK>(vregLse,
                                                   (__ubuf__ float*&)lseUb + splitKVIndex * dealRowCount * 8 + k * 8);
        for (z = 0; z < dLoops; z++) {
            // splitKVIndex>0的场景，reg_dst需要先从dstUb中load之前的结果，再进行add
            Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregDst,
                                                        (__ubuf__ float*&)dstUb + k * repStride * 8 + z * floatRepSize);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(
                vregAccumOut, (__ubuf__ float*&)accumOutUb + k * repStride * 8 + z * floatRepSize);
            Reg::Mul<T, Reg::MaskMergeMode::ZEROING>(vregAccumOut, vregLse, vregAccumOut, pregTailN);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregDst, vregDst, vregAccumOut, pregTailN);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(
                (__ubuf__ float*&)dstUb + k * repStride * 8 + z * floatRepSize, vregDst, pregTailN);
        }
    }
}

template <typename T>
__aicore__ inline void ReduceFinalRes_Rest(LocalTensor<T>& dstLocal, LocalTensor<T>& lseLocal,
                                           LocalTensor<T>& accumOutLocal, uint32_t dealRowCount,
                                           uint64_t headDimAlignFp32, uint32_t splitKVIndex)
{
    __ubuf__ T* dstUb = (__ubuf__ T*)dstLocal.GetPhyAddr();
    __ubuf__ T* lseUb = (__ubuf__ T*)lseLocal.GetPhyAddr();
    __ubuf__ T* accumOutUb = (__ubuf__ T*)accumOutLocal.GetPhyAddr();
    uint16_t k = 0;
    uint16_t z = 0;
    uint32_t dealNum1Reg = 256 / sizeof(float);
    uint32_t repStride = headDimAlignFp32 / 8;
    const uint16_t floatRepSize = 64;
    const uint16_t dLoops = headDimAlignFp32 / floatRepSize;

    ReduceFinalRes_Rest_VF<T>(dstUb, lseUb, accumOutUb, k, z, dealNum1Reg, repStride, floatRepSize, dLoops,
                              dealRowCount, splitKVIndex);
}

template <typename T>
__aicore__ inline void ReduceFinalRes_VF(LocalTensor<T>& dstLocal, LocalTensor<T>& lseLocal,
                                         LocalTensor<T>& accumOutLocal, uint32_t dealRowCount,
                                         uint64_t headDimAlignFp32, uint32_t splitKVIndex)
{
    if (splitKVIndex == 0) {
        ReduceFinalRes_0(dstLocal, lseLocal, accumOutLocal, dealRowCount, headDimAlignFp32, splitKVIndex);
    } else {
        ReduceFinalRes_Rest(dstLocal, lseLocal, accumOutLocal, dealRowCount, headDimAlignFp32, splitKVIndex);
    }
}

// //lseUb作为scale最终输出
template <typename T, typename SINK_T, SinkInjectStage SINK_INJECT_STAGE = SinkInjectStage::AT_FD_EPILOGUE>
__simd_vf__ void ComputeScaleValue_8_VF_FD(__ubuf__ T* lseSink, __ubuf__ T* lseMax, __ubuf__ T* lseMaxTmp,
                                           __ubuf__ T* lseSum, __ubuf__ T* lseSumTmp, __ubuf__ T* lseOutUb,
                                           __ubuf__ T* lseUb, __ubuf__ T* lseMaxReduce, uint32_t dealCount, uint16_t i,
                                           uint32_t dealRowCount, uint32_t actualCombineLoopSize,
                                           uint16_t softmaxLseFlag, uint16_t learnableSinkFlag,
                                           float minCheckValue = -FLT_MAX_NEW)
{
    Reg::RegTensor<T> vregLseMax;
    Reg::RegTensor<T> vregLseMaxTmp;
    Reg::RegTensor<T> vregRes;
    Reg::RegTensor<T> vregLseSum;
    Reg::RegTensor<T> vregLseSumTmp;
    Reg::RegTensor<T> vregLseSinkCast;
    uint16_t blockStride = 0x1;
    uint16_t repeatStride = dealRowCount;
    uint32_t n = dealCount;
    Reg::MaskReg pregTailN = Reg::UpdateMask<T>(n);
    Reg::MaskReg pregSinkTailN = Reg::UpdateMask<SINK_T>(n);

    Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregLseSum, FLT_ZERO, pregTailN);
    Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregLseMax, -FLT_MAX_NEW, pregTailN);

    for (i = 0; i < static_cast<uint16_t>(actualCombineLoopSize); ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregLseMaxTmp, (__ubuf__ float*&)lseMaxTmp + i * dealCount);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(vregLseMax, vregLseMax, vregLseMaxTmp, pregTailN);
    }
    Reg::StoreAlign<T, StoreDist::DIST_NORM_B32>(lseMaxReduce, vregLseMax, pregTailN);

    for (i = 0; i < static_cast<uint16_t>(actualCombineLoopSize); ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregLseMaxTmp, (__ubuf__ float*&)lseMaxTmp + i * dealCount);
        Reg::Sub<T, Reg::MaskMergeMode::ZEROING>(vregLseMaxTmp, vregLseMaxTmp, vregLseMax, pregTailN);
        Reg::Exp<T, Reg::MaskMergeMode::ZEROING>(vregLseMaxTmp, vregLseMaxTmp, pregTailN);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregLseSumTmp, (__ubuf__ float*&)lseSumTmp + i * dealCount);
        Reg::Mul<T, Reg::MaskMergeMode::ZEROING>(vregLseSumTmp, vregLseSumTmp, vregLseMaxTmp, pregTailN);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregLseSum, vregLseSum, vregLseSumTmp, pregTailN);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ float*&)lseSumTmp + i * dealCount, vregLseSumTmp,
                                                          pregTailN);
    }

    if constexpr (SINK_INJECT_STAGE == SinkInjectStage::AT_FD_EPILOGUE) {
        for (i = 0; i < static_cast<uint16_t>(learnableSinkFlag); ++i) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregLseSinkCast, (__ubuf__ float*&)lseSink);
            Reg::Sub<T, Reg::MaskMergeMode::ZEROING>(vregLseSinkCast, vregLseSinkCast, vregLseMax, pregTailN);
            Reg::Exp<T, Reg::MaskMergeMode::ZEROING>(vregLseSinkCast, vregLseSinkCast, pregTailN);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregLseSum, vregLseSum, vregLseSinkCast, pregTailN);
        }
    }

    for (i = 0; i < static_cast<uint16_t>(softmaxLseFlag); ++i) {
        Reg::RegTensor<float> vregMinValue;
        Reg::RegTensor<float> vregInfValue;
        Reg::MaskReg pregCompare;
        constexpr float infValue = 3e+99; // 3e+99 for float inf
        Reg::Duplicate<float, float>(vregInfValue, infValue);
        Reg::Duplicate<float, float>(vregMinValue, minCheckValue);

        Reg::Log<T, Reg::MaskMergeMode::ZEROING>(vregRes, vregLseSum, pregTailN);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregRes, vregRes, vregLseMax, pregTailN);
        // 如果 softmaxMax 等于负无穷，则将 lse 结果置为 inf
        Reg::Compare<float, CMPMODE::EQ>(pregCompare, vregLseMax, vregMinValue, pregTailN);
        Reg::Select<T>(vregRes, vregInfValue, vregRes, pregCompare);
        Reg::StoreAlign<T, StoreDist::DIST_NORM_B32>(lseOutUb, vregRes, pregTailN);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (i = 0; i < static_cast<uint16_t>(actualCombineLoopSize); ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregLseSumTmp, (__ubuf__ float*&)lseSumTmp + i * dealCount);
        Reg::Div<T, Reg::MaskMergeMode::ZEROING>(vregLseSumTmp, vregLseSumTmp, vregLseSum, pregTailN);
        Reg::StoreAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            (__ubuf__ float*&)lseUb, vregLseSumTmp, blockStride, repeatStride, pregTailN);
    }
}

template <typename T, typename SINK_T, SinkInjectStage SINK_INJECT_STAGE = SinkInjectStage::AT_FD_EPILOGUE>
__aicore__ inline void ComputeScaleValue_8_FD(const LocalTensor<SINK_T>& tmpSinkUb, const LocalTensor<T>& lseMaxUb,
                                              const LocalTensor<T>& lseSumUb, const LocalTensor<T>& lseResUb,
                                              const LocalTensor<T>& lseOutputUb, const LocalTensor<T>& lseMaxReduceUb,
                                              uint32_t dealRowCount, uint32_t actualCombineLoopSize,
                                              bool softmaxLseFlag, bool learnableSinkFlag,
                                              float minCheckValue = -FLT_MAX_NEW)
{
    uint32_t dealCount = dealRowCount * 8;
    uint16_t i = 0;

    __ubuf__ T* lseMax = (__ubuf__ T*)lseMaxUb.GetPhyAddr();
    __ubuf__ T* lseMaxTmp = lseMax;
    __ubuf__ T* lseSum = (__ubuf__ T*)lseSumUb.GetPhyAddr();
    __ubuf__ T* lseSumTmp = lseSum;
    __ubuf__ T* lseUb = (__ubuf__ T*)lseResUb.GetPhyAddr();
    __ubuf__ T* lseOutUb = (__ubuf__ T*)lseOutputUb.GetPhyAddr();
    __ubuf__ T* lseMaxReduce = (__ubuf__ T*)lseMaxReduceUb.GetPhyAddr();
    // lseSink在前面已经类型转换成T
    __ubuf__ T* lseSink = (__ubuf__ T*)tmpSinkUb.GetPhyAddr();
    uint16_t softmaxLseFlagUint = 0;
    uint16_t learnableSinkFlagUint = 0;
    if (softmaxLseFlag) {
        softmaxLseFlagUint = 1;
    }
    if (learnableSinkFlag) {
        learnableSinkFlagUint = 1;
    }
    ComputeScaleValue_8_VF_FD<T, SINK_T, SINK_INJECT_STAGE>(
        lseSink, lseMax, lseMaxTmp, lseSum, lseSumTmp, lseOutUb, lseUb, lseMaxReduce, dealCount, i, dealRowCount,
        actualCombineLoopSize, softmaxLseFlagUint, learnableSinkFlagUint, minCheckValue);
}

// gqa 非量化走这个模板函数，目前dealRowCount默认为8
// lseResUb为ScaleValue的计算结果UB
template <typename T, typename SINK_T, SinkInjectStage SINK_INJECT_STAGE = SinkInjectStage::AT_FD_EPILOGUE>
__aicore__ inline void ComputeScaleValue_VF_FD(const LocalTensor<SINK_T>& tmpSinkUb, const LocalTensor<T>& lseMaxUb,
                                               const LocalTensor<T>& lseSumUb, const LocalTensor<T>& lseResUb,
                                               const LocalTensor<T>& lseOutputUb, const LocalTensor<T>& lseMaxUbTmp,
                                               uint32_t dealRowCount, uint32_t actualCombineLoopSize,
                                               bool softmaxLseFlag, bool learnableSinkFlag,
                                               float minCheckValue = -FLT_MAX_NEW)
{
    ComputeScaleValue_8_FD<T, SINK_T, SINK_INJECT_STAGE>(tmpSinkUb, lseMaxUb, lseSumUb, lseResUb, lseOutputUb,
                                                         lseMaxUbTmp, dealRowCount, actualCombineLoopSize,
                                                         softmaxLseFlag, learnableSinkFlag, minCheckValue);
}

} // namespace FaVectorApi

#endif // MY_FLASH_DECODE_ARCH35_H
