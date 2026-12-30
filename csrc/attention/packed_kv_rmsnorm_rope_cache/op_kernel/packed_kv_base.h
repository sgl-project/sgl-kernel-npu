/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

// BF16 specialization of ops-transformer kv_rms_norm_rope_cache, arch35.
#pragma once

#include "kernel_operator.h"

namespace PackedKv {
using namespace AscendC;
using T_KV = bfloat16_t;
constexpr uint32_t VL_FP32 = 64;
constexpr int64_t dKV = 576;
constexpr int64_t dk = 64;
constexpr int64_t halfDk = dk / 2;
constexpr int64_t dv = 512;
constexpr int64_t dvAlign = dKV; // UB row stride includes the RoPE field.
constexpr uint16_t dvLoopCount = dv / VL_FP32;

constexpr static AscendC::Reg::CastTrait CAST_B16_TO_B32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

constexpr static AscendC::Reg::CastTrait CAST_FP32_TO_FP16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

constexpr int64_t BLOCK_SIZE = 32;
// Constants for buffer counts to replace magic numbers
constexpr int32_t BUFFER_COUNT_SINGLE = 1;
constexpr int32_t BUFFER_COUNT_DOUBLE = 2;

// Constants for channel counts in buffer size calculations to replace magic numbers
constexpr int32_t COS_SIN_CHANNEL_COUNT = 4;        // Real/Imaginary for Cos/Sin
constexpr int32_t WORKSPACE_FLOAT_VECTOR_COUNT = 2; // Number of float vectors in workspace

constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;

class PackedKvBase {
public:
    __aicore__ inline PackedKvBase() {}

protected:
    /* global memory address */
    GlobalTensor<T_KV> kvGm;
    GlobalTensor<T_KV> gammaGm;
    GlobalTensor<T_KV> cosGm;
    GlobalTensor<T_KV> sinGm;
    GlobalTensor<int64_t> indexGm;
    GlobalTensor<T_KV> vCacheGm;
    GlobalTensor<T_KV> kOutGm, vOutGm;

    /* variable */
    float epsilon = 1e-5;
    float reciprocal = 1.0f / dv;

    /* ascendc variable */
    uint32_t blockIdx = GetBlockIdx();
    uint32_t useCoreNum = GetBlockNum();

    int64_t ubFactor = 1;
    int64_t ubLoop = 1;
    int64_t ubTail = 1;

protected:
    __aicore__ inline void RmsNormBasicComputeVF(const LocalTensor<T_KV>& xLocal, const LocalTensor<T_KV>& gammaLocal,
                                                 const LocalTensor<float>& wsLocal, int64_t aSize, int64_t& foldPoint,
                                                 int64_t& outerLoopDstStride);
    __aicore__ inline void RmsNormPostVF(const LocalTensor<T_KV>& dstTensor, const LocalTensor<T_KV>& xTensor,
                                         const LocalTensor<T_KV>& gammaLocal,
                                         const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                         const int64_t rSize, const int64_t stride);
    __aicore__ inline void RmsNormVF(const LocalTensor<T_KV>& outVLocal, const LocalTensor<T_KV>& xLocal,
                                     const LocalTensor<T_KV>& gammaLocal, const LocalTensor<float>& wsLocal,
                                     int64_t calcRow);
};

template <typename T>
__aicore__ inline void LoadTensorForDtypeT(__ubuf__ T* input, AscendC::Reg::RegTensor<float>& dst,
                                           AscendC::Reg::MaskReg& preg, uint32_t offset)
{
        AscendC::Reg::RegTensor<bfloat16_t> xBf16;
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
            xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, CAST_B16_TO_B32>(dst, xBf16, preg);
}

template <typename T>
__aicore__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                               AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, CAST_FP32_TO_FP16>(xFp16, src, preg);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

// store 非对齐的float32类型的src(寄存器)数据到output(ub)中
template <typename T>
__aicore__ inline void StoreUnAlignOneTensor(__ubuf__ T*& output, Reg::RegTensor<float>& src,
                                             Reg::UnalignRegForStore& uValue, Reg::MaskReg& preg,
                                             uint32_t postUpdateStride)
{
        Reg::RegTensor<bfloat16_t> xBf16;
        Reg::RegTensor<bfloat16_t> xBf16Pack;
        Cast<bfloat16_t, float, CAST_FP32_TO_FP16>(xBf16, src, preg);
        Pack((Reg::RegTensor<uint16_t>&)xBf16Pack, (Reg::RegTensor<uint32_t>&)xBf16);
        StoreUnAlign(output, xBf16Pack, uValue, postUpdateStride);
}

/*
gm->ub拷入
lineNum：拷入的行数
srcLineLength：原Gm中数据一行的长度
copyLineLength：从原Gm中实际需要拷入的长度
拷入完成后dstUb中的数据为lineNum*copyLineLengthPadAlign
*/
template <typename T>
__aicore__ inline void CopyInLineAlign(const LocalTensor<T>& dstUb, const GlobalTensor<T>& srcGm, int64_t lineNum,
                                       int64_t srcLineLength, int64_t copyLineLength)
{
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = lineNum;
    copyInParams.blockLen = copyLineLength * sizeof(T);
    copyInParams.srcStride = (srcLineLength - copyLineLength) * sizeof(T);
    copyInParams.dstStride = 0;
    DataCopyPad(dstUb, srcGm, copyInParams, padParams);
}

__aicore__ inline void PackedKvBase::RmsNormBasicComputeVF(
    const LocalTensor<T_KV>& xLocal, const LocalTensor<T_KV>& gammaLocal, const LocalTensor<float>& wsLocal,
    int64_t aSize, int64_t& foldPoint, int64_t& outerLoopDstStride)
{
    int64_t rSize = dv;
    int64_t stride = dvAlign;
    if (aSize <= 0 || rSize <= 0) {
        return;
    }

    // Eight slices of 64 BF16 inputs are folded into four FP32 partial sums.
    foldPoint = 4;
    uint16_t outerLoopTimes = aSize;
    uint16_t mainFoldLoopTimes = 4;
    uint32_t outerLoopStride = stride;
    uint32_t innerLoopStride = VL_FP32;
    outerLoopDstStride = BLOCK_SIZE / sizeof(float);

    int64_t foldSrcBOffset = foldPoint * VL_FP32;

    __ubuf__ float* dst = (__ubuf__ float*)wsLocal.GetPhyAddr();

    __ubuf__ T_KV* foldSrcX0A = (__ubuf__ T_KV*)xLocal.GetPhyAddr();
    __ubuf__ T_KV* foldSrcX0B = (__ubuf__ T_KV*)xLocal.GetPhyAddr() + foldSrcBOffset;

    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignRegForStore UReg;
        // 每一行循环一次
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            dst = (__ubuf__ float*)wsLocal.GetPhyAddr() + i * outerLoopDstStride;
            // 完全能折叠
            for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
                LoadTensorForDtypeT<T_KV>(foldSrcX0A, reg0, pFull, i * outerLoopStride + j * innerLoopStride);
                LoadTensorForDtypeT<T_KV>(foldSrcX0B, reg1, pFull, i * outerLoopStride + j * innerLoopStride);

                AscendC::Reg::RegTensor<float> reg2_1;
                AscendC::Reg::Mul(reg2, reg0, reg0, pFull);
                AscendC::Reg::Mul(reg2_1, reg1, reg1, pFull);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2, reg2, reg2_1, pFull);
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
            }
            AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    }
}

// 普通场景
__aicore__ inline void PackedKvBase::RmsNormPostVF(
    const LocalTensor<T_KV>& dstTensor, const LocalTensor<T_KV>& xTensor, const LocalTensor<T_KV>& gammaLocal,
    const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    if (aSize <= 0 || rSize <= 0) {
        return;
    }

    uint16_t loopTimes = aSize;
    uint16_t rLoopCount = dvLoopCount;
    uint32_t oriR = static_cast<uint32_t>(dv);
    uint32_t oriRAligned = static_cast<uint32_t>(dvAlign);

    if (rSize <= VL_FP32) {
        __ubuf__ T_KV* dst = (__ubuf__ T_KV*)dstTensor.GetPhyAddr();
        __ubuf__ T_KV* x = (__ubuf__ T_KV*)xTensor.GetPhyAddr();
        __ubuf__ T_KV* gamma = (__ubuf__ T_KV*)gammaLocal.GetPhyAddr();
        __ubuf__ float* sumTmp = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
        __VEC_SCOPE__
        {
            uint32_t count = static_cast<uint32_t>(rSize);
            AscendC::Reg::RegTensor<float> reg0, reg1, reg2, reg3, reg4, reg5, reg6, reg7, reg8;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::MaskReg maskOri;
            // 每行循环一次
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadAlign(reg0, (__ubuf__ float*)sumTmp + i * stride);
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pMask);
                // Calc: xSum = xSum * reciprocal
                // Calc: xSum = xSum + epsilon
                // Calc: xSum = sqrt(xSum)
                AscendC::Reg::Muls(reg2, reg1, reciprocal, pFull);
                AscendC::Reg::Adds(reg3, reg2, epsilon, pFull);
                AscendC::Reg::Sqrt(reg4, reg3, pFull);
                Duplicate(reg5, reg4, pFull);
                uint32_t sreg0 = oriR;
                for (uint16_t j = 0; j < rLoopCount; ++j) {
                    maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
                    uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
                    LoadTensorForDtypeT<T_KV>(x, reg1, maskOri, addrPtr);
                    AscendC::Reg::Div(reg6, reg1, reg5, maskOri);
                    // gramma只有一行，每次都是取一样的数值
                    LoadTensorForDtypeT<T_KV>(gamma, reg7, maskOri, j * VL_FP32);
                    AscendC::Reg::Mul(reg8, reg7, reg6, maskOri);
                    StoreTensorForDtypeTOut<T_KV>(dst, reg8, maskOri, addrPtr);
                }
            }
        }
    }
}
__aicore__ inline void PackedKvBase::RmsNormVF(
    const LocalTensor<T_KV>& outVLocal, const LocalTensor<T_KV>& xLocal, const LocalTensor<T_KV>& gammaLocal,
    const LocalTensor<float>& wsLocal, int64_t calcRow)
{
    uint16_t row = static_cast<uint16_t>(calcRow);
    uint32_t actualCol = static_cast<uint32_t>(dv);
    if (row <= 0 || actualCol <= 0) {
        return;
    }
    int64_t foldPoint = 0;
    int64_t outerLoopDstStride = 0;
    RmsNormBasicComputeVF(xLocal, gammaLocal, wsLocal, calcRow, foldPoint, outerLoopDstStride);
    RmsNormPostVF(outVLocal, xLocal, gammaLocal, wsLocal, row, foldPoint, outerLoopDstStride);
}

} // namespace PackedKv
