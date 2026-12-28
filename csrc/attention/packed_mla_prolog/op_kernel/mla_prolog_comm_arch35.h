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
 * \file mla_prolog_comm_arch35.h
 * \brief
 */

#ifndef MLA_PROLOG_COMM_ARCH35_H
#define MLA_PROLOG_COMM_ARCH35_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

using namespace AscendC;

namespace PackedMlaProlog
{

template <typename T> __aicore__ inline T CeilDivT(T num1, T num2)
{
    if (num2 == 0) {
        return static_cast<T>(0);
    }
    return (num1 + num2 - 1) / num2;
}

template <typename T> __aicore__ inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

enum class ROPE_MODE : uint8_t {
    INTERLEAVE_HALF = static_cast<uint8_t>(0),
    HALF = static_cast<uint8_t>(1),
};

constexpr uint64_t BYTE_BLOCK = 32UL;
constexpr uint8_t ALIGN_BLOCK_SIZE = 32; // 32B对齐
constexpr uint32_t BLOCK_CUBE_SIZE = 16; // L1上m轴16对齐
constexpr uint32_t FP8_TWO = 2;          // L1上scale的存储方式为2个fp8类型存成1个bf16
constexpr uint32_t REPEAT_BLOCK_BYTE = 256;
constexpr uint32_t REPEAT_STRIDE_UP_BOUND = 256; // repeat stride 不能超过256
constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = ALIGN_BLOCK_SIZE / sizeof(float);
constexpr uint32_t FP16_BLOCK_ELEMENT_NUM = ALIGN_BLOCK_SIZE / sizeof(half);
constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
constexpr uint32_t MAX_UB_SIZE = 192 * 1024;      // 最大的UB大小
constexpr uint32_t DIM_HEAD_SIZE_QCQR = 192;      // 算力分组方案D + Dr = 192
constexpr uint32_t INT8_AFULLLOAD_MAX_MSIZE = 64; // 计算mmQcQr时，int8类型的A矩阵在msize小于等于64可以全载L1
constexpr uint32_t BF16_AFULLLOAD_MAX_MSIZE = 32; // 计算mmQcQr时，bf16类型的A矩阵在msize小于等于32可以全载L1
constexpr uint32_t ONE_BYTE_TYPE_SIZE = 1;        // 数据类型int8_t fp8大小为1字节
constexpr uint32_t FP8_E4M3_BLOCK_SIZE = 32;
constexpr uint32_t K_STEP_SIZE_32 = 32; // for move left or right
constexpr uint32_t SHIFTS_UNIT = 4;
constexpr uint32_t UNIT_SIZE = 512;
constexpr uint32_t ROUND_UP_UNIT = 15;       // for round up
constexpr uint32_t MAX_SYNC_FLAG_COUNT = 15; // 同一个flagId的计数器最多设置15次

constexpr int SYNC_MODE_ALL_CUBE = 0x0;
constexpr int SYNC_MODE_CUBE_VEC = 0x2;
constexpr int SYNC_MODE_ALL_VEC = 0x0;

constexpr int FINISH_MM_CQ = 0x6;
constexpr int FINISH_MM_CKVKR = 0x4;
constexpr int FINISH_MM_QCQR = 0x6;
constexpr int FINISH_MM_ALL = 0x7;

constexpr int FINISH_VEC_RMSNORM_CQ = 0x6;
constexpr int FINISH_VEC_CKVKR = 0x9;
constexpr int FINISH_VEC_ALL = 0x7;

constexpr int FINISH_MM_QCQR_SPLIT_N = 0XA;
constexpr int FINISH_MM_QCQR_SPLIT_BATCH = 0x3;
constexpr int FINISH_VEC_DEQUANT_QC_SPLIT_N = 0X7;
constexpr int FINISH_VEC_DEQUANT_QC_SPLIT_N_GAP = 0X1;
class NoneType
{};

using FP8E4M3 = fp8_e4m3fn_t;

using FP8E8M0 = fp8_e8m0_t;

// mte2 <> mte1
#define SCALE_EVENT EVENT_ID3
#define A_EVENT0 EVENT_ID4
#define A_EVENT1 EVENT_ID5
#define B_EVENT0 EVENT_ID6
#define B_EVENT1 EVENT_ID7

// m <> mte1
#define L0A_EVENT0 EVENT_ID3
#define L0A_EVENT1 EVENT_ID4
#define L0B_EVENT0 EVENT_ID5
#define L0B_EVENT1 EVENT_ID6

// fix <> m
#define L0C_EVENT0 EVENT_ID3
#define L0C_EVENT1 EVENT_ID4

constexpr uint32_t L1_A_SIZE = 128 * 1024; // 512 / 4
constexpr uint32_t L1_B_SIZE = 128 * 1024; // 512 / 4
constexpr uint32_t L0A_PP_SIZE = 32 * 1024;
constexpr uint32_t L0B_PP_SIZE = 32 * 1024;
constexpr uint32_t L0C_PP_SIZE = 64 * 1024;

// QKV-A consumes X, Q-B consumes the normalized activation of type W.
// BF16 Q-B keeps Qc and Qr interleaved. Quantized Q-B produces a separate BF16 Qc.
template <typename X, typename W> struct PackedProjection {
    static constexpr bool isMx = std::is_same<X, FP8E4M3>::value;
    static constexpr bool splitHead = !std::is_same<W, bfloat16_t>::value;
    static_assert((std::is_same<X, W>::value &&
                   (isMx || std::is_same<X, bfloat16_t>::value || std::is_same<X, int8_t>::value)) ||
                      (std::is_same<X, bfloat16_t>::value && std::is_same<W, int8_t>::value),
                  "Unsupported packed MLA projection types");
    template <typename T> using ProjectionOutput =
        typename std::conditional<std::is_same<T, int8_t>::value, int32_t,
                                  typename std::conditional<isMx, float, bfloat16_t>::type>::type;
    using mmInputType = X;
    using mmQcQrInputType = W;
    using mmQnInputType = bfloat16_t;
    using mmCqOutputType = ProjectionOutput<X>;
    using mmCkvKrOutputType = ProjectionOutput<X>;
    using mmQcQrOutputType = ProjectionOutput<W>;
    using mmQnOutputType = bfloat16_t;
    using rmsNormGammaType = bfloat16_t;
    using rmsNormComputType = float;
    using rmsNormCqOutputType = W;
    using rmsNormCkvOutputType = bfloat16_t;
    using ropeSinCosType = bfloat16_t;
    using ropeComputType = float;
    using ropeOutputType = bfloat16_t;
    using kvCacheType = bfloat16_t;
    using krCacheType = bfloat16_t;
    using dequantScaleType = typename std::conditional<isMx, FP8E8M0, float>::type;
    using dequantScaleQNormType = dequantScaleType;
    static constexpr bool enableRope = true;
};
struct MMParams {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t orgM;
    uint32_t orgN;
    uint32_t orgKa;
    uint32_t orgKb;
    uint32_t orgKc;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t stepK;
    uint32_t needSetOrgShape;
    uint32_t kL1StepSize;
    uint32_t kScale;
};

struct MMBufParams {
    uint32_t aL1BufIter = 0;
    uint32_t bL1BufIter = 0;
    TBuffAddr aL1BufAddr;
    TBuffAddr bL1BufAddr;
    uint32_t aL0BufIter = 0;
    uint32_t bL0BufIter = 0;
    uint32_t cL0BufIter = 0;
    TBuffAddr aL0BufAddr;
    TBuffAddr bL0BufAddr;
    TBuffAddr cL0BufAddr;
};

struct AicOffset {
    int64_t weightDqOffset = 0;
    int64_t weightUqQrOffset = 0;
    int64_t weightUqOffset = 0;
    int64_t weightQrOffset = 0;
    int64_t weightUkOffset = 0;
    int64_t weightDkvKrOffset = 0;
    int64_t dequantScaleWDqOffset = 0;
    int64_t dequantScaleWDkvKrOffset = 0;
    int64_t dequantScaleCqOffset = 0;
    int64_t dequantScaleWuqqrOffset = 0;
    int64_t cqResOffset = 0;
    int64_t rmsNormCqResOffset = 0;
    int64_t ckvKrResOffset = 0;
    int64_t qcQrResOffset = 0;
    int64_t qCResOffset = 0;
    int64_t qRResOffset = 0;
    int64_t qcOffset = 0;
    int64_t qnResOffset = 0;
};

struct AivOffset {
    int64_t curVecToken = 0;
    int64_t curBlockTokenOffset = 0;
    int64_t rmsNormCqOffset = 0;
    int64_t rmsNormCqResOffset = 0;
    int64_t rmsNormCkvOffset = 0;
    int64_t mmQnPreDequantOffset = 0;
    int64_t mmQnPreDequantResOffset = 0;
    int64_t ropeKrOffset = 0;
    int64_t ropeQrOffset = 0;
    int64_t ropeQrResOffset = 0;
    int64_t ropeQrSplitNOffset = 0;
    int64_t ropeQrResSplitNOffset = 0;
    int64_t qcScaleOffsetSplitN = 0;
};

struct UsedBlockParams {
    uint32_t blockStartIdx;
    uint32_t blockEndIdx;
};

struct CkvkrParams {
    int64_t tokenIndex;
    int64_t offset;
    int64_t curVecTokenIdx;
    int64_t rowsInCurBatch;
    int64_t cacheOffset;
    int64_t nextBatchOffset;
};

struct RopeQrSplitNParams {
    int64_t ropeQrOffset;
    int64_t ropeQrResOffset;
    uint32_t inputOffsetRope;
    uint32_t deqScaleOffset;
    uint32_t outputOffsetRope;
    int64_t ropeStride;
    uint32_t ropeDstStride;
    uint32_t deQuantScaleCqOffset;
    uint32_t sinCosOffset;
    uint32_t ropeCnt;
};

struct DequantQcQrSplitNParams {
    int64_t mmQnPreDequantOffset;
    int64_t mmQnPreDequantResOffset;
    uint32_t inputOffset;
    uint32_t outputOffset;
    uint32_t srcStride;
    uint32_t dstStride;
};

struct CastQcQrSplitNParams {
    int64_t mmQnPreCastOffset;
    int64_t mmQnPreCastResOffset;
    uint32_t inputOffset;
    uint32_t outputOffset;
    uint32_t srcStride;
    uint32_t dstStride;
};

template <uint8_t modeId, pipe_t pipe> __aicore__ inline void WaitAllCore(uint16_t flagId)
{
    CrossCoreSetFlag<modeId, pipe>(flagId);
    CrossCoreWaitFlag(flagId);
}

} // namespace PackedMlaProlog
#endif
