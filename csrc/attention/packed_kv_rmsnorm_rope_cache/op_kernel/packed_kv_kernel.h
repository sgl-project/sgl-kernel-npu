/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

// Full-load PA_BNSD path for DAV_3510. One cache row is [latent 512, RoPE 64].
#pragma once

#include "packed_kv_tiling.h"
#include "packed_kv_base.h"

namespace PackedKv {
class PackedKvKernel : public PackedKvBase {
public:
    __aicore__ inline PackedKvKernel(TPipe* pipe, const optiling::PackedKvTiling* tiling)
        : tilingData_(tiling), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR kv, GM_ADDR gamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR index,
                               GM_ADDR v_cache, GM_ADDR k_out, GM_ADDR v_out)
    {
        // 获取分块操作中的单个块的大小。判断是否是最后一块，是最后一块，则等于剩余元素的数量，否则等于固定的单核处理的行数
        int64_t currentBlockFactor = tilingData_->blockFactor;
        if (this->blockIdx == (this->useCoreNum - 1)) {
            currentBlockFactor =
                tilingData_->batchSize * tilingData_->seqLength - (this->useCoreNum - 1) * tilingData_->blockFactor;
        }
        this->epsilon = tilingData_->epsilon;
        this->ubFactor = tilingData_->ubFactor;
        copyOutVParams.blockCount = 1;
        copyOutVParams.blockLen = dKV * sizeof(T_KV);
        copyOutVParams.srcStride = 0;
        copyOutVParams.dstStride = 0;

        // ubLoop: 表示需要多少个子块来覆盖singleA大小的数据
        this->ubLoop = (currentBlockFactor + this->ubFactor - 1) / this->ubFactor;
        // ubLoop：最后一块
        this->ubTail = currentBlockFactor - (this->ubLoop - 1) * this->ubFactor;
        // init global memory
        this->kvGm.SetGlobalBuffer((__gm__ T_KV*)kv + this->blockIdx * tilingData_->blockFactor * dKV);
        this->gammaGm.SetGlobalBuffer((__gm__ T_KV*)gamma);
        this->cosGm.SetGlobalBuffer((__gm__ T_KV*)cos);
        this->sinGm.SetGlobalBuffer((__gm__ T_KV*)sin);
        this->indexGm.SetGlobalBuffer((__gm__ int64_t*)index);
        this->vCacheGm.SetGlobalBuffer((__gm__ T_KV*)v_cache);
        if (tilingData_->isOutputKv) {
            this->kOutGm.SetGlobalBuffer((__gm__ T_KV*)k_out + this->blockIdx * tilingData_->blockFactor * dk);
            this->vOutGm.SetGlobalBuffer((__gm__ T_KV*)v_out + this->blockIdx * tilingData_->blockFactor * dv);
        }

        // init pipe
        pipe_->InitBuffer(inQueueGamma, BUFFER_COUNT_SINGLE, dv * sizeof(T_KV));
        // The final RoPE vector load may extend beyond the last valid half-row.
        const uint32_t guard = VL_FP32 * sizeof(T_KV);
        pipe_->InitBuffer(inQueueCosSin, BUFFER_COUNT_DOUBLE,
                          this->ubFactor * COS_SIN_CHANNEL_COUNT * halfDk * sizeof(T_KV) + guard);
        pipe_->InitBuffer(inQueueX, BUFFER_COUNT_DOUBLE, this->ubFactor * dKV * sizeof(T_KV) + guard);
        pipe_->InitBuffer(outQueue, BUFFER_COUNT_DOUBLE, this->ubFactor * dKV * sizeof(T_KV));
        pipe_->InitBuffer(wsBuffer0, WORKSPACE_FLOAT_VECTOR_COUNT * VL_FP32 * sizeof(float));
        pipe_->InitBuffer(wsBuffer1, this->ubFactor * dv * sizeof(float));
    }

    __aicore__ inline void ScatterUpdateV(int64_t rows, int64_t startIdx)
    {
        DataCopyExtParams copyOutParams = copyOutVParams;
        eventIDSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        int64_t seqIndex = 0;
        int64_t gmOffset = 0;
        for (int64_t i = 0; i < rows; i++) {
            seqIndex = this->indexGm(startIdx + i);
            SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
            WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
            if (seqIndex >= 0 && seqIndex < tilingData_->cacheRowLimit) {
                gmOffset = seqIndex * dKV;
                DataCopyPad(this->vCacheGm[gmOffset], vOutLocal[i * dvAlign], copyOutParams);
            }
        }
    }

    __aicore__ inline void RopeBasicComputeVF(
        __ubuf__ T_KV* x, AscendC::Reg::RegTensor<float>& x_0, AscendC::Reg::RegTensor<float>& x_1,
        AscendC::Reg::RegTensor<float>& cos_0, AscendC::Reg::RegTensor<float>& cos_1,
        AscendC::Reg::RegTensor<float>& sin_0, AscendC::Reg::RegTensor<float>& sin_1, __ubuf__ T_KV* realCos,
        __ubuf__ T_KV* imgCos, __ubuf__ T_KV* realSin, __ubuf__ T_KV* imgSin, __ubuf__ float* ws, uint32_t xOffset,
        uint32_t cosSinOffset, uint16_t rowId, uint16_t colId, AscendC::Reg::MaskReg mask,
        AscendC::Reg::MaskReg maskAll)
    {
        // cast to float32
        LoadTensorForDtypeT<T_KV>(x, x_0, maskAll, colId * CONST_TWO * VL_FP32 + rowId * xOffset);
        LoadTensorForDtypeT<T_KV>(x, x_1, maskAll, (colId * CONST_TWO + CONST_ONE) * VL_FP32 + rowId * xOffset);
        StoreTensorForDtypeTOut<float>(ws, x_0, maskAll, 0);
        StoreTensorForDtypeTOut<float>(ws, x_1, maskAll, VL_FP32);
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        // get x
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_DINTLV_B32>(x_0, x_1, ((__ubuf__ float*)(ws)));
        LoadTensorForDtypeT(realCos, cos_0, mask, colId * VL_FP32 + rowId * cosSinOffset);
        LoadTensorForDtypeT(imgCos, cos_1, mask, colId * VL_FP32 + rowId * cosSinOffset);
        LoadTensorForDtypeT(realSin, sin_0, mask, colId * VL_FP32 + rowId * cosSinOffset);
        LoadTensorForDtypeT(imgSin, sin_1, mask, colId * VL_FP32 + rowId * cosSinOffset);
        AscendC::Reg::Mul(cos_0, x_0, cos_0, mask);
        AscendC::Reg::Mul(cos_1, x_1, cos_1, mask);
        AscendC::Reg::Muls(x_1, x_1, -1, mask);
        AscendC::Reg::Mul(sin_0, x_1, sin_0, mask);
        AscendC::Reg::Mul(sin_1, x_0, sin_1, mask);
        AscendC::Reg::Add(sin_0, cos_0, sin_0, mask);
        AscendC::Reg::Add(sin_1, cos_1, sin_1, mask);
    }

    __aicore__ inline void RopeVF(__ubuf__ T_KV* outFront, __ubuf__ T_KV* outBack, __ubuf__ T_KV* x,
                                  __ubuf__ T_KV* realCos, __ubuf__ T_KV* imgCos, __ubuf__ T_KV* realSin,
                                  __ubuf__ T_KV* imgSin, __ubuf__ float* ws, uint16_t row,
                                  uint32_t colCosSin, uint32_t xOffset, uint32_t cosSinOffset)
    {
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> x_0, x_1, cos_0, cos_1, sin_0, sin_1;
            AscendC::Reg::UnalignRegForStore UReg0;
            AscendC::Reg::UnalignRegForStore UReg1;
            AscendC::Reg::MaskReg mask;
            AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            for (uint16_t rowId = 0; rowId < row; rowId++) {
                uint32_t sreg = colCosSin;
                // 跨行地址重刷新
                __ubuf__ T_KV* out0 = outFront + rowId * xOffset;
                __ubuf__ T_KV* out1 = outBack + rowId * xOffset;
                // Only 32 real and 32 imaginary entries are live.
                mask = AscendC::Reg::UpdateMask<float>(sreg);
                RopeBasicComputeVF(x, x_0, x_1, cos_0, cos_1, sin_0, sin_1, realCos, imgCos, realSin, imgSin, ws,
                                   xOffset, cosSinOffset, rowId, 0, mask, maskAll);
                StoreUnAlignOneTensor<T_KV>(out0, sin_0, UReg0, mask, halfDk);
                StoreUnAlignOneTensor<T_KV>(out1, sin_1, UReg1, mask, halfDk);
                AscendC::Reg::StoreUnAlignPost(out0, UReg0, 0);
                AscendC::Reg::StoreUnAlignPost(out1, UReg1, 0);
            }
        }
    }

    __aicore__ inline void Process()
    {
        // CopyIn gamma
        LocalTensor<T_KV> gammaLocal = inQueueGamma.AllocTensor<T_KV>();
        CopyInLineAlign<T_KV>(gammaLocal, this->gammaGm, 1, dv, dv);
        inQueueGamma.EnQue(gammaLocal);
        gammaLocal = inQueueGamma.DeQue<T_KV>();
        // 行，有几行相当于ubA
        int64_t calcRow = this->ubFactor;
        for (int64_t loopIdx = 0; loopIdx < this->ubLoop; ++loopIdx) {
            if (loopIdx == this->ubLoop - 1) {
                calcRow = this->ubTail;
            }
            kvGlobalMemoryOffset = loopIdx * this->ubFactor * dKV;
            kOutGmOffset = loopIdx * this->ubFactor * dk;
            vOutGmOffset = loopIdx * this->ubFactor * dv;
            // 当前子块的偏移量
            int64_t startIdx = this->blockIdx * tilingData_->blockFactor + loopIdx * this->ubFactor;

            LocalTensor<T_KV> ropeLocal = inQueueX.AllocTensor<T_KV>();
            LocalTensor<T_KV> realCosLocal = inQueueCosSin.AllocTensor<T_KV>();
            LocalTensor<T_KV> imgCosLocal = realCosLocal[this->ubFactor * halfDk];
            LocalTensor<T_KV> realSinLocal = imgCosLocal[this->ubFactor * halfDk];
            LocalTensor<T_KV> imgSinLocal = realSinLocal[this->ubFactor * halfDk];
            CopyInLineAlign<T_KV>(ropeLocal, this->kvGm[kvGlobalMemoryOffset], calcRow, dKV, dKV);
            if (tilingData_->cosSinNeedBrc == 0) {
                freqGlobalMemoryOffset =
                    this->blockIdx * tilingData_->blockFactor * dk + loopIdx * this->ubFactor * dk;
                CopyInLineAlign<T_KV>(realCosLocal, this->cosGm[freqGlobalMemoryOffset], calcRow, dk,
                                      halfDk);
                CopyInLineAlign<T_KV>(imgCosLocal, this->cosGm[freqGlobalMemoryOffset + halfDk], calcRow,
                                      dk, halfDk);
                CopyInLineAlign<T_KV>(realSinLocal, this->sinGm[freqGlobalMemoryOffset], calcRow, dk,
                                      halfDk);
                CopyInLineAlign<T_KV>(imgSinLocal, this->sinGm[freqGlobalMemoryOffset + halfDk], calcRow,
                                      dk, halfDk);
            } else {
                int64_t batchId = 0;
                int64_t ubOffset = 0;
                for (int64_t i = 0; i < calcRow; i++) {
                    batchId = (startIdx + i) / tilingData_->seqLength;
                    freqGlobalMemoryOffset = batchId * dk;
                    ubOffset = i * halfDk;
                    CopyInLineAlign<T_KV>(realCosLocal[ubOffset], this->cosGm[freqGlobalMemoryOffset], 1,
                                          dk, halfDk);
                    CopyInLineAlign<T_KV>(imgCosLocal[ubOffset],
                                          this->cosGm[freqGlobalMemoryOffset + halfDk], 1, dk,
                                          halfDk);
                    CopyInLineAlign<T_KV>(realSinLocal[ubOffset], this->sinGm[freqGlobalMemoryOffset], 1,
                                          dk, halfDk);
                    CopyInLineAlign<T_KV>(imgSinLocal[ubOffset],
                                          this->sinGm[freqGlobalMemoryOffset + halfDk], 1, dk,
                                          halfDk);
                }
            }
            inQueueX.EnQue(ropeLocal);
            inQueueCosSin.EnQue(realCosLocal);
            ropeLocal = inQueueX.DeQue<T_KV>();
            realCosLocal = inQueueCosSin.DeQue<T_KV>();
            ProcessPackedRows(ropeLocal, realCosLocal, gammaLocal, calcRow, startIdx);
        }
        inQueueGamma.FreeTensor(gammaLocal);
    }

private:
    // Both VFs write directly to the same [rows, 512 + 64] allocation.
    __aicore__ inline void ProcessPackedRows(LocalTensor<T_KV>& kvLocal, LocalTensor<T_KV>& cosSinLocal,
                                             const LocalTensor<T_KV>& gammaLocal, int64_t rows, int64_t startIdx)
    {
        vOutLocal = outQueue.AllocTensor<T_KV>();
        auto* src = (__ubuf__ T_KV*)kvLocal.GetPhyAddr() + dv;
        auto* dst = (__ubuf__ T_KV*)vOutLocal.GetPhyAddr() + dv;
        auto* cosSin = (__ubuf__ T_KV*)cosSinLocal.GetPhyAddr();
        const int64_t channel = this->ubFactor * halfDk;
        auto* ws = (__ubuf__ float*)wsBuffer0.Get<float>().GetPhyAddr();
        RopeVF(dst, dst + halfDk, src, cosSin, cosSin + channel, cosSin + 2 * channel,
               cosSin + 3 * channel, ws, rows, halfDk, dKV, halfDk);
        this->RmsNormVF(vOutLocal, kvLocal, gammaLocal, wsBuffer1.Get<float>(), rows);
        inQueueCosSin.FreeTensor(cosSinLocal);
        inQueueX.FreeTensor(kvLocal);
        outQueue.EnQue(vOutLocal);
        vOutLocal = outQueue.DeQue<T_KV>();
        ScatterUpdateV(rows, startIdx);
        if (tilingData_->isOutputKv > 0) {
            // Prefill also consumes two dense tensors in token order. UB gaps are in 32-byte blocks.
            DataCopyExtParams copy = {};
            copy.blockCount = rows;
            copy.blockLen = dk * sizeof(T_KV);
            copy.srcStride = dv * sizeof(T_KV) / BLOCK_SIZE;
            DataCopyPad(this->kOutGm[kOutGmOffset], vOutLocal[dv], copy);
            copy.blockLen = dv * sizeof(T_KV);
            copy.srcStride = dk * sizeof(T_KV) / BLOCK_SIZE;
            DataCopyPad(this->vOutGm[vOutGmOffset], vOutLocal, copy);
        }
        outQueue.FreeTensor(vOutLocal);
    }

    const optiling::PackedKvTiling* tilingData_;
    TQue<QuePosition::VECIN, 1> inQueueX, inQueueGamma, inQueueCosSin;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<TPosition::VECCALC> wsBuffer0, wsBuffer1;
    TPipe* pipe_ = nullptr;

    LocalTensor<T_KV> vOutLocal;

    event_t eventIDSToMTE3;


    DataCopyExtParams copyOutVParams;

    int64_t kvGlobalMemoryOffset = 0;
    int64_t freqGlobalMemoryOffset = 0;
    int64_t kOutGmOffset = 0;
    int64_t vOutGmOffset = 0;
};
} // namespace PackedKv
