/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Provenance: adapted from sgl-kernel-npu csrc/causal_conv1d/op_kernel/causal_conv1d_fn_tasks.h.
// The original upstream source path/import revision is unknown; preserve the local computation.

#ifndef CUSTOM_CAUSAL_CONV1D_FN_TASKS_H
#define CUSTOM_CAUSAL_CONV1D_FN_TASKS_H

struct FnDirectBlockTask {
    bool valid = false;
    int32_t tokenTileId = 0;
    int32_t baseDimIdx = 0;
    int32_t tokenStart = 0;
    int32_t tokenEnd = 0;
    int32_t channelStart = 0;
    int32_t baseDimSize = 0;
};

__aicore__ inline FnDirectBlockTask ResolveFnDirectBlockTask(int32_t blockIdx, int32_t tokenBlockCnt,
                                                             int32_t tokenBlockSize, int32_t cuSeqlen,
                                                             int32_t baseDimCnt, int32_t baseDim, int32_t dim)
{
    FnDirectBlockTask task;
    if (blockIdx < 0 || tokenBlockCnt <= 0 || tokenBlockSize <= 0 || cuSeqlen <= 0 || baseDimCnt <= 0 || baseDim <= 0 ||
        dim <= 0) {
        return task;
    }

    const int64_t phase1Grid = static_cast<int64_t>(tokenBlockCnt) * baseDimCnt;
    if (phase1Grid <= 0 || static_cast<int64_t>(blockIdx) >= phase1Grid) {
        return task;
    }

    task.tokenTileId = blockIdx / baseDimCnt;
    task.baseDimIdx = blockIdx % baseDimCnt;
    task.channelStart = task.baseDimIdx * baseDim;
    if (task.channelStart >= dim) {
        return task;
    }

    task.baseDimSize = (task.channelStart + baseDim <= dim) ? baseDim : (dim - task.channelStart);
    task.tokenStart = task.tokenTileId * tokenBlockSize;
    if (task.tokenStart >= cuSeqlen) {
        return task;
    }

    const int32_t tokenEndRaw = task.tokenStart + tokenBlockSize;
    task.tokenEnd = (tokenEndRaw <= cuSeqlen) ? tokenEndRaw : cuSeqlen;
    if (task.baseDimSize <= 0 || task.tokenEnd <= task.tokenStart) {
        return {};
    }

    task.valid = true;
    return task;
}

__aicore__ inline bool IsFnInitStateSnapshotOwnerBlock(const FnDirectBlockTask &task)
{
    return task.valid && task.tokenTileId == 0;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline int32_t CAUSAL_CONV1D_CLASS::FindVarlenSeqByToken(int32_t tokenIdx) const
{
    int32_t left = 0;
    int32_t right = static_cast<int32_t>(tilingData_->batch);
    while (left < right) {
        const int32_t mid = left + ((right - left) >> 1);
        const int32_t endVal = static_cast<int32_t>(queryStartLocGm.GetValue(mid + 1));
        if (tokenIdx < endVal) {
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    return left;
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline bool CAUSAL_CONV1D_CLASS::ResolveExplicitTokenTileSeqRange(int32_t tokenTileId, int32_t &startSeq,
                                                                             int32_t &endSeq) const
{
    if (!HasExplicitFnTokenSeqRanges() || tokenTileId < 0 || tokenTileId >= tilingData_->explicitTokenSeqRangeCount) {
        return false;
    }
    startSeq = static_cast<int32_t>(tilingData_->tokenTileStartSeq[tokenTileId]);
    endSeq = static_cast<int32_t>(tilingData_->tokenTileEndSeq[tokenTileId]);
    return (startSeq >= 0) && (endSeq >= startSeq);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::InitRingSeqSplit(int32_t seq, int32_t cacheIdx, bool hasInit,
                                                             int32_t seqStart, int32_t tileStart, int32_t tileLen,
                                                             int32_t channelStart, int32_t baseDim, int32_t dim)
{
    const int32_t stateLen = tilingData_->stateLen;
    const int32_t width = static_cast<int32_t>(tilingData_->width);
    const int32_t historyCount = width - 1;
    const int32_t ringStart = MAX_WIDTH - width;
    const int32_t historyStartTok = tileStart - historyCount;
    LocalTensor<T> ring = inBuf.Get<T>();
    bool hasGmHistoryCopy = false;
    bool hasVectorInit = false;
    const int64_t stateBaseOffset = static_cast<int64_t>(cacheIdx) * stateLen * dim + channelStart;
    int64_t xHistoryOffset = static_cast<int64_t>(historyStartTok) * dim + channelStart;

    for (int32_t i = 0; i < ringStart; ++i) {
        Duplicate(ring[i * MAX_BLOCK_DIM], static_cast<T>(0), baseDim);
        hasVectorInit = true;
    }

    for (int32_t i = 0, srcTok = historyStartTok; i < historyCount; ++i, ++srcTok, xHistoryOffset += dim) {
        LocalTensor<T> histSlot = ring[(ringStart + i) * MAX_BLOCK_DIM];
        if (srcTok >= seqStart) {
            DataCopy(histSlot, xGm[xHistoryOffset], baseDim);
            hasGmHistoryCopy = true;
        } else if (hasInit) {
            const int32_t statePos = srcTok - seqStart + historyCount;
            const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(statePos) * dim;
            if (tilingData_->hasInitStateWorkspace != 0) {
                const int64_t snapshotOffset =
                    (static_cast<int64_t>(seq) * historyCount + statePos) * dim + channelStart;
                DataCopy(histSlot, initStateWorkspaceGm_[snapshotOffset], baseDim);
            } else {
                DataCopy(histSlot, convStatesGm[stateOffset], baseDim);
            }
            hasGmHistoryCopy = true;
        } else {
            Duplicate(histSlot, static_cast<T>(0), baseDim);
            hasVectorInit = true;
        }
    }

    if (hasGmHistoryCopy) {
        SetFlag<HardEvent::MTE2_V>(stateMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(stateMte2ToVEvent_);
    }
    if (hasVectorInit) {
        PipeBarrier<PIPE_V>();
    }

    if (tileLen > 0) {
        const int32_t slot0 = SlotCurr(0);
        const int64_t xOffset = static_cast<int64_t>(tileStart) * dim + channelStart;
        DataCopy(ring[slot0 * MAX_BLOCK_DIM], xGm[xOffset], baseDim);
        SetFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[slot0]);
    }

    if (tileLen > 1) {
        SetFlag<HardEvent::V_MTE2>(inputVToMte2Event_);
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::WriteBackStateFromGmOrTail(int32_t seq, int32_t cacheIdx, bool hasInit,
                                                                       int32_t seqStart, int32_t chunkStart,
                                                                       int32_t chunkLen, int32_t lastTileLen,
                                                                       LocalTensor<T> &inLast, LocalTensor<T> &inTmp,
                                                                       int32_t baseDim, int32_t dim)
{
    const int32_t stateLen = tilingData_->stateLen;
    constexpr int32_t kHistory = 3;
    const int64_t stateBaseOffset = static_cast<int64_t>(cacheIdx) * stateLen * dim;

    // Common case: the last DMA tile still holds at least 3 raw input rows in UB.
    // By the time the last tile's output DataCopy was issued on MTE3 (after V_MTE3),
    // both MTE2 (load into inLast) and V (read from inLast) have completed.
    if (lastTileLen >= kHistory) {
        const int32_t srcOff = (lastTileLen - kHistory) * baseDim;
        DataCopy(convStatesGm[stateBaseOffset], inLast[srcOff], kHistory * baseDim);
        return;
    }

    DrainTaskMte3();

    const int32_t chunkEnd = chunkStart + chunkLen;
    const int32_t historyStartTok = chunkEnd - kHistory;
    if (chunkLen >= kHistory) {
        const int64_t xOffset = static_cast<int64_t>(historyStartTok) * dim;
        DataCopy(inTmp, xGm[xOffset], kHistory * baseDim);
        SetFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        WaitFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        DataCopy(convStatesGm[stateBaseOffset], inTmp, kHistory * baseDim);
        return;
    }

    // Rare boundary case: chunkLen < 3 on a sequence tail chunk.
    bool hasMte2 = false;
    bool hasVec = false;
    for (int32_t i = 0; i < kHistory; ++i) {
        const int32_t srcTok = historyStartTok + i;
        LocalTensor<T> dstSlot = inTmp[i * baseDim];
        if (srcTok >= seqStart) {
            DataCopy(dstSlot, xGm[static_cast<int64_t>(srcTok) * dim], baseDim);
            hasMte2 = true;
        } else if (hasInit) {
            const int32_t statePos = srcTok - seqStart + kHistory;
            if (tilingData_->hasInitStateWorkspace != 0) {
                const int64_t snapshotOffset = (static_cast<int64_t>(seq) * kHistory + statePos) * dim;
                DataCopy(dstSlot, initStateWorkspaceGm_[snapshotOffset], baseDim);
            } else {
                const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(statePos) * dim;
                DataCopy(dstSlot, convStatesGm[stateOffset], baseDim);
            }
            hasMte2 = true;
        } else {
            Duplicate(dstSlot, static_cast<T>(0), baseDim);
            hasVec = true;
        }
    }
    if (hasMte2) {
        SetFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
        WaitFlag<HardEvent::MTE2_MTE3>(stateShiftMte2ToMte3Event_);
    }
    if (hasVec) {
        SetFlag<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(stateShiftVToMte3Event_);
    }
    DataCopy(convStatesGm[stateBaseOffset], inTmp, kHistory * baseDim);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessFnChunkBlockTiled(int32_t seq, int32_t cacheIdx, bool hasInit,
                                                                     int32_t seqStart, int32_t seqLen,
                                                                     int32_t chunkStart, int32_t chunkLen,
                                                                     int32_t channelStart, int32_t baseDim, int32_t dim)
{
    (void)channelStart;
    if (chunkLen <= 0) {
        return;
    }

    constexpr int32_t kWidth = 4;
    constexpr int32_t kHistory = 3;
    constexpr int32_t kSubT = 4;
    const int32_t tileTokens = blockTileTokens_;
    const int32_t stateLen = tilingData_->stateLen;
    const bool hasActivation = HasActivation();

    LocalTensor<T> inAll = inBuf.Get<T>();
    LocalTensor<T> inSlots[2] = {inAll, inAll[tileTokens * baseDim]};
    LocalTensor<T> outAll = outBuf.Get<T>();
    LocalTensor<T> outSlots[2] = {outAll, outAll[tileTokens * baseDim]};
    LocalTensor<float> calc = calcBuf.Get<float>();
    // Stagger base offsets by +256 B / +512 B to avoid UB bank conflicts when baseDim*4 is a multiple of 2048 B.
    LocalTensor<float> weightF = calc;
    LocalTensor<float> xF = calc[kWidth * baseDim + 64];
    LocalTensor<float> accF = calc[(kWidth + kHistory + kSubT) * baseDim + 128];
    // Place staging BF16/FP16 weights in accF (completely disjoint from weightF and xF).
    LocalTensor<T> weightT = accF.ReinterpretCast<T>();
    TEventID tileVToMte2[2] = {inputVToMte2Event_, inputVToMte2Event1_};

    // 1. Single contiguous load + cast of all 4 filter weights [4, baseDim].
    DataCopy(weightT, weightGm, kWidth * baseDim);
    SetFlag<HardEvent::MTE2_V>(weightBiasMte2ToVEvent_);
    WaitFlag<HardEvent::MTE2_V>(weightBiasMte2ToVEvent_);
    Cast(weightF, weightT, RoundMode::CAST_NONE, kWidth * baseDim);

    // 2. Load the 3 history rows into inSlots[0] (guaranteed >= 4 rows), cast once to xF[0..2].
    const int32_t historyStartTok = chunkStart - kHistory;
    bool hasGmHistoryCopy = false;
    bool hasZeroHistory = false;
    const int64_t stateBaseOffset = static_cast<int64_t>(cacheIdx) * stateLen * dim;
    if (historyStartTok >= seqStart) {
        // Fast contiguous burst for all interior token tiles.
        DataCopy(inSlots[0], xGm[static_cast<int64_t>(historyStartTok) * dim], kHistory * baseDim);
        hasGmHistoryCopy = true;
    } else {
        for (int32_t i = 0; i < kHistory; ++i) {
            const int32_t srcTok = historyStartTok + i;
            LocalTensor<T> histSlot = inSlots[0][i * baseDim];
            if (srcTok >= seqStart) {
                DataCopy(histSlot, xGm[static_cast<int64_t>(srcTok) * dim], baseDim);
                hasGmHistoryCopy = true;
            } else if (hasInit) {
                const int32_t statePos = srcTok - seqStart + kHistory;
                if (tilingData_->hasInitStateWorkspace != 0) {
                    const int64_t snapshotOffset = (static_cast<int64_t>(seq) * kHistory + statePos) * dim;
                    DataCopy(histSlot, initStateWorkspaceGm_[snapshotOffset], baseDim);
                } else {
                    const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(statePos) * dim;
                    DataCopy(histSlot, convStatesGm[stateOffset], baseDim);
                }
                hasGmHistoryCopy = true;
            } else {
                Duplicate(histSlot, static_cast<T>(0), baseDim);
                hasZeroHistory = true;
            }
        }
    }
    if (hasGmHistoryCopy) {
        SetFlag<HardEvent::MTE2_V>(stateMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(stateMte2ToVEvent_);
    }
    if (hasZeroHistory) {
        PipeBarrier<PIPE_V>();
    }
    Cast(xF, inSlots[0], RoundMode::CAST_NONE, kHistory * baseDim);
    PipeBarrier<PIPE_V>();

    // Ensure Vector finished reading history from inSlots[0] before tile 0 DMA overwrites it.
    SetFlag<HardEvent::V_MTE2>(tileVToMte2[0]);
    WaitFlag<HardEvent::V_MTE2>(tileVToMte2[0]);

    // 3. Double-buffered multi-token DMA + unrolled 4-tap Vector pipeline.
    const int32_t numTiles = (chunkLen + tileTokens - 1) / tileTokens;
    const int32_t firstTileLen = (chunkLen < tileTokens) ? chunkLen : tileTokens;
    DataCopy(inSlots[0], xGm[static_cast<int64_t>(chunkStart) * dim], firstTileLen * baseDim);
    SetFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[0]);

    int32_t lastTileLen = firstTileLen;
    int32_t lastP = 0;

    for (int32_t tileIdx = 0; tileIdx < numTiles; ++tileIdx) {
        const int32_t p = tileIdx & 1;
        const int32_t nextP = p ^ 1;
        const int32_t tileOffset = tileIdx * tileTokens;
        const int32_t remTokens = chunkLen - tileOffset;
        const int32_t curTileLen = (remTokens < tileTokens) ? remTokens : tileTokens;
        lastTileLen = curTileLen;
        lastP = p;

        WaitFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[p]);

        // Prefetch next tile into inSlots[nextP] immediately to overlap MTE2 with Vector.
        if (tileIdx + 1 < numTiles) {
            const int32_t nextOffset = tileOffset + tileTokens;
            const int32_t nextRem = chunkLen - nextOffset;
            const int32_t nextTileLen = (nextRem < tileTokens) ? nextRem : tileTokens;
            if (tileIdx >= 1) {
                WaitFlag<HardEvent::V_MTE2>(tileVToMte2[nextP]);
            }
            DataCopy(inSlots[nextP], xGm[static_cast<int64_t>(chunkStart + nextOffset) * dim], nextTileLen * baseDim);
            SetFlag<HardEvent::MTE2_V>(inputMte2ToVEvent_[nextP]);
        }

        if (tileIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[p]);
        }

        LocalTensor<T> inCur = inSlots[p];
        LocalTensor<T> outCur = outSlots[p];

        for (int32_t subOff = 0; subOff < curTileLen; subOff += kSubT) {
            const int32_t subRem = curTileLen - subOff;
            const int32_t sub = (subRem >= kSubT) ? kSubT : subRem;
            const bool hasNextSub = (subOff + sub < curTileLen) || (tileIdx + 1 < numTiles);
            const int32_t bufOff = subOff * baseDim;

            Cast(xF[kHistory * baseDim], inCur[bufOff], RoundMode::CAST_NONE, sub * baseDim);
            PipeBarrier<PIPE_V>();

            const BinaryRepeatParams binaryParams;
            SetMaskCount();
            SetVectorMask<float>(0, baseDim);
            if (sub == kSubT) {
                Mul<float, false>(accF[0], xF[0], weightF[0], MASK_PLACEHOLDER, 1, binaryParams);
                Mul<float, false>(accF[baseDim], xF[baseDim], weightF[0], MASK_PLACEHOLDER, 1, binaryParams);
                Mul<float, false>(accF[2 * baseDim], xF[2 * baseDim], weightF[0], MASK_PLACEHOLDER, 1, binaryParams);
                Mul<float, false>(accF[3 * baseDim], xF[3 * baseDim], weightF[0], MASK_PLACEHOLDER, 1, binaryParams);
                PipeBarrier<PIPE_V>();

                MulAddDst<float, float, false>(accF[0], xF[baseDim], weightF[baseDim], MASK_PLACEHOLDER, 1,
                                               binaryParams);
                MulAddDst<float, float, false>(accF[baseDim], xF[2 * baseDim], weightF[baseDim], MASK_PLACEHOLDER, 1,
                                               binaryParams);
                MulAddDst<float, float, false>(accF[2 * baseDim], xF[3 * baseDim], weightF[baseDim], MASK_PLACEHOLDER,
                                               1, binaryParams);
                MulAddDst<float, float, false>(accF[3 * baseDim], xF[4 * baseDim], weightF[baseDim], MASK_PLACEHOLDER,
                                               1, binaryParams);
                PipeBarrier<PIPE_V>();

                MulAddDst<float, float, false>(accF[0], xF[2 * baseDim], weightF[2 * baseDim], MASK_PLACEHOLDER, 1,
                                               binaryParams);
                MulAddDst<float, float, false>(accF[baseDim], xF[3 * baseDim], weightF[2 * baseDim], MASK_PLACEHOLDER,
                                               1, binaryParams);
                MulAddDst<float, float, false>(accF[2 * baseDim], xF[4 * baseDim], weightF[2 * baseDim],
                                               MASK_PLACEHOLDER, 1, binaryParams);
                MulAddDst<float, float, false>(accF[3 * baseDim], xF[5 * baseDim], weightF[2 * baseDim],
                                               MASK_PLACEHOLDER, 1, binaryParams);
                PipeBarrier<PIPE_V>();

                MulAddDst<float, float, false>(accF[0], xF[3 * baseDim], weightF[3 * baseDim], MASK_PLACEHOLDER, 1,
                                               binaryParams);
                MulAddDst<float, float, false>(accF[baseDim], xF[4 * baseDim], weightF[3 * baseDim], MASK_PLACEHOLDER,
                                               1, binaryParams);
                MulAddDst<float, float, false>(accF[2 * baseDim], xF[5 * baseDim], weightF[3 * baseDim],
                                               MASK_PLACEHOLDER, 1, binaryParams);
                MulAddDst<float, float, false>(accF[3 * baseDim], xF[6 * baseDim], weightF[3 * baseDim],
                                               MASK_PLACEHOLDER, 1, binaryParams);
                PipeBarrier<PIPE_V>();
            } else {
                for (int32_t k = 0; k < sub; ++k) {
                    Mul<float, false>(accF[k * baseDim], xF[k * baseDim], weightF[0], MASK_PLACEHOLDER, 1,
                                      binaryParams);
                }
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < sub; ++k) {
                    MulAddDst<float, float, false>(accF[k * baseDim], xF[(k + 1) * baseDim], weightF[baseDim],
                                                   MASK_PLACEHOLDER, 1, binaryParams);
                }
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < sub; ++k) {
                    MulAddDst<float, float, false>(accF[k * baseDim], xF[(k + 2) * baseDim], weightF[2 * baseDim],
                                                   MASK_PLACEHOLDER, 1, binaryParams);
                }
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < sub; ++k) {
                    MulAddDst<float, float, false>(accF[k * baseDim], xF[(k + 3) * baseDim], weightF[3 * baseDim],
                                                   MASK_PLACEHOLDER, 1, binaryParams);
                }
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            ResetMask();

            if (hasActivation) {
                // Silu on arch22 ends with PipeBarrier<PIPE_V>() internally.
                // xF[0..sub-1] are dead after Tap 3; xF[4..6] remain untouched.
                Silu(xF[0], accF[0], sub * baseDim);
                Cast(outCur[bufOff], xF[0], RoundMode::CAST_RINT, sub * baseDim);
                if (hasNextSub) {
                    PipeBarrier<PIPE_V>();
                    Adds(xF[0], xF[kSubT * baseDim], 0.0f, kHistory * baseDim);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                Cast(outCur[bufOff], accF[0], RoundMode::CAST_RINT, sub * baseDim);
                if (hasNextSub) {
                    PipeBarrier<PIPE_V>();
                    Adds(xF[0], xF[kSubT * baseDim], 0.0f, kHistory * baseDim);
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        if (tileIdx + 2 < numTiles) {
            SetFlag<HardEvent::V_MTE2>(tileVToMte2[p]);
        }

        SetFlag<HardEvent::V_MTE3>(outVToMte3Event_[p]);
        WaitFlag<HardEvent::V_MTE3>(outVToMte3Event_[p]);
        DataCopy(yGm[static_cast<int64_t>(chunkStart + tileOffset) * dim], outCur, curTileLen * baseDim);
        if (tileIdx + 2 < numTiles) {
            SetFlag<HardEvent::MTE3_V>(outMte3ToVEvent_[p]);
        }
    }

    if (chunkStart + chunkLen == seqStart + seqLen) {
        WriteBackStateFromGmOrTail(seq, cacheIdx, hasInit, seqStart, chunkStart, chunkLen, lastTileLen, inSlots[lastP],
                                   outSlots[0], baseDim, dim);
    }
    DrainTaskMte3();
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessFnChunk(int32_t seq, int32_t cacheIdx, bool hasInit,
                                                           int32_t seqStart, int32_t seqLen, int32_t chunkStart,
                                                           int32_t chunkLen, int32_t channelStart, int32_t baseDim,
                                                           int32_t dim)
{
    if (IsFnBlockTiledEnabled()) {
        ProcessFnChunkBlockTiled(seq, cacheIdx, hasInit, seqStart, seqLen, chunkStart, chunkLen, channelStart, baseDim,
                                 dim);
        return;
    }

    LoadWeightAndBias(channelStart, baseDim);
    InitRingSeqSplit(seq, cacheIdx, hasInit, seqStart, chunkStart, chunkLen, channelStart, baseDim, dim);

    RunSeq(chunkStart, chunkLen, channelStart, baseDim, dim);

    MaybeWriteBackSeqSplitTailChunk(chunkStart, chunkLen, seqStart, seqLen, cacheIdx, channelStart, baseDim, dim);
    DrainTaskMte3();
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::MaybeWriteBackSeqSplitTailChunk(int32_t chunkStart, int32_t chunkLen,
                                                                            int32_t seqStart, int32_t seqLen,
                                                                            int32_t cacheIdx, int32_t channelStart,
                                                                            int32_t baseDim, int32_t dim)
{
    if (chunkStart + chunkLen != seqStart + seqLen) {
        return;
    }

    DrainTaskMte3();
    WriteBackState(cacheIdx, chunkLen, channelStart, baseDim, dim);
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::PrefetchInitStatesToWorkspace(int32_t channelStart, int32_t baseDimSize)
{
    if (tilingData_->hasInitStateWorkspace == 0) {
        return;
    }

    const int32_t dim = tilingData_->dim;
    const int32_t historyCount = static_cast<int32_t>(tilingData_->width - 1);
    const int32_t batch = tilingData_->batch;
    const bool hasCacheIndices = (tilingData_->hasCacheIndices != 0);
    const bool hasInitialStateMode = (tilingData_->hasInitialStateMode != 0);
    LocalTensor<T> tmpBuf = inBuf.Get<T>()[0 * MAX_BLOCK_DIM];

    for (int32_t seq = 0; seq < batch; ++seq) {
        if (!ResolveSeqHasInit(seq, hasInitialStateMode)) {
            continue;
        }

        int32_t cacheIdx = 0;
        if (!ResolveSeqCacheIndex(seq, hasCacheIndices, cacheIdx)) {
            continue;
        }

        const int64_t stateBaseOffset = static_cast<int64_t>(cacheIdx) * tilingData_->stateLen * dim + channelStart;
        const int64_t snapshotBaseOffset = static_cast<int64_t>(seq) * historyCount * dim + channelStart;
        for (int32_t statePos = 0; statePos < historyCount; ++statePos) {
            const int64_t stateOffset = stateBaseOffset + static_cast<int64_t>(statePos) * dim;
            const int64_t snapshotOffset = snapshotBaseOffset + static_cast<int64_t>(statePos) * dim;
            DataCopy(tmpBuf, convStatesGm[stateOffset], baseDimSize);
            SetFlag<HardEvent::MTE2_MTE3>(initSnapshotMte2ToMte3Event_);
            WaitFlag<HardEvent::MTE2_MTE3>(initSnapshotMte2ToMte3Event_);
            DataCopy(initStateWorkspaceGm_[snapshotOffset], tmpBuf, baseDimSize);
            SetFlag<HardEvent::MTE3_MTE2>(initSnapshotMte3ToMte2Event_);
            WaitFlag<HardEvent::MTE3_MTE2>(initSnapshotMte3ToMte2Event_);
        }
    }
}

template <CAUSAL_CONV1D_TEMPLATE_ARGS>
__aicore__ inline void CAUSAL_CONV1D_CLASS::ProcessVarlenTokenTiled()
{
    const int32_t dim = tilingData_->dim;
    const int32_t batch = tilingData_->batch;
    const int32_t seqLen = tilingData_->seqLen;
    const int32_t cuSeqlen = tilingData_->cuSeqlen;
    const int32_t baseDim = static_cast<int32_t>(tilingData_->baseDim);
    const int32_t baseDimCnt = static_cast<int32_t>(tilingData_->baseDimCnt);
    const int32_t tokenBlockSize = static_cast<int32_t>(tilingData_->tokenBlockSize);
    const int32_t tokenBlockCnt = static_cast<int32_t>(tilingData_->tokenBlockCnt);
    const bool hasCacheIndices = (tilingData_->hasCacheIndices != 0);
    const bool hasInitialStateMode = (tilingData_->hasInitialStateMode != 0);
    const bool isVarlenMode = (tilingData_->inputMode == 0);

    const int32_t blockIdx = static_cast<int32_t>(GetBlockIdx());
    const auto blockTask =
        ResolveFnDirectBlockTask(blockIdx, tokenBlockCnt, tokenBlockSize, cuSeqlen, baseDimCnt, baseDim, dim);
    if (tilingData_->hasInitStateWorkspace != 0) {
        if (IsFnInitStateSnapshotOwnerBlock(blockTask)) {
            PrefetchInitStatesToWorkspace(blockTask.channelStart, blockTask.baseDimSize);
        }
        SyncAll();
    }
    if (!blockTask.valid) {
        return;
    }

    int32_t seq = 0;
    int32_t seqUpperBound = batch;
    if (isVarlenMode) {
        if (!ResolveExplicitTokenTileSeqRange(blockTask.tokenTileId, seq, seqUpperBound)) {
            seq = FindVarlenSeqByToken(blockTask.tokenStart);
        }
    } else {
        seq = (seqLen > 0) ? (blockTask.tokenStart / seqLen) : 0;
    }

    int32_t cursor = blockTask.tokenStart;
    while (cursor < blockTask.tokenEnd && seq < seqUpperBound) {
        int32_t seqStart = 0;
        int32_t curSeqLen = 0;
        if (!ResolveSeqTaskWindow(seq, tilingData_->inputMode, seqLen, seqStart, curSeqLen)) {
            ++seq;
            continue;
        }
        const int32_t curSeqEnd = seqStart + curSeqLen;
        if (cursor < seqStart) {
            cursor = seqStart;
        }
        if (cursor >= curSeqEnd) {
            ++seq;
            continue;
        }

        const int32_t tileEnd = (blockTask.tokenEnd <= curSeqEnd) ? blockTask.tokenEnd : curSeqEnd;
        const int32_t tileLen = tileEnd - cursor;
        if (tileLen <= 0) {
            ++seq;
            continue;
        }

        int32_t cacheIdx = 0;
        if (!ResolveSeqCacheIndex(seq, hasCacheIndices, cacheIdx)) {
            cursor = tileEnd;
            ++seq;
            continue;
        }

        const bool hasInit = ResolveSeqHasInit(seq, hasInitialStateMode);
        ProcessFnChunk(seq, cacheIdx, hasInit, seqStart, curSeqLen, cursor, tileLen, blockTask.channelStart,
                       blockTask.baseDimSize, dim);

        cursor = tileEnd;
        ++seq;
    }
}

#endif  // CUSTOM_CAUSAL_CONV1D_FN_TASKS_H
