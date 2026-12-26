/**
 * Copyright (c) 2026 Duet contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Cube computation and device entry for the mixed ChunkKdaFwd path.
#ifndef CHUNK_KDA_MIXED_DEVICE_H
#define CHUNK_KDA_MIXED_DEVICE_H

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "chunk_kda_cube_mmad.h"
#include "chunk_kda_mixed_geometry.h"

namespace KdaMixedArch22 {
using namespace AscendC;

using KdaMixedGeometry::Chunk;
using KdaMixedGeometry::Dim;
using KdaMixedGeometry::ScoreBands;
using KdaMixedGeometry::ScoreModeWords;
using KdaMixedGeometry::ScoreRows;

template <HardEvent Event, event_t Id = EVENT_ID0>
__aicore__ inline void Sync()
{
    SetFlag<Event>(Id);
    WaitFlag<Event>(Id);
}

// Cube tiles and the mixed-kernel recurrence. All input-dtype snapshots
// are separate from the FP32 state maintained in UB by the Vector cores.
template <typename Input>
class MixedCube
{
public:
    static constexpr QuantMode_t OutputMode =
        std::is_same_v<Input, half> ? QuantMode_t::F322F16 : QuantMode_t::F322BF16;

    __aicore__ inline void Init()
    {
        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        state_ = l1.Alloc<TPosition::B1, Input>(Dim * Dim);
        residual_ = l1.Alloc<TPosition::B1, Input>(Chunk * Dim);
        query_ = l1.Alloc<TPosition::A1, Input>(Chunk * Dim);
        score_ = l1.Alloc<TPosition::A1, Input>(Chunk * Chunk);
        eye_ = l1.Alloc<TPosition::A1, Input>(Chunk * Chunk);
        endKeys_ = l1.Alloc<TPosition::A1, Input>(Chunk * Dim);
        evenW_ = l1.Alloc<TPosition::A1, Input>(Chunk * Dim);
        oddW_ = l1.Alloc<TPosition::A1, Input>(Chunk * Dim);
        left_ = l0a.Alloc<TPosition::A2, Input>(Dim * Dim);
        right_ = l0b.Alloc<TPosition::B2, Input>(Dim * Dim);
        projected_ = l0c.Alloc<TPosition::CO1, float>(Chunk * Dim);
        stateResult_ = l0c.Alloc<TPosition::CO1, float>(Dim * Dim);
        keyPlus_ = l1.Alloc<TPosition::A1, Input>(Chunk * Dim);
        keyMinus_ = l1.Alloc<TPosition::B1, Input>(Chunk * Dim);
        power_ = l1.Alloc<TPosition::A1, float>(Chunk * Chunk);
        inverse_ = l1.Alloc<TPosition::B1, float>(Chunk * Chunk);
        solveEye_ = l1.Alloc<TPosition::B1, float>(Chunk * Chunk);
        projectionInverse_ = l1.Alloc<TPosition::A1, Input>(Chunk * Chunk);
        AscendC::SetHF32Mode(false);
        projectionInput_ = l1.Alloc<TPosition::B1, Input>(Chunk * Dim);
        result_ = l0c.Alloc<TPosition::CO1, float>(Chunk * Chunk);
        accum_ = l0c.Alloc<TPosition::CO1, float>(Chunk * Chunk);
    }

    template <int Rows, typename ScoreInput>
    __aicore__ inline void Products(GlobalTensor<ScoreInput> q, GlobalTensor<ScoreInput> keyPlus,
                                    GlobalTensor<ScoreInput> kMinus, GlobalTensor<float> rawQk,
                                    GlobalTensor<float> rawM)
    {
        const auto qL1 = query_.template ReinterpretCast<ScoreInput>();
        const auto keyL1 = keyPlus_.template ReinterpretCast<ScoreInput>();
        const auto rightL1 = keyMinus_.template ReinterpretCast<ScoreInput>();
        const auto lhs = left_.template ReinterpretCast<ScoreInput>();
        const auto rhs = right_.template ReinterpretCast<ScoreInput>();
        LoadNd<Rows, Dim>(qL1, q);
        LoadNd<Rows, Dim>(keyL1, keyPlus);
        LoadNd<Chunk, Dim>(rightL1, kMinus);
        PipeBarrier<PIPE_ALL>();
        kda_ieee::QueueDot<Rows, Dim, Chunk, false, true>(qL1, rightL1, lhs, rhs, result_, true);
        PipeBarrier<PIPE_ALL>();
        Store<Rows, Chunk>(rawQk, result_, Chunk, QuantMode_t::NoQuant);
        kda_ieee::QueueDot<Rows, Dim, Chunk, false, true>(keyL1, rightL1, lhs, rhs, accum_, true);
        PipeBarrier<PIPE_ALL>();
        Store<Rows, Chunk>(rawM, accum_, Chunk, QuantMode_t::NoQuant);
        PipeBarrier<PIPE_ALL>();
    }

    // Solve the lower triangular system, emit BF16/FP16 Akk directly on full chunks,
    // and immediately project w = Akk @ bKey and u = Akk @ bValue.
    __aicore__ inline void Solve(GlobalTensor<float> power, GlobalTensor<float> inverse,
                                 GlobalTensor<Input> projectedInverse, GlobalTensor<Input> akkDst, bool directAkk,
                                 GlobalTensor<Input> bKey, GlobalTensor<Input> bValue, GlobalTensor<Input> w,
                                 GlobalTensor<Input> u)
    {
        LoadNd<Chunk, Chunk>(power_, power);
        LoadNd<Chunk, Chunk>(inverse_, inverse);
        PipeBarrier<PIPE_ALL>();
        SolveDot(inverse_, power_, result_, true);
        PipeBarrier<PIPE_ALL>();
        Store<Chunk, Chunk>(power, result_, Chunk, QuantMode_t::NoQuant);
        SolveDot(inverse_, solveEye_, accum_, true);
        PipeBarrier<PIPE_ALL>();
        LoadNd<Chunk, Chunk>(power_, power);
        PipeBarrier<PIPE_ALL>();

        for (int level = 0; level < 4; ++level) {
            SolveDot(power_, inverse_, accum_, false);
            PipeBarrier<PIPE_ALL>();
            if (level < 3) {
                Store<Chunk, Chunk>(inverse, accum_, Chunk, QuantMode_t::NoQuant);
                SolveDot(power_, power_, result_, true);
                PipeBarrier<PIPE_ALL>();
                Store<Chunk, Chunk>(power, result_, Chunk, QuantMode_t::NoQuant);
                LoadNd<Chunk, Chunk>(inverse_, inverse);
                PipeBarrier<PIPE_ALL>();
                LoadNd<Chunk, Chunk>(power_, power);
                PipeBarrier<PIPE_ALL>();
            }
        }
        // Store completed inverse directly to public Akk on full chunks (or projectedInverse on tail)
        // in Input dtype, and reload into L1 for W/U projection.
        const auto &akkTarget = directAkk ? akkDst : projectedInverse;
        Store<Chunk, Chunk>(akkTarget, accum_, Chunk, OutputMode);
        LoadNd<Chunk, Dim>(projectionInput_, bKey);
        LoadNd<Chunk, Dim>(query_, bValue);
        PipeBarrier<PIPE_ALL>();
        LoadNd<Chunk, Chunk>(projectionInverse_, akkTarget);
        PipeBarrier<PIPE_ALL>();
        Dot<Chunk, Chunk, Dim>(projectionInverse_, projectionInput_, projected_, true);
        Store<Chunk>(w, projected_, Dim, OutputMode);
        PipeBarrier<PIPE_ALL>();
        Dot<Chunk, Chunk, Dim>(projectionInverse_, query_, projected_, true);
        Store<Chunk>(u, projected_, Dim, OutputMode);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void BindSolveIdentity(const GlobalTensor<float> &identity)
    {
        LoadNd<Chunk, Chunk>(solveEye_, identity);
    }

    template <int VSlice, bool FusedOut>
    __aicore__ inline void SequenceVSlice(GlobalTensor<Input> q, GlobalTensor<Input> kEnd, GlobalTensor<Input> score,
                                          GlobalTensor<Input> w, GlobalTensor<Input> u, GlobalTensor<Input> snapshot,
                                          GlobalTensor<Input> error, GlobalTensor<float> correction,
                                          GlobalTensor<float> stateAttention, GlobalTensor<float> localAttention,
                                          GlobalTensor<Input> attn, int first, int stop, int head, int heads,
                                          int valueWidth, int vCol0, bool writeFinal)
    {
        if (first >= stop) {
            return;
        }
        const int validCols = valueWidth - vCol0 < VSlice ? valueWidth - vCol0 : VSlice;
        LoadNd<Chunk, Dim>(evenW_, w);
        PipeBarrier<PIPE_ALL>();
        int chunk = 0;
        for (int token = first; token < stop; token += Chunk, ++chunk) {
            const auto current = chunk % 2 == 0 ? evenW_ : oddW_;
            const auto next = chunk % 2 == 0 ? oddW_ : evenW_;
            const int64_t row = static_cast<int64_t>(chunk) * Chunk;
            const bool anotherChunk = token + Chunk < stop;
            CrossCoreWaitFlag<2, PIPE_MTE2>(9);
            LoadNd<Dim, VSlice>(state_, snapshot);
            LoadNdStrided<Chunk, VSlice>(residual_, u[row * Dim + vCol0], Dim);
            LoadNd<Chunk, Dim>(query_, q[row * Dim]);
            LoadNd<Chunk, Chunk>(score_, score[row * Chunk]);
            LoadNd<Chunk, Dim>(endKeys_, kEnd[row * Dim]);
            PipeBarrier<PIPE_ALL>();

            Dot<Chunk, Dim, VSlice>(current, state_, projected_, true);
            Dot<Chunk, Chunk, VSlice>(eye_, residual_, projected_, false);
            Store<Chunk, VSlice>(error, projected_, VSlice, OutputMode);
            PipeBarrier<PIPE_ALL>();
            LoadNd<Chunk, VSlice>(residual_, error);

            if (anotherChunk || writeFinal) {
                QueueDot<Dim, Chunk, VSlice, true, false>(endKeys_, residual_, stateResult_, true);
                PipeBarrier<PIPE_ALL>();
                Store<Dim, VSlice>(correction, stateResult_, VSlice, QuantMode_t::NoQuant);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(8);

            if constexpr (FusedOut) {
                // query_ is pre-scaled by scale in Vector Prepare/PrepareCentered.
                Dot<Chunk, Dim, VSlice>(query_, state_, projected_, true);
                Dot<Chunk, Chunk, VSlice>(score_, residual_, projected_, false);
                if (anotherChunk || token + Chunk == stop) {
                    const int64_t attnOffset = (static_cast<int64_t>(token) * heads + head) * valueWidth + vCol0;
                    StoreCols<Chunk>(attn[attnOffset], projected_, validCols, heads * valueWidth, OutputMode);
                } else {
                    Store<Chunk, VSlice>(stateAttention, projected_, VSlice, QuantMode_t::NoQuant);
                    CrossCoreSetFlag<2, PIPE_FIX>(11);
                }
            } else {
                Dot<Chunk, Dim, VSlice>(query_, state_, projected_, true);
                Store<Chunk, VSlice>(stateAttention, projected_, VSlice, QuantMode_t::NoQuant);
                // Store must consume the first L0C value before de novo accumulation.
                Sync<HardEvent::FIX_M>();
                Dot<Chunk, Chunk, VSlice>(score_, residual_, projected_, true);
                Store<Chunk, VSlice>(localAttention, projected_, VSlice, QuantMode_t::NoQuant);
                CrossCoreSetFlag<2, PIPE_FIX>(11);
            }

            if (anotherChunk) {
                LoadNd<Chunk, Dim>(next, w[(row + Chunk) * Dim]);
            } else {
                // The next task can reuse this core's events/scratch.
                CrossCoreWaitFlag<2, PIPE_MTE2>(9);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void BindIdentity(const GlobalTensor<Input> &identity)
    {
        LoadNd<Chunk, Chunk>(eye_, identity);
        PipeBarrier<PIPE_ALL>();
    }

private:
    template <int Rows, int Columns, typename T>
    __aicore__ inline void LoadNd(const LocalTensor<T> &dst, const GlobalTensor<T> &src)
    {
        DataCopy(dst, src, Nd2NzParams{1, Rows, Columns, 0, Columns, Rows, 1, 0});
    }

    template <int Rows, int Columns, typename T>
    __aicore__ inline void LoadNdStrided(const LocalTensor<T> &dst, const GlobalTensor<T> &src, int srcRowStride)
    {
        DataCopy(dst, src, Nd2NzParams{1, Rows, Columns, 0, static_cast<uint16_t>(srcRowStride), Rows, 1, 0});
    }

    __aicore__ inline void SolveDot(const LocalTensor<float> &a, const LocalTensor<float> &b,
                                    const LocalTensor<float> &c, bool initialize)
    {
        kda_ieee::QueueDot<Chunk, Chunk, Chunk>(a, b, left_.template ReinterpretCast<float>(),
                                                right_.template ReinterpretCast<float>(), c, initialize);
    }

    template <int M, int K, int N, bool TransposeA = false, bool TransposeB = false>
    __aicore__ inline void QueueDot(const LocalTensor<Input> &a, const LocalTensor<Input> &b,
                                    const LocalTensor<float> &c, bool initialize)
    {
        kda_ieee::QueueDot<M, K, N, TransposeA, TransposeB>(a, b, left_, right_, c, initialize);
    }

    template <int M, int K, int N>
    __aicore__ inline void Dot(const LocalTensor<Input> &a, const LocalTensor<Input> &b, const LocalTensor<float> &c,
                               bool initialize)
    {
        QueueDot<M, K, N>(a, b, c, initialize);
        PipeBarrier<PIPE_ALL>();
    }

    template <int Rows, typename Output>
    __aicore__ inline void StoreCols(const GlobalTensor<Output> &dst, const LocalTensor<float> &src, int columns,
                                     int stride, QuantMode_t mode)
    {
        FixpipeParamsV220 fixParams;
        fixParams.nSize = static_cast<uint16_t>(columns);
        fixParams.mSize = Rows;
        fixParams.srcStride = Rows;
        fixParams.dstStride = static_cast<uint32_t>(stride);
        fixParams.quantPre = mode;
        fixParams.reluEn = false;
        fixParams.unitFlag = 0;
        Fixpipe<Output, float, CFG_ROW_MAJOR>(dst, src, fixParams);
    }

    template <int Rows, int Columns = Dim, typename Output>
    __aicore__ inline void Store(const GlobalTensor<Output> &dst, const LocalTensor<float> &src, int stride,
                                 QuantMode_t mode)
    {
        StoreCols<Rows>(dst, src, Columns, stride, mode);
    }

    LocalTensor<Input> state_, residual_, query_, score_, eye_, endKeys_, evenW_, oddW_, left_, right_;
    LocalTensor<Input> keyPlus_, keyMinus_, projectionInverse_, projectionInput_;
    LocalTensor<float> power_, inverse_, solveEye_;
    LocalTensor<float> projected_, stateResult_, result_, accum_;
};

template <typename T>
__aicore__ inline GlobalTensor<T> Buffer(GM_ADDR pointer)
{
    GlobalTensor<T> buffer;
    buffer.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(pointer));
    return buffer;
}

#include "chunk_kda_mixed_vector.h"
#include "chunk_kda_mixed_schedule.h"

template <typename IO, bool Extended = false>
__aicore__ inline void RunMixedChunkKda(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gates, GM_ADDR beta, GM_ADDR cu,
                                        GM_ADDR initial, GM_ADDR aqk, GM_ADDR akk, GM_ADDR attn, GM_ADDR final,
                                        GM_ADDR scratch, MixedChunkKdaShape runtimeShape,
                                        MixedChunkKdaOutputs extra = {})
{
    const auto &shape = runtimeShape;
    InitSocState();
    MixedWorkspace<IO> workspace;
    workspace.Init(scratch, shape);
    workspace.g.attn = Buffer<IO>(attn);
    workspace.g.akk = Buffer<IO>(akk);
    const auto offsets = Buffer<int64_t>(cu);
    if (shape.compactGroups) {
        if ASCEND_IS_AIV {
            if (GetBlockIdx() == 0) {
                BuildChunkPrefix(shape, offsets, workspace.chunkPrefix, workspace.seqOrder);
            }
        }
        SyncAll<false>();
        // Guard against underestimated caller-provided total_chunks writing past
        // the allocated workspace / output_h buffers without adding a host D2H sync.
        if (workspace.chunkPrefix.GetValue(shape.sequences) > shape.outputChunks) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
    }
    if ASCEND_IS_AIC {
        RunMixedCube<IO, Extended>(workspace, offsets, shape);
    }
    if ASCEND_IS_AIV {
        workspace.g.q = Buffer<IO>(q);
        workspace.g.k = Buffer<IO>(k);
        workspace.g.v = Buffer<IO>(v);
        workspace.g.g = Buffer<float>(gates);
        if constexpr (Extended) {
            if (shape.bf16Beta) {
                workspace.g.betaBits = Buffer<uint16_t>(beta);
            }
        }
        workspace.g.beta = Buffer<float>(beta);
        workspace.g.initial = Buffer<float>(initial);
        workspace.g.final = Buffer<float>(final);
        workspace.g.aqk = Buffer<IO>(aqk);
        if constexpr (Extended) {
            workspace.g.outQG = Buffer<IO>(extra.qg);
            workspace.g.outKG = Buffer<IO>(extra.kg);
            workspace.g.outW = Buffer<IO>(extra.w);
            workspace.g.outU = Buffer<IO>(extra.u);
            workspace.g.outVNew = Buffer<IO>(extra.vNew);
            workspace.g.outH = Buffer<IO>(extra.h);
        }
        RunMixedVector<IO, Extended>(workspace, offsets, shape);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace KdaMixedArch22

#endif
