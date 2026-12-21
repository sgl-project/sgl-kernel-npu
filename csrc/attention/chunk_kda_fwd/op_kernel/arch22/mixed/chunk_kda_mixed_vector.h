/**
 * Copyright (c) 2026 Duet contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Vector preparation and recurrent epilogues for the mixed device path.
#ifndef CHUNK_KDA_MIXED_VECTOR_H
#define CHUNK_KDA_MIXED_VECTOR_H

constexpr int Slab = 8;
constexpr int SlabElements = Slab * Dim;
constexpr int Square = Chunk * Chunk;
constexpr int BetaGroup = 8;

enum class MixedInputLayout : int {
    TND,
    NTD,
    BNSD,
    BSND,
};

__aicore__ inline bool IsDenseLayout(MixedInputLayout layout)
{
    return layout == MixedInputLayout::BNSD || layout == MixedInputLayout::BSND;
}

template <typename IO>
struct MixedVectorWorkspace {
    GlobalTensor<IO> q, k, v, aqk, akk, attn;
    GlobalTensor<IO> outQG, outKG, outW, outU, outVNew, outH;
    GlobalTensor<IO> qPlus, kPlus, bKey, kMinus, bValue, kEnd, state, a, identity;
    GlobalTensor<bfloat16_t> centeredQ, centeredK, centeredRight;
    GlobalTensor<uint16_t> betaBits;
    GlobalTensor<int32_t> centered;
    GlobalTensor<float> g, beta, initial, final, chunkBeta, rawQk, rawM, power, inverse, solveIdentity, decay;
};

template <typename IO, bool Extended>
class MixedVector
{
public:
    __aicore__ inline void Init(int keyWidth, int valueWidth, int tokens, int sequences, MixedInputLayout layout,
                                bool hasInitial, bool writeFinal, bool betaHeadMajor, bool precomputedGate,
                                bool bf16Beta, float scale)
    {
        keyWidth_ = keyWidth;
        valueWidth_ = valueWidth;
        dense_ = IsDenseLayout(layout);
        headMajor_ = layout == MixedInputLayout::NTD || layout == MixedInputLayout::BNSD;
        sequenceWidth_ = dense_ ? tokens / sequences : tokens;
        hasInitial_ = hasInitial;
        writeFinal_ = writeFinal;
        betaHeadMajor_ = betaHeadMajor || headMajor_;
        scale_ = scale;
        if constexpr (Extended) {
            precomputedGate_ = precomputedGate;
            bf16Beta_ = bf16Beta;
        } else {
            precomputedGate_ = precomputedGate;
            bf16Beta_ = bf16Beta;
        }
        LocalMemAllocator<Hardware::UB> ub;
        for (int slot = 0; slot < 2; ++slot) {
            qIn_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            kIn_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            vIn_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            gIn_[slot] = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
            qOut_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            kPlusOut_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            bkOut_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            kmOut_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
            bvOut_[slot] = ub.Alloc<TPosition::VECCALC, IO>(SlabElements);
        }
        prefix_ = ub.Alloc<TPosition::VECCALC, float>(Dim);
        scan_ = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
        negative_ = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
        betaSlab_ = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
        q32_ = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
        k32_ = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
        v32_ = ub.Alloc<TPosition::VECCALC, float>(SlabElements);
        km32_ = ub.Alloc<TPosition::VECCALC, float>(Chunk * Dim);
        diagonal_ = ub.Alloc<TPosition::VECCALC, half>(Dim * Dim);
        // Prefixes are only live during Prepare. The same storage is used
        // later by the inverse seed and recurrent Vector stages.
        logPrefix_ = diagonal_.ReinterpretCast<float>();
        betaRaw_ = ub.Alloc<TPosition::VECCALC, float>(Chunk * BetaGroup);
        betaMask_ = ub.Alloc<TPosition::VECCALC, float>(Chunk * BetaGroup);
        betaColumn_ = ub.Alloc<TPosition::VECCALC, float>(Chunk);
        tmp_ = ub.Alloc<TPosition::VECCALC, float>(Square);
        coeff_ = ub.Alloc<TPosition::VECCALC, half>(Square);
        publicTile_ = ub.Alloc<TPosition::VECCALC, IO>(Square);
        zero_ = ub.Alloc<TPosition::VECCALC, float>(8);
    }

    __aicore__ inline void Prepare(const MixedVectorWorkspace<IO> &g, int group, int head, int first, int stop,
                                   int heads, int queryHeads)
    {
        const int64_t row = static_cast<int64_t>(group) * Chunk;
        const bool full = first + Chunk <= stop;
        const int64_t betaOffset = BetaRow(first, head, heads);
        const bool contiguousBeta = !Bf16Beta() && betaHeadMajor_ && betaOffset % BetaGroup == 0;
        const bool groupedBeta = !Bf16Beta() && !betaHeadMajor_ && heads % BetaGroup == 0;
        const bool batchBeta = contiguousBeta || groupedBeta;
        Duplicate(prefix_, 0.0f, Dim);
        Duplicate(betaColumn_, 0.0f, Chunk);
        for (int slot = 0; slot < 2; ++slot) {
            if (keyWidth_ < Dim) {
                Duplicate(qIn_[slot], static_cast<IO>(0), SlabElements);
                Duplicate(kIn_[slot], static_cast<IO>(0), SlabElements);
                Duplicate(gIn_[slot], 0.0f, SlabElements);
            }
            if (valueWidth_ < Dim) {
                Duplicate(vIn_[slot], static_cast<IO>(0), SlabElements);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (full) {
            if (contiguousBeta) {
                DataCopy(betaColumn_, g.beta[betaOffset], Chunk);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            } else if (groupedBeta) {
                const int64_t index = static_cast<int64_t>(first) * heads + head / BetaGroup * BetaGroup;
                LoadRows(betaRaw_, g.beta[index], Chunk, BetaGroup, heads);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            LoadSlab(g, 0, first, head, heads, queryHeads);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (batchBeta) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (groupedBeta) {
                Duplicate(betaSlab_, 0.0f, BetaGroup);
                Sync<HardEvent::V_S>();
                betaSlab_.SetValue(head % BetaGroup, 1.0f);
                Sync<HardEvent::S_V>();
                Adds(betaMask_, betaSlab_, 0.0f, static_cast<uint64_t>(BetaGroup), Chunk, {1, 1, 1, 0});
                PipeBarrier<PIPE_V>();
                Mul(betaRaw_, betaRaw_, betaMask_, Chunk * BetaGroup);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(betaColumn_, betaRaw_, BetaGroup, Chunk, 1, 1, 1);
                PipeBarrier<PIPE_V>();
            }
            for (int pair = 0; pair < Chunk / (2 * Slab); ++pair) {
                const int even = pair * 2 * Slab;
                const int odd = even + Slab;
                const bool more = odd + Slab < Chunk;
                if (pair > 0) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                LoadSlab(g, 1, first + odd, head, heads, queryHeads);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (pair > 0) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                ComputeSlab<Slab>(g, 0, first + even, head, heads, even, batchBeta);
                if (more) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
                Sync<HardEvent::V_MTE3, EVENT_ID0>();
                StoreSlab(g, 0, row + even, Slab);
                if (more) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    LoadSlab(g, 0, first + even + 2 * Slab, head, heads, queryHeads);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (pair > 0) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }
                ComputeSlab<Slab>(g, 1, first + odd, head, heads, odd, batchBeta);
                if (more) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                Sync<HardEvent::V_MTE3, EVENT_ID1>();
                StoreSlab(g, 1, row + odd, Slab);
                if (more) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            const int valid = stop > first ? (stop - first < Chunk ? stop - first : Chunk) : 0;
            for (int i = 0; i < valid; ++i) {
                LoadSlab<1>(g, 0, first + i, head, heads, queryHeads);
                PipeBarrier<PIPE_ALL>();
                ComputeSlab<1>(g, 0, first + i, head, heads, i, false);
                PipeBarrier<PIPE_ALL>();
                StoreSlab(g, 0, row + i, 1);
                PipeBarrier<PIPE_ALL>();
            }
            if (valid < Chunk) {
                const int padRows = Chunk - valid;
                const int zeroSlabRows = padRows < Slab ? padRows : Slab;
                const int zeroSlabElems = zeroSlabRows * Dim;
                Duplicate(qOut_[0], static_cast<IO>(0), zeroSlabElems);
                Duplicate(kPlusOut_[0], static_cast<IO>(0), zeroSlabElems);
                Duplicate(bkOut_[0], static_cast<IO>(0), zeroSlabElems);
                Duplicate(kmOut_[0], static_cast<IO>(0), zeroSlabElems);
                Duplicate(bvOut_[0], static_cast<IO>(0), zeroSlabElems);
                Duplicate(km32_[valid * Dim], 0.0f, padRows * Dim);
                Duplicate(logPrefix_[valid * Dim], 0.0f, padRows * Dim);
                Sync<HardEvent::V_MTE3>();
                for (int i = valid; i < Chunk; i += Slab) {
                    const int rows = Chunk - i < Slab ? Chunk - i : Slab;
                    StoreSlab(g, 0, row + i, rows);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }

        DataCopy(g.chunkBeta[row], betaColumn_, Chunk);
        const bool centered = NeedsCenteredScore();
        // Centered scores still need the unmodified log prefixes. Otherwise
        // the already-dead prefix tile can hold the entire kg calculation.
        if (centered) {
            RepeatRow<Slab, Dim>(scan_, prefix_);
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < Chunk / Slab; ++i) {
                if (i % 2 == 0) {
                    StoreEndSlab<EVENT_ID0>(g.kEnd, row, i);
                } else {
                    StoreEndSlab<EVENT_ID1>(g.kEnd, row, i);
                }
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            StoreEndTile(g.kEnd[row * Dim]);
        }
        Exp(prefix_, prefix_, Dim);
        Sync<HardEvent::V_MTE3>();
        DataCopy(g.decay[static_cast<int64_t>(group) * Dim], prefix_, Dim);
        auto mode = betaMask_.ReinterpretCast<int32_t>();
        Duplicate(mode, static_cast<int32_t>(centered), ScoreModeWords);
        Sync<HardEvent::V_MTE3>();
        DataCopy(g.centered[static_cast<int64_t>(group) * ScoreModeWords], mode, ScoreModeWords);
        if (centered) {
            const int validRows = first + Chunk <= stop ? Chunk : stop - first;
            PrepareCentered(g, row, head, first, validRows, heads, queryHeads);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ExportGateProducts(const MixedVectorWorkspace<IO> &g, int group, int head, int start,
                                              int stop, int heads)
    {
        const int64_t source = static_cast<int64_t>(group) * Chunk * Dim;
        ExportRows(g.outQG, g.qPlus[source], head, start, stop, heads, keyWidth_);
        ExportRows(g.outKG, g.kEnd[source], head, start, stop, heads, keyWidth_);
    }

    __aicore__ inline void ExportProjection(const MixedVectorWorkspace<IO> &g, const GlobalTensor<IO> &w,
                                            const GlobalTensor<IO> &u, int head, int start, int stop, int heads)
    {
        // The recurrence adds an internally negated W contribution.
        ExportRows(g.outW, w, head, start, stop, heads, keyWidth_, true);
        ExportRows(g.outU, u, head, start, stop, heads, valueWidth_);
    }

    template <int VSlice>
    __aicore__ inline void ExportResidualSlice(const MixedVectorWorkspace<IO> &g, const GlobalTensor<IO> &errorSlice,
                                               int lane, int head, int start, int stop, int heads, int vCol0)
    {
        const int row = lane * (Chunk / 2);
        const int end = stop < start + Chunk ? stop : start + Chunk;
        const int laneEnd = start + row + Chunk / 2 < end ? start + row + Chunk / 2 : end;
        if (start + row >= laneEnd) {
            return;
        }
        const int validCols = valueWidth_ - vCol0 < VSlice ? valueWidth_ - vCol0 : VSlice;
        if (validCols <= 0) {
            return;
        }
        const int rows = laneEnd - (start + row);
        DataCopy(publicTile_, errorSlice[row * VSlice], rows * VSlice);
        Sync<HardEvent::MTE2_MTE3>();
        WriteTileRows(g.outVNew[HeadMajorRow(start + row, head, heads) * valueWidth_ + vCol0], publicTile_, rows,
                      validCols, VSlice, valueWidth_);
        PipeBarrier<PIPE_ALL>();
    }

    template <int VSlice>
    __aicore__ inline void ExportSnapshotSlice(const MixedVectorWorkspace<IO> &g, int owner, int vSplitIdx,
                                               int64_t chunkHead, int lane, int vCol0)
    {
        constexpr int Rows = Dim / 2;
        const int first = lane * Rows;
        const int remaining = keyWidth_ - first;
        const int rows = remaining < Rows ? remaining : Rows;
        const int validCols = valueWidth_ - vCol0 < VSlice ? valueWidth_ - vCol0 : VSlice;
        if (rows <= 0 || validCols <= 0) {
            return;
        }
        const auto tile = diagonal_.ReinterpretCast<IO>();
        const int64_t sliceBase =
            static_cast<int64_t>(owner) * Dim * Dim + static_cast<int64_t>(vSplitIdx) * Dim * VSlice;
        const int64_t source = sliceBase + static_cast<int64_t>(first) * VSlice;
        const int64_t target = (chunkHead * keyWidth_ + first) * valueWidth_ + vCol0;
        DataCopy(tile, g.state[source], rows * VSlice);
        Sync<HardEvent::MTE2_MTE3>();
        WriteTileRows(g.outH[target], tile, rows, validCols, VSlice, valueWidth_);
        PipeBarrier<PIPE_ALL>();
    }

    template <int VSlice>
    __aicore__ inline void InitialSlice(const MixedVectorWorkspace<IO> &g, int owner, int vSplitIdx, int vCol0)
    {
        constexpr int Rows = Dim / 2;
        constexpr int Area = Rows * VSlice;
        const int64_t sliceBase =
            static_cast<int64_t>(owner) * Dim * Dim + static_cast<int64_t>(vSplitIdx) * Dim * VSlice;
        const auto snapshot = diagonal_.ReinterpretCast<IO>();
        for (int lane = 0; lane < 2; ++lane) {
            ReadStateSlice<VSlice>(g, owner, lane * Rows, vCol0, km32_);
            Sync<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(snapshot, km32_, RoundMode::CAST_RINT, Area);
            Sync<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(g.state[sliceBase + static_cast<int64_t>(lane) * Area], snapshot, Area);
            PipeBarrier<PIPE_ALL>();
        }
    }

    template <int VSlice>
    __aicore__ inline void UpdateStateSlice(const MixedVectorWorkspace<IO> &g, const GlobalTensor<float> &correction,
                                            int owner, int vSplitIdx, int group, int lane, int vCol0, bool firstChunk,
                                            bool anotherChunk)
    {
        constexpr int Rows = Dim / 2;
        constexpr int FloatBlock = 8;
        constexpr int VectorLanes = 64;
        constexpr int Area = Rows * VSlice;
        const int64_t sliceBase =
            static_cast<int64_t>(owner) * Dim * Dim + static_cast<int64_t>(vSplitIdx) * Dim * VSlice;
        const auto gain = g.decay[static_cast<int64_t>(group) * Dim + lane * Rows];
        const auto delta = diagonal_.ReinterpretCast<float>();
        const auto rowGain = coeff_.ReinterpretCast<float>();

        if (firstChunk) {
            ReadStateSlice<VSlice>(g, owner, lane * Rows, vCol0, km32_);
        }
        if (anotherChunk || writeFinal_) {
            DataCopy(prefix_, gain, Rows);
            Sync<HardEvent::MTE2_V, EVENT_ID0>();
            Brcb(rowGain, prefix_, Rows / FloatBlock, {1, FloatBlock});
            PipeBarrier<PIPE_V>();
            constexpr uint64_t vecCols = VSlice < VectorLanes ? VSlice : VectorLanes;
            constexpr uint8_t stride = VSlice / FloatBlock;
            const BinaryRepeatParams strides{1, 1, 0, stride, stride, 1};
            for (int col = 0; col < VSlice; col += VectorLanes) {
                Mul(km32_[col], km32_[col], rowGain, vecCols, Rows, strides);
            }
        }

        CrossCoreWaitFlag<2, PIPE_MTE2>(8);
        if (!anotherChunk && !writeFinal_) {
            return;
        }
        DataCopy(delta, correction[static_cast<int64_t>(lane) * Area], Area);
        Sync<HardEvent::MTE2_V, EVENT_ID0>();
        PipeBarrier<PIPE_V>();
        Add(km32_, km32_, delta, Area);
        PipeBarrier<PIPE_V>();
        if (anotherChunk) {
            const auto snapshot = diagonal_.ReinterpretCast<IO>();
            Cast(snapshot, km32_, RoundMode::CAST_RINT, Area);
            Sync<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(g.state[sliceBase + static_cast<int64_t>(lane) * Area], snapshot, Area);
        } else if (writeFinal_) {
            Sync<HardEvent::V_MTE3, EVENT_ID0>();
            WriteStateSlice<VSlice>(g, owner, lane * Rows, vCol0, km32_);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyEmptyState(const MixedVectorWorkspace<IO> &g, int sh)
    {
        if (!writeFinal_) {
            return;
        }
        constexpr int Capacity = Dim * Dim / 2;
        if (!hasInitial_) {
            Duplicate(km32_, 0.0f, Capacity);
            Sync<HardEvent::V_MTE3, EVENT_ID0>();
        }
        const int elements = keyWidth_ * valueWidth_;
        const int64_t ownerOffset = static_cast<int64_t>(sh) * elements;
        for (int part = 0; part < elements; part += Capacity) {
            const int count = elements - part < Capacity ? elements - part : Capacity;
            if (hasInitial_) {
                DataCopy(km32_, g.initial[ownerOffset + part], count);
                Sync<HardEvent::MTE2_MTE3, EVENT_ID0>();
            }
            DataCopy(g.final[ownerOffset + part], km32_, count);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Templates()
    {
        static_assert(Chunk == 64);
        const auto identity = diagonal_.ReinterpretCast<float>();
        auto masks = km32_.ReinterpretCast<uint64_t>();
        Duplicate(identity, 0.0f, Square);
        Duplicate(zero_, 0.0f, 8);
        Sync<HardEvent::V_S>();
        for (int i = 0; i < Chunk; ++i) {
            identity.SetValue(i * Chunk + i, 1.0f);
            masks.SetValue(i, i + 1 == Chunk ? 0 : ~uint64_t{0} << (i + 1));
            masks.SetValue(Chunk + i, ~uint64_t{0} << i);
        }
        Sync<HardEvent::S_V>();
        Cast(coeff_.ReinterpretCast<IO>(), identity, RoundMode::CAST_RINT, Square);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PublishIdentity(const MixedVectorWorkspace<IO> &g, int block)
    {
        DataCopy(g.identity[block * Square], coeff_.ReinterpretCast<IO>(), Square);
        DataCopy(g.solveIdentity[block * Square], diagonal_.ReinterpretCast<float>(), Square);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Seed(const MixedVectorWorkspace<IO> &g, int group, int head, int start, int stop, int heads,
                                float scale)
    {
        const int64_t row = static_cast<int64_t>(group) * Square;
        const auto rawM = km32_[Square];
        const auto aqkMask = km32_.ReinterpretCast<uint8_t>();
        const auto akkMask = aqkMask[Chunk * sizeof(uint64_t)];
        constexpr uint8_t rowBlocks = Chunk / 8;
        const BinaryRepeatParams selectStrides{1, 0, 1, rowBlocks, 0, rowBlocks};
        DataCopy(tmp_, g.rawQk[row], Square);
        PipeBarrier<PIPE_ALL>();
        Select(tmp_, aqkMask, zero_, tmp_, SELMODE::VSEL_TENSOR_TENSOR_MODE, Chunk, Chunk, selectStrides);
        PipeBarrier<PIPE_V>();
        if constexpr (Extended) {
            Muls(tmp_, tmp_, scale, Square);
            PipeBarrier<PIPE_V>();
        } else {
            (void)scale;
        }
        ClampOutput(tmp_, Square);
        Cast(publicTile_, tmp_, RoundMode::CAST_RINT, Square);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g.a[row], publicTile_, Square);
        WriteCoefficients(g.aqk, head, start, stop, heads);
        DataCopy(rawM, g.rawM[row], Square);
        DataCopy(betaColumn_, g.chunkBeta[static_cast<int64_t>(group) * Chunk], Chunk);
        PipeBarrier<PIPE_ALL>();
        Muls(betaColumn_, betaColumn_, -1.0f, Chunk);
        PipeBarrier<PIPE_V>();
        Brcb(betaMask_, betaColumn_, Chunk / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Select(rawM, akkMask, zero_, rawM, SELMODE::VSEL_TENSOR_TENSOR_MODE, Chunk, Chunk, selectStrides);
        PipeBarrier<PIPE_V>();
        Mul(rawM, rawM, betaMask_, Chunk, Chunk, {1, 1, 0, rowBlocks, rowBlocks, 1});
        PipeBarrier<PIPE_ALL>();
        for (int d = 0; d < Chunk; d += 4) {
            const float m10 = rawM.GetValue((d + 1) * Chunk + d);
            const float m20 = rawM.GetValue((d + 2) * Chunk + d);
            const float m21 = rawM.GetValue((d + 2) * Chunk + d + 1);
            const float m30 = rawM.GetValue((d + 3) * Chunk + d);
            const float m31 = rawM.GetValue((d + 3) * Chunk + d + 1);
            const float m32 = rawM.GetValue((d + 3) * Chunk + d + 2);
            const float inv20 = m20 + m21 * m10;
            const auto seed = betaMask_[d / 4 * 6];
            seed.SetValue(0, m10);
            seed.SetValue(1, inv20);
            seed.SetValue(2, m21);
            seed.SetValue(3, m30 + m31 * m10 + m32 * inv20);
            seed.SetValue(4, m31 + m32 * m21);
            seed.SetValue(5, m32);
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j <= i; ++j) {
                    rawM.SetValue((d + i) * Chunk + d + j, 0.0f);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g.power[row], rawM, Square);
        Adds(tmp_, diagonal_.ReinterpretCast<float>(), 0.0f, Square);
        PipeBarrier<PIPE_ALL>();
        for (int d = 0; d < Chunk; d += 4) {
            const auto seed = betaMask_[d / 4 * 6];
            int index = 0;
            for (int i = 1; i < 4; ++i) {
                for (int j = 0; j < i; ++j) {
                    tmp_.SetValue((d + i) * Chunk + d + j, seed.GetValue(index++));
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g.inverse[row], tmp_, Square);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void AkkTailFromProjected(const GlobalTensor<IO> &projectedInverse,
                                                const GlobalTensor<IO> &akkOut, int group, int head, int start,
                                                int stop, int heads)
    {
        DataCopy(publicTile_, projectedInverse[static_cast<int64_t>(group) * Square], Square);
        Sync<HardEvent::MTE2_MTE3>();
        auto dst = akkOut[HeadMajorRow(start, head, heads) * Chunk];
        for (int i = 0; start + i < stop; ++i) {
            DataCopy(dst[i * Chunk], publicTile_[i * Chunk], Chunk);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // Tail-only path for !Extended: Cube wrote single fused (scale*qg@h + Aqk@v_new) FP32 tile.
    // Reads into tmp_ (never touches km32_!).
    template <int VSlice>
    __aicore__ inline void AttentionFusedTailSlice(const MixedVectorWorkspace<IO> &g,
                                                   const GlobalTensor<float> &fusedState, int start, int stop, int lane,
                                                   int head, int heads, int vCol0)
    {
        constexpr int Rows = Chunk / 2;
        const int token = start + lane * Rows;
        const int remaining = stop - token;
        const int rows = remaining < Rows ? remaining : Rows;
        const int validCols = valueWidth_ - vCol0 < VSlice ? valueWidth_ - vCol0 : VSlice;
        CrossCoreWaitFlag<2, PIPE_MTE2>(11);
        if (rows <= 0 || validCols <= 0) {
            return;
        }
        const int slot = lane * Rows * VSlice;
        const int elements = rows * VSlice;
        DataCopy(tmp_, fusedState[slot], elements);
        Sync<HardEvent::MTE2_V, EVENT_ID0>();
        ClampOutput(tmp_, elements);
        Cast(publicTile_, tmp_, RoundMode::CAST_RINT, elements);
        Sync<HardEvent::V_MTE3, EVENT_ID0>();
        const int64_t offset = (static_cast<int64_t>(token) * heads + head) * valueWidth_ + vCol0;
        WriteTileRows(g.attn[offset], publicTile_, rows, validCols, VSlice, heads * valueWidth_);
        PipeBarrier<PIPE_ALL>();
    }

    // Extended path: combines stateAttention (unscaled qg@h) and localAttention (Aqk@v_new).
    // Uses tmp_ + diagonal_ (never touches km32_!).
    template <int VSlice>
    __aicore__ inline void AttentionSplitSlice(const MixedVectorWorkspace<IO> &g, const GlobalTensor<float> &state,
                                               const GlobalTensor<float> &local, int start, int stop, int lane,
                                               int head, int heads, float scale, int vCol0)
    {
        constexpr int Rows = Chunk / 2;
        const int token = start + lane * Rows;
        const int remaining = stop - token;
        const int rows = remaining < Rows ? remaining : Rows;
        const int validCols = valueWidth_ - vCol0 < VSlice ? valueWidth_ - vCol0 : VSlice;
        CrossCoreWaitFlag<2, PIPE_MTE2>(11);
        if (rows <= 0 || validCols <= 0) {
            return;
        }
        const int slot = lane * Rows * VSlice;
        const auto stateTile = tmp_;
        const auto localTile = diagonal_.ReinterpretCast<float>();
        const int elements = rows * VSlice;
        DataCopy(stateTile, state[slot], elements);
        DataCopy(localTile, local[slot], elements);
        Sync<HardEvent::MTE2_V, EVENT_ID0>();
        Muls(stateTile, stateTile, scale, elements);
        PipeBarrier<PIPE_V>();
        Add(stateTile, stateTile, localTile, elements);
        PipeBarrier<PIPE_V>();
        ClampOutput(stateTile, elements);
        Cast(publicTile_, stateTile, RoundMode::CAST_RINT, elements);
        Sync<HardEvent::V_MTE3, EVENT_ID0>();
        const int64_t offset = (static_cast<int64_t>(token) * heads + head) * valueWidth_ + vCol0;
        WriteTileRows(g.attn[offset], publicTile_, rows, validCols, VSlice, heads * valueWidth_);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline int64_t HeadMajorRow(int token, int head, int heads) const
    {
        if (dense_) {
            const int batch = token / sequenceWidth_;
            return (static_cast<int64_t>(batch) * heads + head) * sequenceWidth_ + token % sequenceWidth_;
        }
        return static_cast<int64_t>(head) * sequenceWidth_ + token;
    }

private:
    __aicore__ inline bool PrecomputedGate() const
    {
        return precomputedGate_;
    }

    __aicore__ inline bool Bf16Beta() const
    {
        if constexpr (Extended) {
            return bf16Beta_;
        }
        return false;
    }

    __aicore__ inline static void ClampOutput(const LocalTensor<float> &values, int count)
    {
        if constexpr (std::is_same_v<IO, half>) {
            Mins(values, values, 65504.0f, count);
            PipeBarrier<PIPE_V>();
            Maxs(values, values, -65504.0f, count);
            PipeBarrier<PIPE_V>();
        }
    }

    template <typename T>
    __aicore__ inline void LoadRows(const LocalTensor<T> &dst, const GlobalTensor<T> &src, int rows, int width,
                                    int stride, int destinationGap = 0)
    {
        const DataCopyParams copy{static_cast<uint16_t>(rows), static_cast<uint16_t>(width * sizeof(T) / 32),
                                  static_cast<uint16_t>((stride - width) * sizeof(T) / 32),
                                  static_cast<uint16_t>(destinationGap * sizeof(T) / 32)};
        DataCopy(dst, src, copy);
    }

    __aicore__ inline void WriteTileRows(const GlobalTensor<IO> &out, LocalTensor<IO> tile, int rows, int width,
                                         int srcRowStride, int dstRowStride)
    {
        constexpr int perBlock = 32 / sizeof(IO);
        DataCopy(out, tile,
                 DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(width / perBlock),
                                static_cast<uint16_t>((srcRowStride - width) / perBlock),
                                static_cast<uint16_t>((dstRowStride - width) / perBlock)});
    }

    __aicore__ inline void WriteCompact(const GlobalTensor<IO> &out, LocalTensor<IO> tile, int rows, int width)
    {
        WriteTileRows(out, tile, rows, width, Dim, width);
    }

    __aicore__ inline void ExportRows(const GlobalTensor<IO> &dst, const GlobalTensor<IO> &src, int head, int start,
                                      int stop, int heads, int width, bool negate = false)
    {
        if (dst.GetPhyAddr() == nullptr) {
            return;
        }
        constexpr int Rows = Chunk / 2;
        const int end = stop < start + Chunk ? stop : start + Chunk;
        for (int token = start; token < end; token += Rows) {
            const int rows = end - token < Rows ? end - token : Rows;
            const int count = rows * Dim;
            DataCopy(publicTile_, src[(token - start) * Dim], count);
            if (negate) {
                Sync<HardEvent::MTE2_V>();
                Cast(tmp_, publicTile_, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Muls(tmp_, tmp_, -1.0f, count);
                PipeBarrier<PIPE_V>();
                Cast(publicTile_, tmp_, RoundMode::CAST_RINT, count);
                Sync<HardEvent::V_MTE3>();
            } else {
                Sync<HardEvent::MTE2_MTE3>();
            }
            WriteCompact(dst[HeadMajorRow(token, head, heads) * width], publicTile_, rows, width);
            PipeBarrier<PIPE_ALL>();
        }
    }

    template <int VSlice>
    __aicore__ inline void ReadStateSlice(const MixedVectorWorkspace<IO> &g, int owner, int first, int vCol0,
                                          LocalTensor<float> tile)
    {
        constexpr int Rows = Dim / 2;
        const int remaining = keyWidth_ - first;
        const int rows = remaining < Rows ? remaining : Rows;
        const int validCols = valueWidth_ - vCol0 < VSlice ? valueWidth_ - vCol0 : VSlice;
        if (!hasInitial_ || rows < Rows || validCols < VSlice) {
            Duplicate(tile, 0.0f, Rows * VSlice);
            Sync<HardEvent::V_MTE2, EVENT_ID0>();
        }
        if (hasInitial_ && rows > 0 && validCols > 0) {
            const int64_t offset = (static_cast<int64_t>(owner) * keyWidth_ + first) * valueWidth_ + vCol0;
            LoadRows(tile, g.initial[offset], rows, validCols, valueWidth_, VSlice - validCols);
        }
    }

    template <int VSlice>
    __aicore__ inline void WriteStateSlice(const MixedVectorWorkspace<IO> &g, int owner, int first, int vCol0,
                                           LocalTensor<float> tile)
    {
        constexpr int Rows = Dim / 2;
        const int remaining = keyWidth_ - first;
        const int rows = remaining < Rows ? remaining : Rows;
        const int validCols = valueWidth_ - vCol0 < VSlice ? valueWidth_ - vCol0 : VSlice;
        if (rows > 0 && validCols > 0) {
            const int64_t offset = (static_cast<int64_t>(owner) * keyWidth_ + first) * valueWidth_ + vCol0;
            const DataCopyParams copy{static_cast<uint16_t>(rows), static_cast<uint16_t>(validCols / 8),
                                      static_cast<uint16_t>((VSlice - validCols) / 8),
                                      static_cast<uint16_t>((valueWidth_ - validCols) / 8)};
            DataCopy(g.final[offset], tile, copy);
        }
    }

    __aicore__ inline int64_t InputRow(int token, int head, int heads) const
    {
        return headMajor_ ? HeadMajorRow(token, head, heads) : static_cast<int64_t>(token) * heads + head;
    }

    __aicore__ inline int64_t BetaRow(int token, int head, int heads) const
    {
        return betaHeadMajor_ ? HeadMajorRow(token, head, heads) : static_cast<int64_t>(token) * heads + head;
    }

    template <int Rows = Slab>
    __aicore__ inline void LoadSlab(const MixedVectorWorkspace<IO> &g, int slot, int token, int head, int heads,
                                    int queryHeads)
    {
        const int queryHead = heads == queryHeads ? head : head / (heads / queryHeads);
        const int64_t queryOffset = InputRow(token, queryHead, queryHeads) * keyWidth_;
        const int64_t valueRow = InputRow(token, head, heads);
        const int queryStride = (headMajor_ ? 1 : queryHeads) * keyWidth_;
        const int gateStride = (headMajor_ ? 1 : heads) * keyWidth_;
        const int valueStride = (headMajor_ ? 1 : heads) * valueWidth_;
        LoadRows(qIn_[slot], g.q[queryOffset], Rows, keyWidth_, queryStride, Dim - keyWidth_);
        LoadRows(kIn_[slot], g.k[queryOffset], Rows, keyWidth_, queryStride, Dim - keyWidth_);
        LoadRows(vIn_[slot], g.v[valueRow * valueWidth_], Rows, valueWidth_, valueStride, Dim - valueWidth_);
        if (PrecomputedGate()) {
            const int64_t gateRow = HeadMajorRow(token, head, heads);
            LoadRows(gIn_[slot], g.g[gateRow * keyWidth_], Rows, keyWidth_, keyWidth_, Dim - keyWidth_);
        } else {
            LoadRows(gIn_[slot], g.g[valueRow * keyWidth_], Rows, keyWidth_, gateStride, Dim - keyWidth_);
        }
    }

    template <int Rows, int Width>
    __aicore__ inline void RepeatRow(LocalTensor<float> dst, LocalTensor<float> src)
    {
        constexpr int elementsPerBlock = 32 / sizeof(float);
        for (int offset = 0; offset < Width; offset += 64) {
            Muls(dst[offset], src[offset], 1.0f, static_cast<uint64_t>(64), Rows, {1, 1, Width / elementsPerBlock, 0});
        }
    }

    template <int Width>
    __aicore__ inline void RepeatColumn(LocalTensor<float> dst, LocalTensor<float> src)
    {
        constexpr int elementsPerBlock = 32 / sizeof(float);
        auto broadcast = coeff_.ReinterpretCast<float>();
        Brcb(broadcast, src, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        for (int offset = 0; offset < Width; offset += 64) {
            Muls(dst[offset], broadcast, 1.0f, static_cast<uint64_t>(64), Slab, {1, 0, Width / elementsPerBlock, 1});
        }
        PipeBarrier<PIPE_V>();
    }

    template <int Shift>
    __aicore__ inline void Scan(LocalTensor<float> dst, LocalTensor<float> src)
    {
        Muls(dst, src, 1.0f, Shift * Dim);
        Add(dst[Shift * Dim], src[Shift * Dim], src, SlabElements - Shift * Dim);
        PipeBarrier<PIPE_V>();
    }

    template <int Rows>
    __aicore__ inline void ComputeSlab(const MixedVectorWorkspace<IO> &g, int slot, int token, int head, int heads,
                                       int row, bool batchBeta)
    {
        constexpr int count = Rows * Dim;
        Cast(q32_, qIn_[slot], RoundMode::CAST_NONE, count);
        Cast(k32_, kIn_[slot], RoundMode::CAST_NONE, count);
        Cast(v32_, vIn_[slot], RoundMode::CAST_NONE, count);
        if (PrecomputedGate()) {
            // The shared gate stage writes FP32 chunk-local log2 prefixes.
            Muls(scan_, gIn_[slot], 0.6931471805599453f, count);
            PipeBarrier<PIPE_V>();
        } else {
            Add(gIn_[slot], gIn_[slot], prefix_, Dim);
            PipeBarrier<PIPE_V>();
            if constexpr (Rows == Slab) {
                Scan<1>(scan_, gIn_[slot]);
                Scan<2>(negative_, scan_);
                Scan<4>(scan_, negative_);
            } else {
                Muls(scan_, gIn_[slot], 1.0f, Dim);
                PipeBarrier<PIPE_V>();
            }
        }
        Muls(prefix_, scan_[(Rows - 1) * Dim], 1.0f, Dim);
        Muls(logPrefix_[row * Dim], scan_, 1.0f, count);
        Muls(negative_, scan_, -1.0f, count);
        if (batchBeta) {
            RepeatColumn<Dim>(betaSlab_, betaColumn_[row]);
        } else {
            for (int r = 0; r < Rows; ++r) {
                const int64_t index = BetaRow(token + r, head, heads);
                const float b = Bf16Beta()
                                    ? __builtin_bit_cast(float, static_cast<uint32_t>(g.betaBits.GetValue(index)) << 16)
                                    : g.beta.GetValue(index);
                betaColumn_.SetValue(row + r, b);
                Duplicate(betaSlab_[r * Dim], b, Dim);
            }
        }
        PipeBarrier<PIPE_V>();
        Exp(scan_, scan_, count);
        Exp(negative_, negative_, count);
        PipeBarrier<PIPE_V>();
        Muls(km32_[row * Dim], k32_, 1.0f, count);
        Mul(q32_, q32_, scan_, count);
        if constexpr (!Extended) {
            PipeBarrier<PIPE_V>();
            Muls(q32_, q32_, scale_, count);
        }
        Mul(v32_, v32_, betaSlab_, count);
        Mul(negative_, k32_, negative_, count);
        Mul(scan_, k32_, scan_, count);
        Muls(betaSlab_, betaSlab_, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Cast(kPlusOut_[slot], scan_, RoundMode::CAST_RINT, count);
        Mul(scan_, scan_, betaSlab_, count);
        Cast(bvOut_[slot], v32_, RoundMode::CAST_RINT, count);
        Cast(kmOut_[slot], negative_, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(qOut_[slot], q32_, RoundMode::CAST_RINT, count);
        Cast(bkOut_[slot], scan_, RoundMode::CAST_RINT, count);
    }

    __aicore__ inline void StoreSlab(const MixedVectorWorkspace<IO> &g, int slot, int64_t row, int rows)
    {
        DataCopy(g.qPlus[row * Dim], qOut_[slot], rows * Dim);
        DataCopy(g.kPlus[row * Dim], kPlusOut_[slot], rows * Dim);
        DataCopy(g.bKey[row * Dim], bkOut_[slot], rows * Dim);
        DataCopy(g.kMinus[row * Dim], kmOut_[slot], rows * Dim);
        DataCopy(g.bValue[row * Dim], bvOut_[slot], rows * Dim);
    }

    template <event_t Id>
    __aicore__ inline void StoreEndSlab(GlobalTensor<IO> end, int64_t row, int slab)
    {
        constexpr int slabs = Chunk / Slab;
        const int slot = slab % 2;
        if (slab >= 2) {
            WaitFlag<HardEvent::MTE3_V>(Id);
        }
        EndKey(qOut_[slot], scan_, slab * Slab, Slab);
        Sync<HardEvent::V_MTE3, Id>();
        DataCopy(end[(row + slab * Slab) * Dim], qOut_[slot], SlabElements);
        if (slab + 2 < slabs) {
            SetFlag<HardEvent::MTE3_V>(Id);
        }
    }

    __aicore__ inline bool NeedsCenteredScore()
    {
        constexpr int VectorLanes = 64;
        constexpr int Repeats = Chunk * Dim / VectorLanes;
        static_assert(Repeats == 2 * VectorLanes);
        const auto low = tmp_[Repeats];
        WholeReduceMax(tmp_, logPrefix_, VectorLanes, Repeats, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(low, logPrefix_, VectorLanes, Repeats, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(tmp_, tmp_, tmp_[VectorLanes], VectorLanes);
        Min(low, low, low[VectorLanes], VectorLanes);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(negative_, tmp_, VectorLanes, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(negative_[8], low, VectorLanes, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        Sync<HardEvent::V_S>();
        constexpr float limit = std::is_same_v<IO, half> ? 8.0f : 64.0f;
        return negative_.GetValue(0) > limit || negative_.GetValue(8) < -limit;
    }

    __aicore__ inline void StoreEndTile(GlobalTensor<IO> out)
    {
        constexpr uint8_t rowBlocks = Dim * sizeof(float) / 32;
        const BinaryRepeatParams broadcast{1, 1, 1, rowBlocks, 0, rowBlocks};
        for (int col = 0; col < Dim; col += 64) {
            Sub(logPrefix_[col], prefix_[col], logPrefix_[col], 64, Chunk, broadcast);
        }
        PipeBarrier<PIPE_V>();
        Exp(logPrefix_, logPrefix_, Chunk * Dim);
        PipeBarrier<PIPE_V>();
        Mul(km32_, km32_, logPrefix_, Chunk * Dim);
        PipeBarrier<PIPE_V>();
        ClampOutput(km32_, Chunk * Dim);
        const auto typed = diagonal_.ReinterpretCast<IO>();
        Cast(typed, km32_, RoundMode::CAST_RINT, Chunk * Dim);
        Sync<HardEvent::V_MTE3>();
        DataCopy(out, typed, Chunk * Dim);
        // A centered tile may immediately reuse this storage on the next job.
        Sync<HardEvent::MTE3_V>();
    }

    __aicore__ inline void EndKey(LocalTensor<IO> out, LocalTensor<float> last, int row, int rows)
    {
        const int count = rows * Dim;
        Sub(q32_, last, logPrefix_[row * Dim], count);
        PipeBarrier<PIPE_V>();
        Exp(q32_, q32_, count);
        PipeBarrier<PIPE_V>();
        Mul(q32_, km32_[row * Dim], q32_, count);
        PipeBarrier<PIPE_V>();
        ClampOutput(q32_, count);
        Cast(out, q32_, RoundMode::CAST_RINT, count);
    }

    __aicore__ inline void PrepareCentered(const MixedVectorWorkspace<IO> &g, int64_t row, int head, int first,
                                           int validRows, int heads, int queryHeads)
    {
        constexpr float LogBound = 120.0f * 0.6931471805599453f;
        const int queryHead = head / (heads / queryHeads);
        const int stride = (headMajor_ ? 1 : queryHeads) * keyWidth_;
        const auto qOut = qOut_[0].template ReinterpretCast<bfloat16_t>();
        const auto kOut = kPlusOut_[0].template ReinterpretCast<bfloat16_t>();
        const auto right = kmOut_[0].template ReinterpretCast<bfloat16_t>();
        for (int band = 0; band < ScoreBands; ++band) {
            const int firstRow = band * ScoreRows;
            const int end = firstRow + ScoreRows < validRows ? firstRow + ScoreRows : validRows;
            const int anchor = firstRow < end ? firstRow + (end - firstRow) / 2 : validRows - 1;
            RepeatRow<Slab, Dim>(scan_, logPrefix_[anchor * Dim]);
            PipeBarrier<PIPE_V>();
            for (int col = 0; col < Chunk; col += Slab) {
                const int count = end > col ? (end - col < Slab ? end - col : Slab) : 0;
                if (count > 0) {
                    Duplicate(kIn_[0], static_cast<IO>(0), SlabElements);
                    const bool left = col >= firstRow;
                    if (left) {
                        Duplicate(qIn_[0], static_cast<IO>(0), SlabElements);
                    }
                    Sync<HardEvent::V_MTE2>();
                    const int64_t input = InputRow(first + col, queryHead, queryHeads) * keyWidth_;
                    LoadRows(kIn_[0], g.k[input], count, keyWidth_, stride, Dim - keyWidth_);
                    if (left) {
                        LoadRows(qIn_[0], g.q[input], count, keyWidth_, stride, Dim - keyWidth_);
                    }
                    Sync<HardEvent::MTE2_V>();
                    Cast(k32_, kIn_[0], RoundMode::CAST_NONE, SlabElements);
                    Sub(negative_, scan_, logPrefix_[col * Dim], SlabElements);
                    PipeBarrier<PIPE_V>();
                    Mins(negative_, negative_, LogBound, SlabElements);
                    PipeBarrier<PIPE_V>();
                    Maxs(negative_, negative_, -LogBound, SlabElements);
                    PipeBarrier<PIPE_V>();
                    if (left) {
                        Muls(v32_, negative_, -1.0f, SlabElements);
                        Cast(q32_, qIn_[0], RoundMode::CAST_NONE, SlabElements);
                    }
                    Exp(negative_, negative_, SlabElements);
                    if (left) {
                        PipeBarrier<PIPE_V>();
                        Exp(v32_, v32_, SlabElements);
                    }
                    PipeBarrier<PIPE_V>();
                    Mul(negative_, k32_, negative_, SlabElements);
                    if (left) {
                        PipeBarrier<PIPE_V>();
                        Mul(q32_, q32_, v32_, SlabElements);
                        if constexpr (!Extended) {
                            PipeBarrier<PIPE_V>();
                            Muls(q32_, q32_, scale_, SlabElements);
                        }
                        Mul(k32_, k32_, v32_, SlabElements);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(right, negative_, RoundMode::CAST_RINT, SlabElements);
                    if (left) {
                        Cast(qOut, q32_, RoundMode::CAST_RINT, SlabElements);
                        Cast(kOut, k32_, RoundMode::CAST_RINT, SlabElements);
                    }
                } else {
                    Duplicate(right, static_cast<bfloat16_t>(0), SlabElements);
                    if (col >= firstRow && col < firstRow + ScoreRows) {
                        Duplicate(qOut, static_cast<bfloat16_t>(0), SlabElements);
                        Duplicate(kOut, static_cast<bfloat16_t>(0), SlabElements);
                    }
                }
                Sync<HardEvent::V_MTE3>();
                DataCopy(g.centeredRight[(row * ScoreBands + band * Chunk + col) * Dim], right, SlabElements);
                if (col >= firstRow && col < firstRow + ScoreRows) {
                    DataCopy(g.centeredQ[(row + col) * Dim], qOut, SlabElements);
                    DataCopy(g.centeredK[(row + col) * Dim], kOut, SlabElements);
                }
                Sync<HardEvent::MTE3_V>();
            }
        }
    }

    __aicore__ inline void WriteCoefficients(GlobalTensor<IO> out, int head, int start, int stop, int heads)
    {
        auto dst = out[HeadMajorRow(start, head, heads) * Chunk];
        if (start + Chunk <= stop) {
            DataCopy(dst, publicTile_, Square);
        } else {
            for (int i = 0; start + i < stop; ++i) {
                DataCopy(dst[i * Chunk], publicTile_[i * Chunk], Chunk);
            }
        }
    }

    int keyWidth_, valueWidth_, sequenceWidth_;
    float scale_;
    bool dense_, headMajor_, hasInitial_, writeFinal_, betaHeadMajor_, precomputedGate_, bf16Beta_;
    LocalTensor<IO> qIn_[2], kIn_[2], vIn_[2], qOut_[2], kPlusOut_[2], bkOut_[2], kmOut_[2], bvOut_[2], publicTile_;
    LocalTensor<half> diagonal_, coeff_;
    LocalTensor<float> gIn_[2], logPrefix_, prefix_, scan_, negative_, betaSlab_, q32_, k32_, v32_, km32_, betaRaw_,
        betaMask_, betaColumn_, tmp_, zero_;
};

#endif
