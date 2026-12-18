/**
 * Copyright (c) 2026 Duet contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Cube and Vector batches publish prepared factors, score matrices and recurrent state.
#ifndef CHUNK_KDA_MIXED_SCHEDULE_H
#define CHUNK_KDA_MIXED_SCHEDULE_H

struct MixedChunkKdaShape {
    int tokens, heads, sequences, chunks, blocks;
    int groups, batches, wavesPerBatch;
    int queryHeads, keyWidth, valueWidth, vSplits;
    float scale;
    MixedInputLayout layout;
    bool hasInitial, writeFinal, betaHeadMajor, precomputedGate, bf16Beta;
    int outputChunks;
    bool compactGroups;
};

struct MixedChunkKdaOutputs {
    GM_ADDR qg = nullptr;
    GM_ADDR kg = nullptr;
    GM_ADDR w = nullptr;
    GM_ADDR u = nullptr;
    GM_ADDR vNew = nullptr;
    GM_ADDR h = nullptr;
};

template <typename IO>
struct MixedWorkspace {
    MixedVectorWorkspace<IO> g;
    GlobalTensor<IO> w, u, error, projectedInverse;
    GlobalTensor<float> correction, stateAttention, localAttention;
    GlobalTensor<int32_t> chunkPrefix;

    __aicore__ inline void Init(GM_ADDR workspace, const MixedChunkKdaShape &shape)
    {
        __gm__ half *next = reinterpret_cast<__gm__ half *>(workspace);
        const int64_t rows = static_cast<int64_t>(shape.groups) * Chunk;
        const int64_t seqHeads = static_cast<int64_t>(shape.sequences) * shape.heads;
        Bind(g.qPlus, next, rows * Dim);
        Bind(g.kPlus, next, rows * Dim);
        Bind(g.chunkBeta, next, rows);
        Bind(g.bKey, next, rows * Dim);
        Bind(g.kMinus, next, rows * Dim);
        Bind(g.centeredQ, next, rows * Dim);
        Bind(g.centeredK, next, rows * Dim);
        Bind(g.centeredRight, next, rows * ScoreBands * Dim);
        Bind(g.centered, next, static_cast<int64_t>(shape.groups) * ScoreModeWords);
        Bind(g.bValue, next, rows * Dim);
        Bind(g.kEnd, next, rows * Dim);
        Bind(g.decay, next, static_cast<int64_t>(shape.groups) * Dim);
        Bind(correction, next, seqHeads * Dim * Dim);
        Bind(g.state, next, seqHeads * Dim * Dim);
        Bind(g.rawQk, next, rows * Chunk);
        Bind(g.a, next, rows * Chunk);
        Bind(projectedInverse, next, rows * Chunk);
        Bind(g.identity, next, static_cast<int64_t>(shape.blocks) * Chunk * Chunk);
        Bind(g.rawM, next, rows * Chunk);
        Bind(g.power, next, rows * Chunk);
        Bind(g.inverse, next, rows * Chunk);
        Bind(g.solveIdentity, next, static_cast<int64_t>(shape.blocks) * Chunk * Chunk);
        Bind(w, next, rows * Dim);
        Bind(u, next, rows * Dim);
        Bind(error, next, seqHeads * Chunk * Dim);
        Bind(stateAttention, next, seqHeads * Chunk * Dim);
        Bind(localAttention, next, seqHeads * Chunk * Dim);
        // Keep metadata after the Cube tiles so its size cannot shift their alignment.
        Bind(chunkPrefix, next, ((shape.sequences + 8) / 8) * 8);
    }

private:
    template <typename T>
    __aicore__ inline static void Bind(GlobalTensor<T> &tensor, __gm__ half *&next, int64_t size)
    {
        tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(next));
        next += size * sizeof(T) / sizeof(half);
    }
};

struct MixedTile {
    int group, head, start, stop;
};

__aicore__ inline int SequenceStart(const MixedChunkKdaShape &shape, const GlobalTensor<int64_t> &cu, int sequence)
{
    return IsDenseLayout(shape.layout) ? sequence * (shape.tokens / shape.sequences)
                                       : static_cast<int>(cu.GetValue(sequence));
}

__aicore__ inline int64_t HeadMajorRowCube(const MixedChunkKdaShape &shape, int token, int head)
{
    if (IsDenseLayout(shape.layout)) {
        const int sequenceWidth = shape.tokens / shape.sequences;
        const int batch = token / sequenceWidth;
        return (static_cast<int64_t>(batch) * shape.heads + head) * sequenceWidth + token % sequenceWidth;
    }
    return static_cast<int64_t>(head) * shape.tokens + token;
}

__aicore__ inline void BuildChunkPrefix(const MixedChunkKdaShape &shape, const GlobalTensor<int64_t> &cu,
                                        const GlobalTensor<int32_t> &prefix)
{
    LocalMemAllocator<Hardware::UB> ub;
    const int words = ((shape.sequences + 8) / 8) * 8;
    const auto storage = ub.Alloc<TPosition::VECCALC, int32_t>(words);
    Duplicate(storage, 0, words);
    Sync<HardEvent::V_S>();
    int count = 0;
    int last = SequenceStart(shape, cu, 0);
    for (int sequence = 0; sequence < shape.sequences; ++sequence) {
        const int end = SequenceStart(shape, cu, sequence + 1);
        count += (end - last + Chunk - 1) / Chunk;
        storage.SetValue(sequence + 1, count);
        last = end;
    }
    Sync<HardEvent::S_MTE3>();
    DataCopy(prefix, storage, words);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline int FirstGroup(const MixedChunkKdaShape &shape, const GlobalTensor<int32_t> &prefix, int owner)
{
    if (!shape.compactGroups) {
        return owner * shape.chunks;
    }
    const int sequence = owner / shape.heads;
    const int head = owner % shape.heads;
    const int before = prefix.GetValue(sequence);
    const int count = prefix.GetValue(sequence + 1) - before;
    return before * shape.heads + head * count;
}

__aicore__ inline MixedTile Decode(const MixedChunkKdaShape &shape, const GlobalTensor<int64_t> &cu,
                                   const GlobalTensor<int32_t> &prefix, int job)
{
    if (!shape.compactGroups) {
        const int owners = shape.sequences * shape.heads;
        const int index = job / owners;
        const int owner = job % owners;
        const int sequence = owner / shape.heads;
        return {owner * shape.chunks + index, owner % shape.heads, SequenceStart(shape, cu, sequence) + index * Chunk,
                SequenceStart(shape, cu, sequence + 1)};
    }
    const int ordinal = job / shape.heads;
    const int head = job % shape.heads;
    int first = 0;
    int last = shape.sequences;
    while (first + 1 < last) {
        const int mid = first + (last - first) / 2;
        if (prefix.GetValue(mid) <= ordinal) {
            first = mid;
        } else {
            last = mid;
        }
    }
    const int before = prefix.GetValue(first);
    const int count = prefix.GetValue(first + 1) - before;
    const int index = ordinal - before;
    return {before * shape.heads + head * count + index, head, SequenceStart(shape, cu, first) + index * Chunk,
            SequenceStart(shape, cu, first + 1)};
}

template <int VSlice, bool FusedOut, typename IO>
__aicore__ inline void RunCubeRecurrentVSlice(MixedCube<IO> &cube, const MixedWorkspace<IO> &workspace,
                                              GlobalTensor<int64_t> cu, const MixedChunkKdaShape &shape, int block,
                                              int owners, int vSplits)
{
    const auto &g = workspace.g;
    const int totalTasks = owners * vSplits;
    for (int task = block; task < totalTasks; task += shape.blocks) {
        const int sh = task / vSplits;
        const int vSplitIdx = task % vSplits;
        const int vCol0 = vSplitIdx * VSlice;
        const int seq = sh / shape.heads;
        const int head = sh % shape.heads;
        const int begin = SequenceStart(shape, cu, seq);
        const int end = SequenceStart(shape, cu, seq + 1);
        const int64_t group = FirstGroup(shape, workspace.chunkPrefix, sh);
        const int64_t row = group * Chunk;
        const int64_t stateOffset =
            static_cast<int64_t>(sh) * Dim * Dim + static_cast<int64_t>(vSplitIdx) * Dim * VSlice;
        const int64_t scratchOffset =
            static_cast<int64_t>(sh) * Chunk * Dim + static_cast<int64_t>(vSplitIdx) * Chunk * VSlice;
        cube.template SequenceVSlice<VSlice, FusedOut>(
            g.qPlus[row * Dim], g.kEnd[row * Dim], g.a[row * Chunk], workspace.w[row * Dim], workspace.u[row * Dim],
            g.state[stateOffset], workspace.error[scratchOffset], workspace.correction[stateOffset],
            workspace.stateAttention[scratchOffset], workspace.localAttention[scratchOffset], g.attn, begin, end, head,
            shape.heads, shape.valueWidth, vCol0, shape.writeFinal);
    }
}

template <typename IO, bool Extended>
__aicore__ inline void RunMixedCube(const MixedWorkspace<IO> &workspace, GlobalTensor<int64_t> cu,
                                    const MixedChunkKdaShape &shape)
{
    const auto &g = workspace.g;
    MixedCube<IO> cube;
    cube.Init();
    const int block = GetBlockIdx();
    const int owners = shape.sequences * shape.heads;
    for (int batch = 0; batch < shape.batches; ++batch) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        for (int i = 0; i < shape.wavesPerBatch; ++i) {
            for (int lane = 0; lane < 2; ++lane) {
                const int job = (batch * shape.wavesPerBatch + i) * shape.blocks * 2 + block * 2 + lane;
                if (job < shape.groups) {
                    const auto tile = Decode(shape, cu, workspace.chunkPrefix, job);
                    if (tile.start < tile.stop) {
                        const int64_t row = static_cast<int64_t>(tile.group) * Chunk;
                        if (g.centered.GetValue(static_cast<int64_t>(tile.group) * ScoreModeWords) != 0) {
                            for (int band = 0; band < ScoreBands; ++band) {
                                const int64_t bandRow = row + band * ScoreRows;
                                cube.template Products<ScoreRows>(
                                    g.centeredQ[bandRow * Dim], g.centeredK[bandRow * Dim],
                                    g.centeredRight[(row * ScoreBands + band * Chunk) * Dim], g.rawQk[bandRow * Chunk],
                                    g.rawM[bandRow * Chunk]);
                            }
                        } else {
                            cube.template Products<Chunk>(g.qPlus[row * Dim], g.kPlus[row * Dim], g.kMinus[row * Dim],
                                                          g.rawQk[row * Chunk], g.rawM[row * Chunk]);
                        }
                    }
                }
            }
        }
        CrossCoreSetFlag<2, PIPE_FIX>(0);
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        if (batch == 0) {
            cube.BindIdentity(g.identity[block * Chunk * Chunk]);
            cube.BindSolveIdentity(g.solveIdentity[block * Chunk * Chunk]);
        }
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < shape.wavesPerBatch; ++i) {
            for (int lane = 0; lane < 2; ++lane) {
                const int job = (batch * shape.wavesPerBatch + i) * shape.blocks * 2 + block * 2 + lane;
                if (job < shape.groups) {
                    const auto tile = Decode(shape, cu, workspace.chunkPrefix, job);
                    if (tile.start < tile.stop) {
                        const int64_t row = static_cast<int64_t>(tile.group) * Chunk;
                        const bool directAkk = tile.start + Chunk <= tile.stop;
                        const int64_t akkOffset = HeadMajorRowCube(shape, tile.start, tile.head) * Chunk;
                        cube.Solve(g.power[row * Chunk], g.inverse[row * Chunk],
                                   workspace.projectedInverse[row * Chunk], g.akk[akkOffset], directAkk,
                                   g.bKey[row * Dim], g.bValue[row * Dim], workspace.w[row * Dim],
                                   workspace.u[row * Dim]);
                    }
                }
            }
        }
    }
    CrossCoreSetFlag<0, PIPE_FIX>(7);
    CrossCoreWaitFlag<0, PIPE_FIX>(7);
    CrossCoreSetFlag<2, PIPE_FIX>(4);
    PipeBarrier<PIPE_ALL>();

    constexpr bool FusedOut = !Extended;
    if (shape.vSplits == 4) {
        RunCubeRecurrentVSlice<32, FusedOut>(cube, workspace, cu, shape, block, owners, 4);
    } else if (shape.vSplits == 2) {
        RunCubeRecurrentVSlice<64, FusedOut>(cube, workspace, cu, shape, block, owners, 2);
    } else {
        RunCubeRecurrentVSlice<128, FusedOut>(cube, workspace, cu, shape, block, owners, 1);
    }
}

template <int VSlice, typename IO, bool Extended>
__aicore__ inline void RunVectorRecurrentVSlice(MixedVector<IO, Extended> &vector, const MixedWorkspace<IO> &workspace,
                                                GlobalTensor<int64_t> cu, const MixedChunkKdaShape &shape, int block,
                                                int lane, int owners, int vSplits)
{
    const auto &g = workspace.g;
    const int totalTasks = owners * vSplits;
    for (int task = block; task < totalTasks; task += shape.blocks) {
        const int sh = task / vSplits;
        const int vSplitIdx = task % vSplits;
        const int vCol0 = vSplitIdx * VSlice;
        const int seq = sh / shape.heads;
        const int head = sh % shape.heads;
        const int begin = SequenceStart(shape, cu, seq);
        const int end = SequenceStart(shape, cu, seq + 1);
        const int64_t stateOffset =
            static_cast<int64_t>(sh) * Dim * Dim + static_cast<int64_t>(vSplitIdx) * Dim * VSlice;
        const int64_t scratchOffset =
            static_cast<int64_t>(sh) * Chunk * Dim + static_cast<int64_t>(vSplitIdx) * Chunk * VSlice;
        int chunk = 0;
        const bool saveH = Extended && g.outH.GetPhyAddr() != nullptr;
        int64_t chunkHeadBase = 0;
        if (saveH) {
            if (IsDenseLayout(shape.layout)) {
                chunkHeadBase = static_cast<int64_t>(sh) * shape.outputChunks;
            } else {
                chunkHeadBase = static_cast<int64_t>(head) * shape.outputChunks;
                if (shape.compactGroups) {
                    chunkHeadBase += workspace.chunkPrefix.GetValue(seq);
                }
            }
        }
        const int64_t firstGroup = FirstGroup(shape, workspace.chunkPrefix, sh);
        for (int token = begin; token < end; token += Chunk, ++chunk) {
            if (saveH) {
                vector.template ExportSnapshotSlice<VSlice>(g, sh, vSplitIdx, chunkHeadBase + chunk, lane, vCol0);
            }
            vector.template UpdateStateSlice<VSlice>(g, workspace.correction[stateOffset], sh, vSplitIdx,
                                                     static_cast<int>(firstGroup) + chunk, lane, vCol0, chunk == 0,
                                                     token + Chunk < end);
            if constexpr (!Extended) {
                if (token + Chunk > end) {
                    vector.template AttentionFusedTailSlice<VSlice>(g, workspace.stateAttention[scratchOffset], token,
                                                                    end, lane, head, shape.heads, vCol0);
                }
            } else {
                vector.template AttentionSplitSlice<VSlice>(g, workspace.stateAttention[scratchOffset],
                                                            workspace.localAttention[scratchOffset], token, end, lane,
                                                            head, shape.heads, shape.scale, vCol0);
                if (g.outVNew.GetPhyAddr() != nullptr) {
                    vector.template ExportResidualSlice<VSlice>(g, workspace.error[scratchOffset], lane, head, token,
                                                                end, shape.heads, vCol0);
                }
            }
            CrossCoreSetFlag<1, PIPE_MTE3>(10);
            CrossCoreWaitFlag<1, PIPE_MTE3>(10);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
    }
}

template <typename IO, bool Extended>
__aicore__ inline void RunMixedVector(const MixedWorkspace<IO> &workspace, GlobalTensor<int64_t> cu,
                                      const MixedChunkKdaShape &shape)
{
    const auto &g = workspace.g;
    MixedVector<IO, Extended> vector;
    vector.Init(shape.keyWidth, shape.valueWidth, shape.tokens, shape.sequences, shape.layout, shape.hasInitial,
                shape.writeFinal, shape.betaHeadMajor, shape.precomputedGate, shape.bf16Beta, shape.scale);
    const int block = GetBlockIdx() / 2;
    const int lane = GetSubBlockIdx();
    const int owners = shape.sequences * shape.heads;
    const int vSplits = shape.vSplits;
    const int totalTasks = owners * vSplits;
    for (int batch = 0; batch < shape.batches; ++batch) {
        for (int i = 0; i < shape.wavesPerBatch; ++i) {
            const int job = (batch * shape.wavesPerBatch + i) * shape.blocks * 2 + block * 2 + lane;
            if (job < shape.groups) {
                const auto tile = Decode(shape, cu, workspace.chunkPrefix, job);
                if (tile.start < tile.stop) {
                    vector.Prepare(g, tile.group, tile.head, tile.start, tile.stop, shape.heads, shape.queryHeads);
                    if constexpr (Extended) {
                        if (g.outQG.GetPhyAddr() != nullptr || g.outKG.GetPhyAddr() != nullptr) {
                            vector.ExportGateProducts(g, tile.group, tile.head, tile.start, tile.stop, shape.heads);
                        }
                    }
                }
            }
        }
        CrossCoreSetFlag<1, PIPE_MTE3>(3);
        CrossCoreWaitFlag<1, PIPE_MTE3>(3);
        CrossCoreSetFlag<2, PIPE_MTE3>(2);

        if (batch == 0) {
            for (int task = block * 2 + lane; task < totalTasks; task += shape.blocks * 2) {
                const int sh = task / vSplits;
                const int vSplitIdx = task % vSplits;
                const int seq = sh / shape.heads;
                if (SequenceStart(shape, cu, seq) < SequenceStart(shape, cu, seq + 1)) {
                    if (vSplits == 4) {
                        vector.template InitialSlice<32>(g, sh, vSplitIdx, vSplitIdx * 32);
                    } else if (vSplits == 2) {
                        vector.template InitialSlice<64>(g, sh, vSplitIdx, vSplitIdx * 64);
                    } else {
                        vector.template InitialSlice<128>(g, sh, vSplitIdx, 0);
                    }
                } else if (vSplitIdx == 0) {
                    vector.CopyEmptyState(g, sh);
                }
            }
        }
        vector.Templates();
        if (batch == 0 && lane == 0) {
            vector.PublishIdentity(g, block);
        }
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        for (int i = 0; i < shape.wavesPerBatch; ++i) {
            const int job = (batch * shape.wavesPerBatch + i) * shape.blocks * 2 + block * 2 + lane;
            if (job < shape.groups) {
                const auto tile = Decode(shape, cu, workspace.chunkPrefix, job);
                if (tile.start < tile.stop) {
                    vector.Seed(g, tile.group, tile.head, tile.start, tile.stop, shape.heads, shape.scale);
                }
            }
        }
        CrossCoreSetFlag<1, PIPE_MTE3>(5);
        CrossCoreWaitFlag<1, PIPE_MTE3>(5);
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
    }

    CrossCoreWaitFlag<2, PIPE_MTE2>(4);
    if (vSplits == 4) {
        RunVectorRecurrentVSlice<32>(vector, workspace, cu, shape, block, lane, owners, 4);
    } else if (vSplits == 2) {
        RunVectorRecurrentVSlice<64>(vector, workspace, cu, shape, block, lane, owners, 2);
    } else {
        RunVectorRecurrentVSlice<128>(vector, workspace, cu, shape, block, lane, owners, 1);
    }

    for (int sh = block; sh < owners; sh += shape.blocks) {
        const int seq = sh / shape.heads;
        const int head = sh % shape.heads;
        const int begin = SequenceStart(shape, cu, seq);
        const int end = SequenceStart(shape, cu, seq + 1);
        for (int chunk = lane; begin + chunk * Chunk < end; chunk += 2) {
            const int token = begin + chunk * Chunk;
            const int group = FirstGroup(shape, workspace.chunkPrefix, sh) + chunk;
            if (token + Chunk > end) {
                vector.AkkTailFromProjected(workspace.projectedInverse, g.akk, group, head, token, end, shape.heads);
            }
            if constexpr (Extended) {
                if (g.outW.GetPhyAddr() != nullptr || g.outU.GetPhyAddr() != nullptr) {
                    const int64_t source = static_cast<int64_t>(group) * Chunk * Dim;
                    vector.ExportProjection(g, workspace.w[source], workspace.u[source], head, token, end, shape.heads);
                }
            }
        }
    }
}

#endif
