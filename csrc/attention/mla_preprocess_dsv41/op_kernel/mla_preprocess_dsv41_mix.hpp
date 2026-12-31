#pragma once

#include "mla_preprocess_dsv41_tiling_data.h"
#include "arch22/service_matmul_arch22.h"
#include "arch22/service_rms_norm_arch22.h"

namespace Dsv41 {
using namespace AscendC;
using namespace MlaProlog;

// Keep host limits in sync with the V3 service's per-buffer capacities.
static_assert(L1PanelBytes <= L1_A_SIZE && L1PanelBytes <= L1_B_SIZE);
static_assert(MaxRows * 256 <= L0A_PP_SIZE && MaxCols * 256 <= L0B_PP_SIZE);
static_assert(MaxRows * MaxCols * 4 <= L0C_PP_SIZE);
static_assert(VectorBytes <= MAX_UB_SIZE);

template <class T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR addr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(addr));
    return tensor;
}

// AIC and both AIVs in a group exchange these flags. The all-AIV barrier
// joins N partitions before reading a full row or reusing the workspace.
enum Flag : uint16_t { Projections = 0, Latent = 1, Expanded = 2, Consumed = 3, AllVectors = 4 };
constexpr uint16_t KvReady = 5;
constexpr uint16_t FirstHeadsReady = 6;

class Cube
{
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c;
    MMBufParams buffers{};

    template <HardEvent event, bool init>
    __aicore__ inline void EventPair(uint32_t first)
    {
        if constexpr (init) {
            SetFlag<event>(first);
            SetFlag<event>(first + 1);
        } else {
            WaitFlag<event>(first);
            WaitFlag<event>(first + 1);
        }
    }

    template <bool init>
    __aicore__ inline void Events()
    {
        EventPair<HardEvent::MTE1_MTE2, init>(A_EVENT0);
        EventPair<HardEvent::MTE1_MTE2, init>(B_EVENT0);
        EventPair<HardEvent::M_MTE1, init>(L0A_EVENT0);
        EventPair<HardEvent::M_MTE1, init>(L0B_EVENT0);
        EventPair<HardEvent::FIX_M, init>(L0C_EVENT0);
    }

    template <class T, class O, DataFormat format = DataFormat::ND, bool resident = false>
    __aicore__ inline void Project(const GlobalTensor<O> &out, const GlobalTensor<T> &x, const GlobalTensor<T> &w,
                                   uint32_t rows, uint32_t k, uint32_t stride, uint32_t width, uint32_t blocks,
                                   uint32_t first, Projection plan, uint32_t firstHeads = 0)
    {
        // V3's ND loader uses n as the source row pitch. orgKc is the output pitch.
        MMParams mm{};
        mm.m = rows;
        mm.n = stride;
        mm.k = mm.orgKa = mm.orgKb = k;
        mm.orgKc = width;
        mm.baseN = MaxCols;
        mm.baseK = sizeof(T) == 1 ? 256 : 128;
        mm.kL1StepSize = plan.kL1;
        mm.stepK = mm.kL1StepSize / mm.baseK;
        if constexpr (resident) {
            static_assert(96 * Rank * sizeof(T) <= L1_A_SIZE);
            // Hold one A panel across every N slice, as in V3 MatmulQcQr.
            LoadL1A(x, rows, k, k, buffers);
            AscendC::WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (buffers.aL1BufIter & 1u));
        }
        uint32_t offset = 0;
        if constexpr (format == DataFormat::NZ && sizeof(T) == 1) {
            if (firstHeads) {
                // All AICs complete a whole number of 128-column slices. Keep
                // the original INT32 output stride and absolute NZ offsets.
                offset = firstHeads * Dim;
                const uint32_t span = offset / blocks;
                for (uint32_t col = first * span; col < (first + 1) * span; col += MaxCols) {
                    MatmulSplitK<T, O, float, resident, false, format>(out, x, w, mm, buffers, col, MaxCols);
                }
                CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FirstHeadsReady);
                plan.span -= span;
            }
        }
        for (uint32_t start = offset + first * plan.span; start < width; start += blocks * plan.span) {
            uint32_t end = start + plan.span < width ? start + plan.span : width;
            for (uint32_t col = start; col < end; col += MaxCols) {
                uint32_t size = end - col < MaxCols ? end - col : MaxCols;
                MatmulSplitK<T, O, float, resident, false, format>(out, x, w, mm, buffers, col, size);
            }
        }
        if constexpr (resident) {
            AscendC::SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (buffers.aL1BufIter & 1u));
            ++buffers.aL1BufIter;
        }
    }

    // The NZ weights are independent of Latent. Prime both ping-pong buffers
    // while the vector cores finish normalization and per-token quantization.
    static constexpr uint32_t QbStep = 256;
    static constexpr uint32_t QbPanels = Rank / QbStep;
    static_assert(QbPanels == 5 && Rank % QbStep == 0);

    template <bool ahead>
    __aicore__ inline void QueueWeight(const GlobalTensor<int8_t> &w, uint32_t col, uint32_t size, uint32_t k,
                                       uint32_t width)
    {
        LoadL1B<int8_t, DataFormat::NZ, ahead>(w[col * Rank + k * QbStep * MlaProlog::GetC0Num<int8_t>()], size, width,
                                               QbStep, Rank, buffers);
    }

    template <bool resident>
    __aicore__ inline void StreamQb(const GlobalTensor<int32_t> &out, const GlobalTensor<int8_t> &x,
                                    const GlobalTensor<int8_t> &w, uint32_t rows, uint32_t width, uint32_t block,
                                    const MlaPreprocessDsv41TilingData &cfg)
    {
        const auto &plan = cfg.tiling;
        const uint32_t split = plan.firstHeads * Dim;
        const uint32_t left = split / cfg.blocks;
        const uint32_t right = plan.qb.span - left;
        const uint32_t tail = split + block * right;
        const uint32_t tailEnd = tail + right < width ? tail + right : width;
        const uint32_t start = block * left;
        QueueWeight<false>(w, start, MaxCols, 0, width);
        QueueWeight<true>(w, start, MaxCols, 1, width);
        CrossCoreWaitFlag(Latent);

        mmLocalTensors<int8_t, int32_t> local;
        local.Init(buffers);
        const uint32_t padded = MlaProlog::Align(rows, BLOCK_CUBE_SIZE);
        if constexpr (resident) {
            LoadL1A(x, rows, Rank, Rank, buffers);
            WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (buffers.aL1BufIter & 1u));
        }
        // Keep the original N assignment, five ordered MMADs and output pitch.
        // On the last K panel, queue K=0 of the next N slice in the other buffer.
        for (uint32_t stage = 0; stage < 2; ++stage) {
            const uint32_t begin = stage ? tail : start;
            const uint32_t end = stage ? tailEnd : start + left;
            for (uint32_t col = begin; col < end; col += MaxCols) {
                const uint32_t n = end - col < MaxCols ? end - col : MaxCols;
                const uint32_t next = col + n < end ? col + n : (stage ? width : tail);
                const uint32_t limit = col + n < end ? end : tailEnd;
                const uint32_t cSlot = buffers.cL0BufIter & 1u;
                WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cSlot);
                auto cL0 = local.cL0Tensor[cSlot * (L0C_PP_SIZE / sizeof(int32_t))];
                MmadParams mm(padded, n, QbStep, UNIT_FLAG_DISABLE, false, true);
                if constexpr (!resident) {
                    LoadL1A(x, rows, QbStep, Rank, buffers);
                }
                for (uint32_t k = 0; k < QbPanels; ++k) {
                    if (k + 1 < QbPanels) {
                        if constexpr (!resident) {
                            LoadL1A<int8_t, true>(x[(k + 1) * QbStep], rows, QbStep, Rank, buffers);
                        }
                        if (k != 0 || col != start) {
                            QueueWeight<true>(w, col, n, k + 1, width);
                        }
                    } else if (next < width) {
                        QueueWeight<true>(w, next, limit - next < MaxCols ? limit - next : MaxCols, 0, width);
                    }
                    const uint32_t bSlot = buffers.bL1BufIter & 1u;
                    const uint32_t aSlot = buffers.aL1BufIter & 1u;
                    WaitFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + bSlot);
                    if constexpr (!resident) {
                        WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + aSlot);
                    }
                    mm.cmatrixInitVal = k == 0;
                    const uint32_t aOffset = resident ? k * padded * QbStep : 0;
                    MatmulL0<int8_t, int32_t, float>(buffers, local.aL1Tensor[aSlot * L1_A_SIZE + aOffset],
                                                     local.bL1Tensor[bSlot * L1_B_SIZE], local.aL0Tensor,
                                                     local.bL0Tensor, cL0, mm, QbStep, Rank);
                    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0 + bSlot);
                    ++buffers.bL1BufIter;
                    if constexpr (!resident) {
                        SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + aSlot);
                        ++buffers.aL1BufIter;
                    }
                }
                GetTensorC<int8_t, int32_t, int32_t>(out[col], cL0, rows, n, padded, width, buffers);
                SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cSlot);
                ++buffers.cL0BufIter;
            }
            if (stage == 0) {
                CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FirstHeadsReady);
            }
        }
        if constexpr (resident) {
            SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (buffers.aL1BufIter & 1u));
            ++buffers.aL1BufIter;
        }
    }

public:
    __aicore__ inline void Run(TPipe &pipe, const MlaPreprocessDsv41TilingData &cfg, GM_ADDR x, GM_ADDR qa, GM_ADDR qb,
                               GM_ADDR kv, GM_ADDR latent, GM_ADDR query, GM_ADDR ws)
    {
        pipe.InitBuffer(a1, L1_A_SIZE * 2);
        pipe.InitBuffer(b1, L1_B_SIZE * 2);
        pipe.InitBuffer(a2, L0A_PP_SIZE * 2);
        pipe.InitBuffer(b2, L0B_PP_SIZE * 2);
        pipe.InitBuffer(c, L0C_PP_SIZE * 2);
        buffers.aL1BufAddr = a1.GetBufferAddr(a1.Get<bfloat16_t>().GetBufferHandle());
        buffers.bL1BufAddr = b1.GetBufferAddr(b1.Get<bfloat16_t>().GetBufferHandle());
        buffers.aL0BufAddr = a2.GetBufferAddr(a2.Get<bfloat16_t>().GetBufferHandle());
        buffers.bL0BufAddr = b2.GetBufferAddr(b2.Get<bfloat16_t>().GetBufferHandle());
        buffers.cL0BufAddr = c.GetBufferAddr(c.Get<float>().GetBufferHandle());
        Events<true>();
        const uint32_t block = GetBlockIdx();
        const uint32_t width = cfg.heads * Dim;
        const auto &t = cfg.tiling;
        for (uint32_t base = 0, rows = 0; base < cfg.rows; base += rows) {
            rows = cfg.rows - base < t.tileRows ? cfg.rows - base : t.tileRows;
            if (base == 0) {
                rows = t.firstRows;
            }
            auto input = Global<bfloat16_t>(x)[base * Hidden];
            auto wa = Global<bfloat16_t>(qa);
            uint32_t pitch = cfg.joint ? Rank + Dim : Rank;
            if (t.nzFirst) {
                Project<bfloat16_t, bfloat16_t, DataFormat::NZ>(Global<bfloat16_t>(ws), input, wa, rows, Hidden, pitch,
                                                                Rank, cfg.blocks, block, t.qa);
            } else {
                Project(Global<bfloat16_t>(ws), input, wa, rows, Hidden, pitch, Rank, cfg.blocks, block, t.qa);
            }
            // The previous Q tail reads only the scale and INT32 regions.
            if (t.firstHeads && base != 0) {
                CrossCoreWaitFlag(Consumed);
            }
            if (t.firstHeads) {
                CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(Projections);
            }
            // Continue distributing columns across the cores at the WQA/WKV boundary.
            uint32_t first = block < t.kvFirst ? block + cfg.blocks - t.kvFirst : block - t.kvFirst;
            if (t.nzFirst) {
                Project<bfloat16_t, bfloat16_t, DataFormat::NZ>(Global<bfloat16_t>(ws + t.kvOffset), input,
                                                                Global<bfloat16_t>(kv), rows, Hidden, Dim, Dim,
                                                                cfg.blocks, first, t.kv);
            } else {
                Project(Global<bfloat16_t>(ws + t.kvOffset), input, cfg.joint ? wa[Rank] : Global<bfloat16_t>(kv), rows,
                        Hidden, cfg.joint ? pitch : Dim, Dim, cfg.blocks, first, t.kv);
            }
            if (!t.firstHeads) {
                CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(Projections);
            } else {
                CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(KvReady);
            }
            const bool stream = t.firstHeads && t.qb.kL1 == QbStep;
            if (!stream) {
                CrossCoreWaitFlag(Latent);
            }
            if (stream) {
                auto acc = Global<int32_t>(ws + t.accOffset);
                auto codes = Global<int8_t>(ws + t.quantOffset);
                auto w = Global<int8_t>(qb);
                if (t.preloadQbInput) {
                    StreamQb<true>(acc, codes, w, rows, width, block, cfg);
                } else {
                    StreamQb<false>(acc, codes, w, rows, width, block, cfg);
                }
            } else if (!cfg.quant) {
                Project(Global<bfloat16_t>(query)[base * width], Global<bfloat16_t>(latent)[base * Rank],
                        Global<bfloat16_t>(qb), rows, Rank, width, width, cfg.blocks, block, t.qb);
            } else if (t.preloadQbInput) {
                Project<int8_t, int32_t, DataFormat::NZ, true>(
                    Global<int32_t>(ws + t.accOffset), Global<int8_t>(ws + t.quantOffset), Global<int8_t>(qb), rows,
                    Rank, width, width, cfg.blocks, block, t.qb, t.firstHeads);
            } else if (cfg.nz) {
                Project<int8_t, int32_t, DataFormat::NZ>(Global<int32_t>(ws + t.accOffset),
                                                         Global<int8_t>(ws + t.quantOffset), Global<int8_t>(qb), rows,
                                                         Rank, width, width, cfg.blocks, block, t.qb, t.firstHeads);
            } else {
                Project(Global<int32_t>(ws + t.accOffset), Global<int8_t>(ws + t.quantOffset), Global<int8_t>(qb), rows,
                        Rank, width, width, cfg.blocks, block, t.qb);
            }
            CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(Expanded);
            // Only a subsequent tile can reuse the workspace. Staged WQA
            // waits above after writing its disjoint output region.
            if (!t.firstHeads && base + rows < cfg.rows) {
                CrossCoreWaitFlag(Consumed);
            }
        }
        Events<false>();
    }
};

class Vector
{
    TBuf<TPosition::VECCALC> ub;
    LocalTensor<bfloat16_t> value, gammaQ, gammaKv, trig;
    LocalTensor<float> fp, temp, cos, sin, scale;
    LocalTensor<uint32_t> pairs;
    LocalTensor<uint8_t> scratch;
    LocalTensor<int8_t> quant;
    float rowScale = 0.0f;
    static constexpr uint32_t PanelBytes = 20 * 1024;
    static constexpr uint32_t ExtraBytes = PanelBytes * 2 + 16 * 1024 + 1024;
    static_assert(VectorBytes + ExtraBytes <= MAX_UB_SIZE);
    LocalTensor<uint8_t> panels;
    LocalTensor<float> wide, channels;
    static constexpr uint32_t ScratchOffset = 18720;
    static constexpr uint32_t RowBytes = ScaleStride * sizeof(float) + 2 * Rope * (sizeof(bfloat16_t) + sizeof(float));
    static_assert(ScratchOffset + RowCapacity * RowBytes <= VectorBytes);
    uint32_t firstRow;
    LocalTensor<float> rowScales, rowCos, rowSin;

    template <HardEvent event>
    __aicore__ inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    __aicore__ inline void Init(TPipe &pipe, GM_ADDR qNorm, GM_ADDR kvNorm, uint32_t batchHeads)
    {
        pipe.InitBuffer(ub, VectorBytes + ExtraBytes);
        panels = ub.Get<uint8_t>()[VectorBytes];
        wide = panels[2 * PanelBytes].ReinterpretCast<float>();
        channels = wide[4 * Dim];
        pairs = panels[2 * PanelBytes + 16 * 1024].ReinterpretCast<uint32_t>();
        auto mem = ub.Get<uint8_t>();
        value = mem.ReinterpretCast<bfloat16_t>();  // 2560 B
        gammaQ = mem[2560].ReinterpretCast<bfloat16_t>();
        gammaKv = mem[5120].ReinterpretCast<bfloat16_t>();
        trig = mem[6144].ReinterpretCast<bfloat16_t>();  // cos and sin
        cos = mem[6400].ReinterpretCast<float>();
        sin = mem[6656].ReinterpretCast<float>();
        scale = mem[7168].ReinterpretCast<float>();
        quant = mem[7200].ReinterpretCast<int8_t>();
        fp = mem[8480].ReinterpretCast<float>();  // Rank * sizeof(float)
        temp = mem[13600].ReinterpretCast<float>();
        scratch = mem[ScratchOffset];
        DataCopy(gammaQ, Global<bfloat16_t>(qNorm), Rank);
        DataCopy(gammaKv, Global<bfloat16_t>(kvNorm), Dim);
        // Gather offsets are 4 * (j ^ 1). The first 64 entries also serve KV.
        const uint32_t count = batchHeads * Rope;
        ArithProgression<float>(fp, -4.0f, 4.0f, count);
        PipeBarrier<PIPE_V>();
        uint64_t even[2] = {0x5555555555555555ULL, 0};
        Adds(fp, fp, 8.0f, even, static_cast<uint8_t>(batchHeads), {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Cast(pairs.ReinterpretCast<int32_t>(), fp, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::MTE2_V>();
    }

    __aicore__ inline void Normalize(GlobalTensor<bfloat16_t> src, LocalTensor<bfloat16_t> gamma, uint32_t width,
                                     float eps)
    {
        DataCopy(value, src, width);
        Fence<HardEvent::MTE2_V>();
        Cast(fp, value, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        RmsNormParam params{1.0f / width, eps, 1, width, 1.0f, 0};
        RmsNorm(fp, fp, gamma, scratch, params);
        PipeBarrier<PIPE_V>();
        Cast(value, fp, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Quantize()
    {
        // Quantize the same rounded BF16 activation the indexer receives.
        Cast(fp, value, RoundMode::CAST_NONE, Rank);
        PipeBarrier<PIPE_V>();
        Abs(temp, fp, Rank);
        PipeBarrier<PIPE_V>();
        Rectangle rect{1, Rank, Rank};
        RowMax(temp, temp, rect);
        Fence<HardEvent::V_S>();
        const float amax = temp.GetValue(0);
        // DynamicQuant rounds 127 / amax and amax * (1 / 127) independently.
        // Taking the reciprocal of the output scale changes INT8 ties.
        auto factor = temp[ScaleStride];
        auto divisor = temp[2 * ScaleStride];
        Duplicate(factor, 127.0f, ScaleStride);
        Duplicate(divisor, amax > 0.0f ? amax : 1.0f, ScaleStride);
        Duplicate(scale, amax * (1.0f / 127.0f), ScaleStride);
        PipeBarrier<PIPE_V>();
        Div(factor, factor, divisor, ScaleStride);
        PipeBarrier<PIPE_V>();
        Mul(fp, fp, factor, 64, Rank / 64, {1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        CastFP32ToINT8(quant, fp, scratch, Rank);
    }

    __aicore__ inline void Rotate(GM_ADDR cosGm, GM_ADDR sinGm, uint32_t token, bool sameRow = false)
    {
        if (!sameRow) {
            DataCopy(trig, Global<bfloat16_t>(cosGm)[token * Rope], Rope);
            DataCopy(trig[Rope], Global<bfloat16_t>(sinGm)[token * Rope], Rope);
            Fence<HardEvent::MTE2_V>();
            Cast(cos, trig, RoundMode::CAST_NONE, Rope);
            Cast(sin, trig[Rope], RoundMode::CAST_NONE, Rope);
        }
        Cast(fp, value[Dim - Rope], RoundMode::CAST_NONE, Rope);
        PipeBarrier<PIPE_V>();
        if (!sameRow) {
            uint64_t even[2] = {0x5555555555555555ULL, 0};
            Muls(sin, sin, -1.0f, even, 1, {1, 1, 8, 8});
        }
        Gather(temp, fp, pairs, 0, Rope);
        PipeBarrier<PIPE_V>();
        Mul(fp, fp, cos, Rope);
        Mul(temp, temp, sin, Rope);
        PipeBarrier<PIPE_V>();
        Add(fp, fp, temp, Rope);
        PipeBarrier<PIPE_V>();
        Cast(value[Dim - Rope], fp, RoundMode::CAST_RINT, Rope);
        Fence<HardEvent::V_MTE3>();
    }

    __aicore__ inline void StoreKv(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR ws, GM_ADDR cosGm, GM_ADDR sinGm,
                                   GM_ADDR slots, GM_ADDR cache, GM_ADDR current, uint32_t token, uint32_t row)
    {
        Normalize(Global<bfloat16_t>(ws + cfg.tiling.kvOffset)[row * Dim], gammaKv, Dim, cfg.eps);
        Rotate(cosGm, sinGm, token);
        int64_t slot = Global<int64_t>(slots).GetValue(token);
        if (cfg.returnKv) {
            DataCopy(Global<bfloat16_t>(current)[token * Dim], value, Dim);
        }
        if (slot <= 0) {
            Fence<HardEvent::MTE3_V>();
            Duplicate(value.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), Dim);
            Fence<HardEvent::V_MTE3>();
            slot = 0;
        }
        if (slot < cfg.cacheRows) {
            DataCopy(Global<bfloat16_t>(cache)[slot * Dim], value, Dim);
        }
        Fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void Dequantize(LocalTensor<bfloat16_t> out, LocalTensor<int32_t> acc, LocalTensor<float> work,
                                      LocalTensor<float> scales, uint32_t size)
    {
        // Match the A2 per-token decode epilogue before rounding Q for RoPE.
        Cast(work, acc, RoundMode::CAST_RINT, size);
        Muls(scales, scales, rowScale, size);
        PipeBarrier<PIPE_V>();
        Mul(work, work, scales, size);
        PipeBarrier<PIPE_V>();
        Cast(out, work, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Query(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR ws, GM_ADDR weightScale,
                                 GM_ADDR query, GM_ADDR cosGm, GM_ADDR sinGm, uint32_t base, uint32_t task,
                                 bool sameRow = false)
    {
        uint32_t row = task / cfg.heads;
        uint32_t col = task % cfg.heads * Dim;
        auto out = Global<bfloat16_t>(query)[(base * cfg.heads + task) * Dim];
        if (cfg.quant) {
            auto acc = scratch.ReinterpretCast<int32_t>();
            DataCopy(acc, Global<int32_t>(ws + cfg.tiling.accOffset)[task * Dim], Dim);
            if (!sameRow) {
                DataCopy(scale, Global<float>(ws + cfg.tiling.scaleOffset)[row * ScaleStride], ScaleStride);
            }
            if (cfg.bf16Scale) {
                DataCopy(value, Global<bfloat16_t>(weightScale)[col], Dim);
            } else {
                DataCopy(temp, Global<float>(weightScale)[col], Dim);
            }
            Fence<HardEvent::MTE2_V>();
            if (cfg.bf16Scale) {
                Cast(temp, value, RoundMode::CAST_NONE, Dim);
                PipeBarrier<PIPE_V>();
            }
            if (!sameRow) {
                Fence<HardEvent::MTE2_S>();
                rowScale = scale.GetValue(0);
            }
            Dequantize(value, acc, fp, temp, Dim);
        } else {
            // Fixpipe has already written the unrotated BF16 prefix in place.
            DataCopy(value[Dim - Rope], out[Dim - Rope], Rope);
        }
        Rotate(cosGm, sinGm, base + row, sameRow);
        uint32_t start = cfg.quant ? 0 : Dim - Rope;
        DataCopy(out[start], value[start], Dim - start);
        Fence<HardEvent::MTE3_MTE2>();
    }

    // Two 20 KiB panels, each holding four INT32 heads, their channel
    // scales (at most FP32), and four BF16 output heads.
    __aicore__ inline uint32_t LoadBatch(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR ws, GM_ADDR weightScale,
                                         uint32_t first, uint32_t count, uint32_t i, uint32_t stop, uint32_t slot)
    {
        const uint32_t row = i / count;
        const uint32_t head = first + i % count;
        uint32_t n = count - i % count;
        n = n < stop - i ? n : stop - i;
        n = n < cfg.tiling.batchHeads ? n : cfg.tiling.batchHeads;
        auto panel = panels[slot * PanelBytes];
        DataCopy(panel.ReinterpretCast<int32_t>(),
                 Global<int32_t>(ws + cfg.tiling.accOffset)[(row * cfg.heads + head) * Dim], n * Dim);
        if (cfg.bf16Scale) {
            DataCopy(panel[8192].ReinterpretCast<bfloat16_t>(), Global<bfloat16_t>(weightScale)[head * Dim], n * Dim);
        } else {
            DataCopy(panel[8192].ReinterpretCast<float>(), Global<float>(weightScale)[head * Dim], n * Dim);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1 + slot);
        return n;
    }

    __aicore__ inline void LoadRows(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR ws, GM_ADDR cosGm, GM_ADDR sinGm,
                                    uint32_t base, uint32_t rows, uint32_t block, uint32_t workers)
    {
        firstRow = rows * block / workers;
        const uint32_t count = CeilDivT(rows * (block + 1), workers) - firstRow;
        // Both Q stages reuse the scratch space after normalization finishes.
        rowScales = scratch.ReinterpretCast<float>();
        auto angles = rowScales[RowCapacity * ScaleStride].ReinterpretCast<bfloat16_t>();
        rowCos = angles[2 * RowCapacity * Rope].ReinterpretCast<float>();
        rowSin = rowCos[RowCapacity * Rope];
        const uint32_t offset = (base + firstRow) * Rope;
        Fence<HardEvent::V_MTE2>();
        DataCopy(rowScales, Global<float>(ws + cfg.tiling.scaleOffset)[firstRow * ScaleStride], count * ScaleStride);
        DataCopy(angles, Global<bfloat16_t>(cosGm)[offset], count * Rope);
        DataCopy(angles[RowCapacity * Rope], Global<bfloat16_t>(sinGm)[offset], count * Rope);
        Fence<HardEvent::MTE2_S>();
        Fence<HardEvent::MTE2_V>();
        Cast(rowCos, angles, RoundMode::CAST_NONE, count * Rope);
        Cast(rowSin, angles[RowCapacity * Rope], RoundMode::CAST_NONE, count * Rope);
        PipeBarrier<PIPE_V>();
        uint64_t even[2] = {0x5555555555555555ULL, 0};
        Muls(rowSin, rowSin, -1.0f, even, static_cast<uint8_t>(count), {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FinishBatch(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR query, uint32_t task,
                                       uint32_t row, uint32_t n, uint32_t slot)
    {
        auto panel = panels[slot * PanelBytes];
        auto output = panel[16384].ReinterpretCast<bfloat16_t>();
        auto weights = panel[8192].ReinterpretCast<float>();
        if (cfg.bf16Scale) {
            Cast(channels, panel[8192].ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n * Dim);
            PipeBarrier<PIPE_V>();
            weights = channels;
        }
        Dequantize(output, panel.ReinterpretCast<int32_t>(), wide, weights, n * Dim);
        // Rotate the rounded BF16 suffix, as in Query. Keep one packed
        // gather for the batch, without crossing head boundaries.
        constexpr uint8_t headStride = Dim * sizeof(bfloat16_t) / 32;
        constexpr uint8_t ropeStride = Rope * sizeof(float) / 32;
        const auto repeats = static_cast<uint8_t>(n);
        Cast(fp, output[Dim - Rope], RoundMode::CAST_NONE, Rope, repeats,
             UnaryRepeatParams(1, 1, ropeStride, headStride));
        PipeBarrier<PIPE_V>();
        Gather(temp, fp, pairs, 0, n * Rope);
        PipeBarrier<PIPE_V>();
        // Reuse all 64 angles across heads, advancing only the data tensors.
        const uint32_t angle = (row - firstRow) * Rope;
        Mul(fp, fp, rowCos[angle], Rope, repeats, {1, 1, 1, ropeStride, ropeStride, 0});
        Mul(temp, temp, rowSin[angle], Rope, repeats, {1, 1, 1, ropeStride, ropeStride, 0});
        PipeBarrier<PIPE_V>();
        Add(fp, fp, temp, n * Rope);
        PipeBarrier<PIPE_V>();
        Cast(output[Dim - Rope], fp, RoundMode::CAST_RINT, Rope, repeats,
             UnaryRepeatParams(1, 1, headStride, ropeStride));
        Fence<HardEvent::V_MTE3>();
        DataCopy(Global<bfloat16_t>(query)[task * Dim], output, n * Dim);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1 + slot);
    }

    __aicore__ inline void BatchRange(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR ws, GM_ADDR weightScale,
                                      GM_ADDR query, uint32_t base, uint32_t first, uint32_t count, uint32_t start,
                                      uint32_t stop)
    {
        if (start >= stop) {
            return;
        }
        uint32_t slot = 0;
        uint32_t previous = MaxRows;
        uint32_t n = LoadBatch(cfg, ws, weightScale, first, count, start, stop, slot);
        uint32_t steps = 0;
        for (uint32_t i = start; i < stop;) {
            uint32_t row = i / count;
            if (previous != row) {
                rowScale = rowScales.GetValue((row - firstRow) * ScaleStride);
                previous = row;
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1 + slot);
            uint32_t next = 0;
            if (cfg.tiling.pingPong && i + n < stop) {
                if (steps) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1 + (slot ^ 1U));
                }
                next = LoadBatch(cfg, ws, weightScale, first, count, i + n, stop, slot ^ 1U);
            }
            FinishBatch(cfg, query, (base + row) * cfg.heads + first + i % count, row, n, slot);
            ++steps;
            i += n;
            if (cfg.tiling.pingPong) {
                slot ^= 1U;
            } else if (i < stop) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                next = LoadBatch(cfg, ws, weightScale, first, count, i, stop, 0);
            }
            n = next;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if (cfg.tiling.pingPong && steps > 1) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
    }

    __aicore__ inline void QueryHeads(const MlaPreprocessDsv41TilingData &cfg, GM_ADDR ws, GM_ADDR weightScale,
                                      GM_ADDR query, GM_ADDR cosGm, GM_ADDR sinGm, uint32_t base, uint32_t rows,
                                      uint32_t first, uint32_t count)
    {
        const uint32_t block = GetBlockIdx();
        const uint32_t workers = cfg.blocks * 2;
        const uint32_t tasks = rows * count;
        const uint32_t start = tasks * block / workers;
        const uint32_t stop = tasks * (block + 1) / workers;
        if (cfg.tiling.batchHeads > 1) {
            BatchRange(cfg, ws, weightScale, query, base, first, count, start, stop);
            return;
        }
        uint32_t previous = rows;
        for (uint32_t i = start; i < stop; ++i) {
            const uint32_t row = i / count;
            const uint32_t task = row * cfg.heads + first + i % count;
            Query(cfg, ws, weightScale, query, cosGm, sinGm, base, task, previous == row);
            previous = row;
        }
    }

public:
    __aicore__ inline void Run(TPipe &pipe, const MlaPreprocessDsv41TilingData &cfg, GM_ADDR qNorm, GM_ADDR kvNorm,
                               GM_ADDR cosGm, GM_ADDR sinGm, GM_ADDR slots, GM_ADDR cache, GM_ADDR weightScale,
                               GM_ADDR latent, GM_ADDR query, GM_ADDR current, GM_ADDR ws)
    {
        Init(pipe, qNorm, kvNorm, cfg.tiling.batchHeads);
        uint32_t block = GetBlockIdx();
        uint32_t workers = cfg.blocks * 2;
        const auto &t = cfg.tiling;
        for (uint32_t base = 0, rows = 0; base < cfg.rows; base += rows) {
            rows = cfg.rows - base < t.tileRows ? cfg.rows - base : t.tileRows;
            if (base == 0) {
                rows = t.firstRows;
            }
            CrossCoreWaitFlag(Projections);
            WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(AllVectors);
            for (uint32_t i = block; i < rows; i += workers) {
                Normalize(Global<bfloat16_t>(ws)[i * Rank], gammaQ, Rank, cfg.eps);
                if (cfg.quant) {
                    Quantize();
                }
                // Scale, INT8 projection input and BF16 latent share one producer fence.
                Fence<HardEvent::V_MTE3>();
                if (cfg.quant) {
                    DataCopy(Global<float>(ws + t.scaleOffset)[i * ScaleStride], scale, ScaleStride);
                    DataCopy(Global<int8_t>(ws + t.quantOffset)[i * Rank], quant, Rank);
                }
                DataCopy(Global<bfloat16_t>(latent)[(base + i) * Rank], value, Rank);
                Fence<HardEvent::MTE3_MTE2>();
            }
            WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(AllVectors);
            CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(Latent);
            if (t.firstHeads) {
                CrossCoreWaitFlag(KvReady);
                WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(AllVectors);
            }
            for (uint32_t i = block; i < rows; i += workers) {
                StoreKv(cfg, ws, cosGm, sinGm, slots, cache, current, base + i, i);
            }
            if (t.firstHeads) {
                if (t.batchHeads > 1) {
                    LoadRows(cfg, ws, cosGm, sinGm, base, rows, block, workers);
                }
                CrossCoreWaitFlag(FirstHeadsReady);
                WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(AllVectors);
                QueryHeads(cfg, ws, weightScale, query, cosGm, sinGm, base, rows, 0, t.firstHeads);
            }
            CrossCoreWaitFlag(Expanded);
            WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(AllVectors);
            if (t.firstHeads) {
                QueryHeads(cfg, ws, weightScale, query, cosGm, sinGm, base, rows, t.firstHeads,
                           cfg.heads - t.firstHeads);
            } else {
                for (uint32_t i = block; i < rows * cfg.heads; i += workers) {
                    Query(cfg, ws, weightScale, query, cosGm, sinGm, base, i);
                }
            }
            if (base + rows < cfg.rows) {
                WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(AllVectors);
                CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(Consumed);
            }
        }
    }
};
}  // namespace Dsv41
