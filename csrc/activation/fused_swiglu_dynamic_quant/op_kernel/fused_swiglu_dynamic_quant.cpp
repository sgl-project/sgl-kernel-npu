// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "fused_swiglu_dynamic_quant_tiling.h"
#include "kernel_operator.h"

namespace {

using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::RoundMode;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::TQue;

constexpr uint32_t kElem2B = sizeof(bfloat16_t);
constexpr uint32_t kF32 = sizeof(float);
constexpr float kScaleFloor = 1e-12f;

__aicore__ inline uint32_t AlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

__aicore__ inline void EnqueueTile2B(TQue<TPosition::VECIN, 2> &que, const GlobalTensor<bfloat16_t> &gBf16,
                                     const GlobalTensor<half> &gFp16, uint64_t offset, uint32_t tile, uint32_t dtype)
{
    if (dtype != 0u) {
        LocalTensor<half> buf = que.AllocTensor<half>();
        AscendC::DataCopy(buf, gFp16[offset], tile);
        que.EnQue(buf);
    } else {
        LocalTensor<bfloat16_t> buf = que.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(buf, gBf16[offset], tile);
        que.EnQue(buf);
    }
}

__aicore__ inline void DequeueCastF32(TQue<TPosition::VECIN, 2> &que, LocalTensor<float> &dst, uint32_t tile,
                                      uint32_t dtype)
{
    if (dtype != 0u) {
        LocalTensor<half> buf = que.DeQue<half>();
        AscendC::Cast(dst, buf, RoundMode::CAST_NONE, tile);
        que.FreeTensor(buf);
    } else {
        LocalTensor<bfloat16_t> buf = que.DeQue<bfloat16_t>();
        AscendC::Cast(dst, buf, RoundMode::CAST_NONE, tile);
        que.FreeTensor(buf);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void sgl_fused_swiglu_dynamic_quant(GM_ADDR gateUpGm, GM_ADDR qOutGm,
                                                                     GM_ADDR scaleOutGm, GM_ADDR workspace,
                                                                     GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::SglFusedSwigluDynamicQuantTilingData);
    GET_TILING_DATA(td, tiling);
    (void)workspace;

    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t rows = td.rows;
    const uint32_t halfWidth = td.halfWidth;
    const uint32_t tile = td.tile;
    if (rows == 0u || halfWidth == 0u || halfWidth > optiling::SWIGLU_QUANT_MAX_HALF_WIDTH ||
        (halfWidth & 127u) != 0u || tile == 0u || (halfWidth % tile) != 0u || core >= rows) {
        return;
    }

    const uint32_t numTiles = halfWidth / tile;
    const uint32_t fullWidth = halfWidth * 2u;

    const uint32_t t2BBytes = AlignUp(tile * kElem2B, 32u);
    const uint32_t tF32Bytes = AlignUp(tile * kF32, 32u);
    const uint32_t actF32Bytes = AlignUp(halfWidth * kF32, 32u);
    const uint32_t rowI8Bytes = AlignUp(halfWidth, 32u);
    const uint32_t rowHalfBytes = AlignUp(halfWidth * kElem2B, 32u);
    const uint32_t guBytes = AlignUp(2u * tile * kF32, 32u);
    const uint32_t scratchABytes = (rowHalfBytes > guBytes) ? rowHalfBytes : guBytes;

    TPipe pipe;
    TQue<TPosition::VECIN, 2> gateQue;
    TQue<TPosition::VECIN, 2> upQue;
    TQue<TPosition::VECOUT, 2> qOutQue;
    TQue<TPosition::VECOUT, 2> scaleQue;
    TBuf<TPosition::VECCALC> actBuf;
    TBuf<TPosition::VECCALC> scratchABuf;
    TBuf<TPosition::VECCALC> maxVecBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> redBuf;

    // Host tiling verifies total UB <= ubSize - 4 KB (e.g. 168.2 KB at halfWidth=14336,
    // 152.2 KB at halfWidth=17408, 176.2 KB at halfWidth=18432 < 192 KB).
    pipe.InitBuffer(gateQue, 2, t2BBytes);
    pipe.InitBuffer(upQue, 2, t2BBytes);
    pipe.InitBuffer(qOutQue, 2, rowI8Bytes);
    pipe.InitBuffer(scaleQue, 2, 32);
    pipe.InitBuffer(actBuf, actF32Bytes);
    pipe.InitBuffer(scratchABuf, scratchABytes);
    pipe.InitBuffer(maxVecBuf, tF32Bytes);
    pipe.InitBuffer(workBuf, tF32Bytes);
    pipe.InitBuffer(redBuf, 128);

    const event_t evVS = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::V_S>());

    GlobalTensor<bfloat16_t> gInBf;
    GlobalTensor<half> gInF16;
    GlobalTensor<int8_t> gQOut;
    GlobalTensor<float> gScaleOut;

    gInBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gateUpGm));
    gInF16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gateUpGm));
    gQOut.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(qOutGm));
    gScaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scaleOutGm));

    LocalTensor<float> act = actBuf.Get<float>();
    LocalTensor<float> gF = scratchABuf.Get<float>();
    LocalTensor<float> uF = gF[tile];
    LocalTensor<half> halfTmp = scratchABuf.Get<half>();
    LocalTensor<float> maxVec = maxVecBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> red = redBuf.Get<float>();

    const AscendC::DataCopyExtParams scaleCopy{1, kF32, 0, 0, 0};

    // Prefetch tile 0 of the first assigned row.
    {
        const uint64_t r0 = static_cast<uint64_t>(core) * fullWidth;
        EnqueueTile2B(gateQue, gInBf, gInF16, r0, tile, td.xDtype);
        EnqueueTile2B(upQue, gInBf, gInF16, r0 + halfWidth, tile, td.xDtype);
    }

    for (uint32_t row = core; row < rows; row += cores) {
        const uint64_t rowBase = static_cast<uint64_t>(row) * fullWidth;
        const uint32_t nextRow = row + cores;
        const bool hasNext = nextRow < rows;

        for (uint32_t t = 0u; t < numTiles; ++t) {
            const uint32_t col = t * tile;
            if (t + 1u < numTiles) {
                const uint64_t nOff = rowBase + static_cast<uint64_t>(t + 1u) * tile;
                EnqueueTile2B(gateQue, gInBf, gInF16, nOff, tile, td.xDtype);
                EnqueueTile2B(upQue, gInBf, gInF16, nOff + halfWidth, tile, td.xDtype);
            } else if (hasNext) {
                const uint64_t nBase = static_cast<uint64_t>(nextRow) * fullWidth;
                EnqueueTile2B(gateQue, gInBf, gInF16, nBase, tile, td.xDtype);
                EnqueueTile2B(upQue, gInBf, gInF16, nBase + halfWidth, tile, td.xDtype);
            }

            DequeueCastF32(gateQue, gF, tile, td.xDtype);
            DequeueCastF32(upQue, uF, tile, td.xDtype);

            // silu(gate) * up = (gate * reciprocal(1 + exp(-gate))) * up.
            AscendC::Muls(work, gF, -1.0f, tile);
            AscendC::Exp(work, work, tile);
            AscendC::Adds(work, work, 1.0f, tile);
            AscendC::Reciprocal(work, work, tile);
            AscendC::Mul(gF, gF, work, tile);
            LocalTensor<float> actSlice = act[col];
            AscendC::Mul(actSlice, gF, uF, tile);

            if (t == 0u) {
                AscendC::Abs(maxVec, actSlice, tile);
            } else {
                AscendC::Abs(work, actSlice, tile);
                AscendC::Max(maxVec, maxVec, work, tile);
            }
        }

        // Single row-wide ReduceMax + single V_S sync across all tiles.
        AscendC::ReduceMax<float>(red, maxVec, work, tile, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);
        const float rowMax = red.GetValue(0);
        const float scale = (rowMax > kScaleFloor) ? (rowMax * (1.0f / 127.0f)) : kScaleFloor;
        const float invScale = (rowMax > kScaleFloor) ? (127.0f / rowMax) : 0.0f;

        {
            LocalTensor<float> sLoc = scaleQue.AllocTensor<float>();
            AscendC::Duplicate(sLoc, scale, 8);
            scaleQue.EnQue(sLoc);
            sLoc = scaleQue.DeQue<float>();
            AscendC::DataCopyPad(gScaleOut[row], sLoc, scaleCopy);
            scaleQue.FreeTensor(sLoc);
        }

        // Single full-row vector quantization + single continuous-DMA DataCopy!
        // scratchABuf was last read by uF in the tile loop above; reuse as halfTmp.
        AscendC::Muls(act, act, invScale, halfWidth);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(halfTmp, act, RoundMode::CAST_RINT, halfWidth);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<int8_t> qLoc = qOutQue.AllocTensor<int8_t>();
        AscendC::Cast(qLoc, halfTmp, RoundMode::CAST_RINT, halfWidth);
        AscendC::PipeBarrier<PIPE_V>();
        qOutQue.EnQue(qLoc);
        qLoc = qOutQue.DeQue<int8_t>();
        AscendC::DataCopy(gQOut[static_cast<uint64_t>(row) * halfWidth], qLoc, halfWidth);
        qOutQue.FreeTensor(qLoc);
    }

    pipe.ReleaseEventID<AscendC::HardEvent::V_S>(evVS);
}
