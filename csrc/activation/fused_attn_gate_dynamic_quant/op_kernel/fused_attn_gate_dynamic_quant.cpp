// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "fused_attn_gate_dynamic_quant_tiling.h"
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

__aicore__ inline void EnqueueAttnRow(TQue<TPosition::VECIN, 2> &que, const GlobalTensor<bfloat16_t> &gBf16,
                                      const GlobalTensor<half> &gFp16, uint64_t offset, uint32_t width, uint32_t dtype)
{
    if (dtype != 0u) {
        LocalTensor<half> buf = que.AllocTensor<half>();
        AscendC::DataCopy(buf, gFp16[offset], width);
        que.EnQue(buf);
    } else {
        LocalTensor<bfloat16_t> buf = que.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(buf, gBf16[offset], width);
        que.EnQue(buf);
    }
}

__aicore__ inline void EnqueueGateRow(TQue<TPosition::VECIN, 2> &que, const GlobalTensor<bfloat16_t> &gBf16,
                                      const GlobalTensor<half> &gFp16, uint64_t offset, uint32_t width, bool contigGate,
                                      const AscendC::DataCopyParams &stridedCp, uint32_t dtype)
{
    if (dtype != 0u) {
        LocalTensor<half> buf = que.AllocTensor<half>();
        if (contigGate) {
            AscendC::DataCopy(buf, gFp16[offset], width);
        } else {
            AscendC::DataCopy(buf, gFp16[offset], stridedCp);
        }
        que.EnQue(buf);
    } else {
        LocalTensor<bfloat16_t> buf = que.AllocTensor<bfloat16_t>();
        if (contigGate) {
            AscendC::DataCopy(buf, gBf16[offset], width);
        } else {
            AscendC::DataCopy(buf, gBf16[offset], stridedCp);
        }
        que.EnQue(buf);
    }
}

__aicore__ inline void DequeueCastF32(TQue<TPosition::VECIN, 2> &que, LocalTensor<float> &dst, uint32_t width,
                                      uint32_t dtype)
{
    if (dtype != 0u) {
        LocalTensor<half> buf = que.DeQue<half>();
        AscendC::Cast(dst, buf, RoundMode::CAST_NONE, width);
        que.FreeTensor(buf);
    } else {
        LocalTensor<bfloat16_t> buf = que.DeQue<bfloat16_t>();
        AscendC::Cast(dst, buf, RoundMode::CAST_NONE, width);
        que.FreeTensor(buf);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void sgl_fused_attn_gate_dynamic_quant(GM_ADDR attnGm, GM_ADDR gateGm, GM_ADDR qOutGm,
                                                                        GM_ADDR scaleOutGm, GM_ADDR workspace,
                                                                        GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::SglFusedAttnGateDynamicQuantTilingData);
    GET_TILING_DATA(td, tiling);
    (void)workspace;

    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t width = td.numHeads * td.headDim;
    if (td.rows == 0u || td.numHeads == 0u || td.headDim == 0u || width > optiling::ATTN_GATE_MAX_WIDTH ||
        (width & 31u) != 0u || (td.headDim & 15u) != 0u || td.gateHeadStride < td.headDim ||
        (td.gateHeadStride & 15u) != 0u || (td.gateRowStride & 15u) != 0u || core >= td.rows) {
        return;
    }

    const uint32_t w2BBytes = AlignUp(width * kElem2B, 32u);
    const uint32_t wI8Bytes = AlignUp(width, 32u);
    const uint32_t wF32Bytes = AlignUp(width * kF32, 32u);
    const bool contigGate = (td.gateHeadStride == td.headDim) && (td.gateRowStride == width);
    // DataCopyParams counts 32-byte blocks (16 2-byte elements per block).
    const uint16_t headBlocks = static_cast<uint16_t>(td.headDim >> 4);
    const uint16_t headGapBlocks = static_cast<uint16_t>((td.gateHeadStride - td.headDim) >> 4);
    const AscendC::DataCopyParams stridedGateCp(static_cast<uint16_t>(td.numHeads), headBlocks, headGapBlocks, 0u);

    TPipe pipe;
    TQue<TPosition::VECIN, 2> attnQue;
    TQue<TPosition::VECIN, 2> gateQue;
    TQue<TPosition::VECOUT, 2> qOutQue;
    TQue<TPosition::VECOUT, 2> scaleQue;
    TBuf<TPosition::VECCALC> attnBuf;
    TBuf<TPosition::VECCALC> gateBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> redBuf;

    // Max UB footprint at width=8192:
    // 32 KB (attnQue) + 32 KB (gateQue) + 16 KB (qOutQue) + 64 B (scaleQue) +
    // 3 * 32 KB (attn/gate/work) + 128 B = 176.2 KB < 192 KB.
    pipe.InitBuffer(attnQue, 2, w2BBytes);
    pipe.InitBuffer(gateQue, 2, w2BBytes);
    pipe.InitBuffer(qOutQue, 2, wI8Bytes);
    pipe.InitBuffer(scaleQue, 2, 32);
    pipe.InitBuffer(attnBuf, wF32Bytes);
    pipe.InitBuffer(gateBuf, wF32Bytes);
    pipe.InitBuffer(workBuf, wF32Bytes);
    pipe.InitBuffer(redBuf, 128);

    const event_t evVS = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::V_S>());

    GlobalTensor<bfloat16_t> gAttnBf;
    GlobalTensor<half> gAttnF16;
    GlobalTensor<bfloat16_t> gGateBf;
    GlobalTensor<half> gGateF16;
    GlobalTensor<int8_t> gQOut;
    GlobalTensor<float> gScaleOut;

    gAttnBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnGm));
    gAttnF16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(attnGm));
    gGateBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gateGm));
    gGateF16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gateGm));
    gQOut.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(qOutGm));
    gScaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scaleOutGm));

    LocalTensor<float> attnF = attnBuf.Get<float>();
    LocalTensor<float> gateF = gateBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<half> halfTmp = workBuf.Get<half>();
    LocalTensor<float> red = redBuf.Get<float>();

    const AscendC::DataCopyExtParams scaleCopy{1, kF32, 0, 0, 0};

    // Prefetch first assigned row.
    EnqueueAttnRow(attnQue, gAttnBf, gAttnF16, static_cast<uint64_t>(core) * width, width, td.attnDtype);
    EnqueueGateRow(gateQue, gGateBf, gGateF16, static_cast<uint64_t>(core) * td.gateRowStride, width, contigGate,
                   stridedGateCp, td.gateDtype);

    for (uint32_t row = core; row < td.rows; row += cores) {
        const uint32_t nextRow = row + cores;
        if (nextRow < td.rows) {
            EnqueueAttnRow(attnQue, gAttnBf, gAttnF16, static_cast<uint64_t>(nextRow) * width, width, td.attnDtype);
            EnqueueGateRow(gateQue, gGateBf, gGateF16, static_cast<uint64_t>(nextRow) * td.gateRowStride, width,
                           contigGate, stridedGateCp, td.gateDtype);
        }

        DequeueCastF32(attnQue, attnF, width, td.attnDtype);
        DequeueCastF32(gateQue, gateF, width, td.gateDtype);

        // attn_out * sigmoid(gate) in FP32.
        AscendC::Muls(gateF, gateF, -1.0f, width);
        AscendC::Exp(gateF, gateF, width);
        AscendC::Adds(gateF, gateF, 1.0f, width);
        AscendC::Reciprocal(gateF, gateF, width);
        AscendC::Mul(attnF, attnF, gateF, width);

        // Per-row dynamic symmetric INT8 quantization.
        AscendC::Abs(gateF, attnF, width);
        AscendC::ReduceMax<float>(red, gateF, work, width, false);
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

        AscendC::Muls(attnF, attnF, invScale, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(halfTmp, attnF, RoundMode::CAST_RINT, width);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<int8_t> qLoc = qOutQue.AllocTensor<int8_t>();
        AscendC::Cast(qLoc, halfTmp, RoundMode::CAST_RINT, width);
        qOutQue.EnQue(qLoc);
        qLoc = qOutQue.DeQue<int8_t>();
        AscendC::DataCopy(gQOut[static_cast<uint64_t>(row) * width], qLoc, width);
        qOutQue.FreeTensor(qLoc);
    }

    pipe.ReleaseEventID<AscendC::HardEvent::V_S>(evVS);
}
