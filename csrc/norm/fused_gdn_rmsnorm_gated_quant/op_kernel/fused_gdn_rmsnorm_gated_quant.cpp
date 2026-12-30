// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "fused_gdn_rmsnorm_gated_quant_tiling.h"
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

__aicore__ inline void EnqueueRow2B(TQue<TPosition::VECIN, 2> &que, const GlobalTensor<bfloat16_t> &gBf16,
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

extern "C" __global__ __aicore__ void sgl_fused_gdn_rmsnorm_gated_quant(GM_ADDR xGm, GM_ADDR zGm, GM_ADDR wGm,
                                                                        GM_ADDR qOutGm, GM_ADDR scaleOutGm,
                                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::SglFusedGdnRmsnormGatedQuantTilingData);
    GET_TILING_DATA(td, tiling);
    (void)workspace;

    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t core = AscendC::GetBlockIdx();
    constexpr uint32_t kHeadDim = optiling::GDN_NORM_HEAD_DIM;
    if (td.rows == 0u || td.numHeads < 2u || td.numHeads > optiling::GDN_NORM_MAX_HEADS || (td.numHeads & 1u) != 0u ||
        (td.xRowStride & 15u) != 0u || (td.zRowStride & 15u) != 0u || core >= td.rows) {
        return;
    }

    const uint32_t width = td.numHeads * kHeadDim;
    const uint32_t w2BBytes = AlignUp(width * kElem2B, 32u);
    const uint32_t wI8Bytes = AlignUp(width, 32u);
    const uint32_t wF32Bytes = AlignUp(width * kF32, 32u);

    TPipe pipe;
    TQue<TPosition::VECIN, 2> xQue;
    TQue<TPosition::VECIN, 2> zQue;
    TQue<TPosition::VECOUT, 2> qOutQue;
    TQue<TPosition::VECOUT, 2> scaleQue;
    TBuf<TPosition::VECCALC> wTileBuf;
    TBuf<TPosition::VECCALC> xFBuf;
    TBuf<TPosition::VECCALC> zFBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> headSumBuf;
    TBuf<TPosition::VECCALC> onesBuf;
    TBuf<TPosition::VECCALC> redBuf;

    // Max UB footprint at numHeads=48, headDim=128 (width=6144):
    // 24 KB (xQue) + 24 KB (zQue) + 12 KB (qOutQue) + 64 B (scaleQue) +
    // 4 * 24 KB (wTile/xF/zF/work) + 640 B = 156.7 KB < 192 KB.
    pipe.InitBuffer(xQue, 2, w2BBytes);
    pipe.InitBuffer(zQue, 2, w2BBytes);
    pipe.InitBuffer(qOutQue, 2, wI8Bytes);
    pipe.InitBuffer(scaleQue, 2, 32);
    pipe.InitBuffer(wTileBuf, wF32Bytes);
    pipe.InitBuffer(xFBuf, wF32Bytes);
    pipe.InitBuffer(zFBuf, wF32Bytes);
    pipe.InitBuffer(workBuf, wF32Bytes);
    pipe.InitBuffer(headSumBuf, 256);
    pipe.InitBuffer(onesBuf, 256);
    pipe.InitBuffer(redBuf, 128);

    const event_t evMte2V = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
    const event_t evVS = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::V_S>());

    GlobalTensor<bfloat16_t> gXbf;
    GlobalTensor<half> gXf16;
    GlobalTensor<bfloat16_t> gZbf;
    GlobalTensor<half> gZf16;
    GlobalTensor<bfloat16_t> gWbf;
    GlobalTensor<half> gWf16;
    GlobalTensor<float> gWf32;
    GlobalTensor<int8_t> gQOut;
    GlobalTensor<float> gScaleOut;

    gXbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(xGm));
    gXf16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(xGm));
    gZbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(zGm));
    gZf16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(zGm));
    gWbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wGm));
    gWf16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wGm));
    gWf32.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wGm));
    gQOut.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(qOutGm));
    gScaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scaleOutGm));

    LocalTensor<float> wTile = wTileBuf.Get<float>();
    LocalTensor<float> xF = xFBuf.Get<float>();
    LocalTensor<float> zF = zFBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<half> halfTmp = workBuf.Get<half>();
    LocalTensor<bfloat16_t> bfTmp = workBuf.Get<bfloat16_t>();
    LocalTensor<float> headSum = headSumBuf.Get<float>();
    LocalTensor<float> ones64 = onesBuf.Get<float>();
    LocalTensor<float> red = redBuf.Get<float>();

    AscendC::Duplicate(ones64, 1.0f, 64);
    AscendC::Duplicate(headSum, 0.0f, 64);

    // Preload shared per-head weight[128] once into UB and replicate across numHeads.
    if (td.wDtype == 2u) {
        AscendC::DataCopy(wTile, gWf32, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
    } else if (td.wDtype == 1u) {
        AscendC::DataCopy(halfTmp, gWf16, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
        AscendC::Cast(wTile, halfTmp, RoundMode::CAST_NONE, kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        AscendC::DataCopy(bfTmp, gWbf, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMte2V);
        AscendC::Cast(wTile, bfTmp, RoundMode::CAST_NONE, kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
    }
    for (uint32_t h = 1u; h < td.numHeads; ++h) {
        AscendC::Adds(wTile[h * kHeadDim], wTile, 0.0f, kHeadDim);
    }
    AscendC::PipeBarrier<PIPE_V>();

    const AscendC::DataCopyExtParams scaleCopy{1, kF32, 0, 0, 0};
    constexpr float invHeadDim = 1.0f / 128.0f;
    const bool hasInScale = (td.inScale != 1.0f);

    // Prefetch first assigned row.
    EnqueueRow2B(xQue, gXbf, gXf16, static_cast<uint64_t>(core) * td.xRowStride, width, td.xDtype);
    EnqueueRow2B(zQue, gZbf, gZf16, static_cast<uint64_t>(core) * td.zRowStride, width, td.zDtype);

    for (uint32_t row = core; row < td.rows; row += cores) {
        const uint32_t nextRow = row + cores;
        if (nextRow < td.rows) {
            EnqueueRow2B(xQue, gXbf, gXf16, static_cast<uint64_t>(nextRow) * td.xRowStride, width, td.xDtype);
            EnqueueRow2B(zQue, gZbf, gZf16, static_cast<uint64_t>(nextRow) * td.zRowStride, width, td.zDtype);
        }

        DequeueCastF32(xQue, xF, width, td.xDtype);
        DequeueCastF32(zQue, zF, width, td.zDtype);

        if (hasInScale) {
            AscendC::Muls(xF, xF, td.inScale, width);
        }

        // Vectorized per-head RMSNorm across numHeads x 128 using BlockReduceSum +
        // WholeReduceSum + hardware Brcb + 2 strided Mul passes (zero per-head V_S sync).
        AscendC::Mul(work, xF, xF, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float>(work, work, td.numHeads * 2u, 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(headSum, work, 16, td.numHeads, 1, 1, 2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(headSum, headSum, invHeadDim, 64);
        AscendC::Adds(headSum, headSum, td.eps, 64);
        AscendC::Sqrt(headSum, headSum, 64);
        AscendC::Div(headSum, ones64, headSum, 64);
        AscendC::PipeBarrier<PIPE_V>();

        const uint8_t brcbReps = static_cast<uint8_t>((td.numHeads + 7u) >> 3);
        AscendC::Brcb(work, headSum, brcbReps, AscendC::BrcbRepeatParams(1u, 8u));
        AscendC::PipeBarrier<PIPE_V>();
        const AscendC::BinaryRepeatParams headMulParams(1u, 1u, 0u, 16u, 16u, 1u);
        AscendC::Mul(xF, xF, work, 64u, static_cast<uint8_t>(td.numHeads), headMulParams);
        AscendC::Mul(xF[64], xF[64], work, 64u, static_cast<uint8_t>(td.numHeads), headMulParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xF, xF, wTile, width);

        // Apply gate activation: sigmoid(z) or swish/silu(z) = z * sigmoid(z).
        if (td.isSigmoid != 0u) {
            AscendC::Muls(zF, zF, -1.0f, width);
            AscendC::Exp(zF, zF, width);
            AscendC::Adds(zF, zF, 1.0f, width);
            AscendC::Reciprocal(zF, zF, width);
            AscendC::Mul(xF, xF, zF, width);
        } else {
            AscendC::Muls(work, zF, -1.0f, width);
            AscendC::Exp(work, work, width);
            AscendC::Adds(work, work, 1.0f, width);
            AscendC::Reciprocal(work, work, width);
            AscendC::Mul(work, zF, work, width);
            AscendC::Mul(xF, xF, work, width);
        }

        // Per-row dynamic symmetric INT8 quantization directly in UB.
        AscendC::Abs(zF, xF, width);
        AscendC::ReduceMax<float>(red, zF, work, width, false);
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

        AscendC::Muls(xF, xF, invScale, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(halfTmp, xF, RoundMode::CAST_RINT, width);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<int8_t> qLoc = qOutQue.AllocTensor<int8_t>();
        AscendC::Cast(qLoc, halfTmp, RoundMode::CAST_RINT, width);
        qOutQue.EnQue(qLoc);
        qLoc = qOutQue.DeQue<int8_t>();
        AscendC::DataCopy(gQOut[static_cast<uint64_t>(row) * width], qLoc, width);
        qOutQue.FreeTensor(qLoc);
    }

    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(evMte2V);
    pipe.ReleaseEventID<AscendC::HardEvent::V_S>(evVS);
}
