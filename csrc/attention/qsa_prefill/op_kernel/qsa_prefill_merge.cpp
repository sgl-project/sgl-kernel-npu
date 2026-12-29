// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#include "kernel_operator.h"
#include "qsa_prefill_tiling.h"
using namespace AscendC;
namespace {
constexpr uint32_t kEmbed = 256;
constexpr uint32_t kMaxTailTab = 16384;  // 64 KB UB window for tail positions

template <typename T>
__aicore__ inline void DcciUbPack(const LocalTensor<T> &ub)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    __asm__ __volatile__("" ::: "memory");
    dcci(reinterpret_cast<__ubuf__ void *>(ub.GetPhyAddr()),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_UB));
    __asm__ __volatile__("" ::: "memory");
#else
    (void)ub;
#endif
}

__aicore__ inline void SanitizeBaseOutF32(const AscendC::LocalTensor<float> &ubBaseOut,
                                          const AscendC::LocalTensor<float> &ubLse,
                                          const AscendC::LocalTensor<float> &ubLse64,
                                          const AscendC::LocalTensor<float> &ubLse512,
                                          const AscendC::LocalTensor<uint8_t> &ubMask512,
                                          const AscendC::LocalTensor<float> &ubZero64,
                                          const AscendC::LocalTensor<float> &ubNegBig)
{
    AscendC::Brcb(ubLse64, ubLse, static_cast<uint8_t>(1u), {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(ubLse512, ubLse64, static_cast<uint8_t>(8u), {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar(ubMask512, ubLse512, -1.0e30f, AscendC::CMPMODE::GT, 512u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(ubBaseOut[0u], ubMask512, ubBaseOut[0u], ubZero64, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64u,
                    static_cast<uint8_t>(8u), {1, 1, 1, 32, 32, 0});
    AscendC::Select(ubBaseOut[64u], ubMask512, ubBaseOut[64u], ubZero64, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64u,
                    static_cast<uint8_t>(8u), {1, 1, 1, 32, 32, 0});
    AscendC::Select(ubBaseOut[128u], ubMask512, ubBaseOut[128u], ubZero64, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                    64u, static_cast<uint8_t>(8u), {1, 1, 1, 32, 32, 0});
    AscendC::Select(ubBaseOut[192u], ubMask512, ubBaseOut[192u], ubZero64, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                    64u, static_cast<uint8_t>(8u), {1, 1, 1, 32, 32, 0});
    AscendC::Max(ubLse, ubLse, ubNegBig, 8u);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

extern "C" __global__ __aicore__ void sgl_qsa_prefill_merge(GM_ADDR qPtr, GM_ADDR kPtr, GM_ADDR vPtr, GM_ADDR tablePtr,
                                                            GM_ADDR reqPtr, GM_ADDR baseOutPtr, GM_ADDR lsePtr,
                                                            GM_ADDR outPtr, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(optiling::SglQsaPrefillMergeTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(td, tiling);
    const uint32_t R = td.rows, H = td.heads, KV = td.kvHeads, cap = td.capacity, tableStride = td.stride,
                   base = td.base;
    const float scale = td.scale;
    const uint32_t cores = GetBlockNum(), core = GetBlockIdx();
    constexpr uint32_t kG = 8u;
    constexpr uint32_t kEl = kG * kEmbed;  // 2048
    TPipe pipe;
    TBuf<TPosition::VECCALC> tabBuf, baseOutBuf, qBfBuf, qF32Buf, kvBfBuf, kF32Buf, vF32Buf;
    TBuf<TPosition::VECCALC> prodBuf, workVecBuf, yBfBuf;

    pipe.InitBuffer(tabBuf, kMaxTailTab * sizeof(int32_t));      // 64 KB
    pipe.InitBuffer(baseOutBuf, kEl * sizeof(float));            //  8 KB
    pipe.InitBuffer(qBfBuf, kEl * sizeof(bfloat16_t));           //  4 KB
    pipe.InitBuffer(qF32Buf, kEl * sizeof(float));               //  8 KB
    pipe.InitBuffer(kvBfBuf, 8u * kEmbed * sizeof(bfloat16_t));  //  4 KB
    pipe.InitBuffer(kF32Buf, 4u * kEmbed * sizeof(float));       //  4 KB
    pipe.InitBuffer(vF32Buf, 4u * kEmbed * sizeof(float));       //  4 KB
    pipe.InitBuffer(prodBuf, kG * 256u * sizeof(float));         //  8 KB
    pipe.InitBuffer(
        workVecBuf,
        2048u *
            sizeof(
                float));  //  8 KB (lse, logits, peak, expIn/Out, denom, one, invD, w, brcb, lse64/512, mask512, zero64)
    pipe.InitBuffer(yBfBuf, 2u * kEl * sizeof(bfloat16_t));  //  8 KB (double-buffered MTE3!)

    GlobalTensor<bfloat16_t> gQ, gK, gV, gY;
    GlobalTensor<float> gBaseOut, gLse;
    GlobalTensor<int32_t> gTable;
    GlobalTensor<int64_t> gReq;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qPtr));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kPtr));
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vPtr));
    gY.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(outPtr));
    gBaseOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(baseOutPtr));
    gLse.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lsePtr));
    gTable.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tablePtr));
    gReq.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(reqPtr));
    __asm__ __volatile__("" ::: "memory");
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        gReq);
    __asm__ __volatile__("" ::: "memory");

    LocalTensor<int32_t> ubTab = tabBuf.Get<int32_t>();
    LocalTensor<float> ubBaseOut = baseOutBuf.Get<float>();
    LocalTensor<bfloat16_t> ubQBf = qBfBuf.Get<bfloat16_t>();
    LocalTensor<float> ubQF32 = qF32Buf.Get<float>();
    LocalTensor<bfloat16_t> ubKVBf = kvBfBuf.Get<bfloat16_t>();
    LocalTensor<float> ubKF32 = kF32Buf.Get<float>();
    LocalTensor<float> ubVF32 = vF32Buf.Get<float>();
    LocalTensor<float> ubProd = prodBuf.Get<float>();
    LocalTensor<float> ubWork = workVecBuf.Get<float>();
    LocalTensor<bfloat16_t> ubYBfAll = yBfBuf.Get<bfloat16_t>();

    LocalTensor<float> ubLse = ubWork[0u];                                      // 32 floats
    LocalTensor<float> ubLogits = ubWork[32u];                                  // 32 floats (3 x 8)
    LocalTensor<float> ubPeak = ubWork[64u];                                    // 32 floats
    LocalTensor<float> ubExpIn = ubWork[96u];                                   // 32 floats (4 x 8)
    LocalTensor<float> ubExpOut = ubWork[128u];                                 // 32 floats (4 x 8)
    LocalTensor<float> ubDenom = ubWork[160u];                                  // 32 floats
    LocalTensor<float> ubOne = ubWork[192u];                                    // 32 floats
    LocalTensor<float> ubInvD = ubWork[224u];                                   // 32 floats
    LocalTensor<float> ubW = ubWork[256u];                                      // 32 floats (4 x 8)
    LocalTensor<float> ubBrcb = ubWork[288u];                                   // 256 floats (32 x 8)
    LocalTensor<float> ubLse64 = ubWork[544u];                                  // 64 floats
    LocalTensor<float> ubLse512 = ubWork[608u];                                 // 512 floats
    LocalTensor<uint8_t> ubMask512 = ubWork[1120u].ReinterpretCast<uint8_t>();  // 64 bytes = 512 bits
    LocalTensor<float> ubZero64 = ubWork[1152u];                                // 64 floats (zeros for Select)
    LocalTensor<float> ubNegBig = ubWork[1216u];  // 8 floats (-1e30f for lse sanitization)

    AscendC::Duplicate<float>(ubOne, 1.0f, 32u);
    AscendC::Duplicate<float>(ubZero64, 0.0f, 64u);
    AscendC::Duplicate<float>(ubNegBig, -1.0e30f, 8u);
    AscendC::PipeBarrier<PIPE_V>();

    const uint64_t request = static_cast<uint64_t>(gReq.GetValue(0));
    const uint32_t length = request <= td.maxTableRow ? td.length : 0;
    const uint64_t tableOffset = length ? request * tableStride : 0;
    const AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

    uint32_t winStart = static_cast<uint32_t>(base) & ~7u;
    uint32_t winLen = 0u;
    bool usedTab = false;
    if (winStart < length) {
        winLen = length - winStart;
        if (winLen > kMaxTailTab) winLen = kMaxTailTab;
        AscendC::DataCopyPad(ubTab, gTable[tableOffset + winStart], AscendC::DataCopyExtParams{1, winLen * 4u, 0, 0, 0},
                             padI32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        DcciUbPack(ubTab);
        usedTab = true;
    }
    const __ubuf__ int32_t *tabPtr = reinterpret_cast<const __ubuf__ int32_t *>(ubTab.GetPhyAddr());

    const uint32_t numGroups4 = (R + 3u) >> 2u;
    const uint32_t totalGTasks = numGroups4 * KV;
    bool yInFlight[2] = {false, false};
    uint32_t yStep = 0u;

    for (uint32_t gt = core; gt < totalGTasks; gt += cores) {
        const uint32_t g4 = gt / KV;
        const uint32_t kv = gt % KV;
        const uint32_t rStart = g4 << 2u;
        const uint32_t rEnd = (rStart + 4u < R) ? (rStart + 4u) : R;
        const uint32_t headStart = kv * kG;

        // Resolve the 3 shared tail slots for this 4-row block once.
        const uint32_t tailStart = static_cast<uint32_t>(base) + rStart;
        int32_t slots3[3] = {-1, -1, -1};
        uint32_t maxValidTail = 0u;
        const uint32_t maxSub = (rEnd - rStart < 3u) ? (rEnd - rStart) : 3u;
        for (uint32_t t = 0u; t < maxSub; ++t) {
            const uint32_t pos = tailStart + t;
            if (pos < length) {
                if (pos < winStart || pos >= winStart + winLen) {
                    if (usedTab) {
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    }
                    winStart = pos & ~255u;
                    winLen = length - winStart;
                    if (winLen > kMaxTailTab) winLen = kMaxTailTab;
                    AscendC::DataCopyPad(ubTab, gTable[tableOffset + winStart],
                                         AscendC::DataCopyExtParams{1, winLen * 4u, 0, 0, 0}, padI32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    DcciUbPack(ubTab);
                    usedTab = true;
                }
                const int32_t sl = tabPtr[pos - winStart];
                if (sl >= 0 && static_cast<uint32_t>(sl) < cap) {
                    slots3[t] = sl;
                    maxValidTail = t + 1u;
                }
            }
        }

        // Load & Cast all 3 shared K/V vectors once for the entire 4-row block.
        if (maxValidTail > 0u) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            for (uint32_t t = 0u; t < maxValidTail; ++t) {
                if (slots3[t] >= 0) {
                    const uint64_t kvOff = (static_cast<uint64_t>(slots3[t]) * KV + kv) * kEmbed;
                    AscendC::DataCopy(ubKVBf[t * kEmbed], gK[kvOff], kEmbed);
                    AscendC::DataCopy(ubKVBf[(4u + t) * kEmbed], gV[kvOff], kEmbed);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            for (uint32_t t = 0u; t < maxValidTail; ++t) {
                if (slots3[t] >= 0) {
                    AscendC::Cast(ubKF32[t * kEmbed], ubKVBf[t * kEmbed], AscendC::RoundMode::CAST_NONE, kEmbed);
                    AscendC::Cast(ubVF32[t * kEmbed], ubKVBf[(4u + t) * kEmbed], AscendC::RoundMode::CAST_NONE, kEmbed);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (uint32_t row = rStart; row < rEnd; ++row) {
            const uint32_t sub = row - rStart;
            const uint32_t rem = (sub + 1u) & 3u;
            const uint64_t offBase = static_cast<uint64_t>(row >> 4u) * (16u * H) +
                                     static_cast<uint64_t>(kv) * (16u * kG) + static_cast<uint64_t>(row & 15u) * kG;
            const uint64_t qyOff = (static_cast<uint64_t>(row) * H + headStart) * kEmbed;

            // Count contiguous valid tail tokens for this row (usually == rem)
            uint32_t vIdx[3];
            uint32_t validCnt = 0u;
            for (uint32_t t = 0u; t < rem; ++t) {
                if (slots3[t] >= 0) vIdx[validCnt++] = t;
            }

            if (validCnt == 0u) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(ubBaseOut, gBaseOut[offBase * kEmbed], kEl);
                AscendC::DataCopy(ubLse, gLse[offBase], kG);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                SanitizeBaseOutF32(ubBaseOut, ubLse, ubLse64, ubLse512, ubMask512, ubZero64, ubNegBig);

                const uint32_t yb = yStep & 1u;
                const AscendC::TEventID yEv = (yb == 0u) ? EVENT_ID2 : EVENT_ID3;
                if (yInFlight[yb]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(yEv);
                    yInFlight[yb] = false;
                }
                AscendC::Cast(ubYBfAll[yb * kEl], ubBaseOut, AscendC::RoundMode::CAST_RINT, kEl);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(yEv);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(yEv);
                AscendC::DataCopy(gY[qyOff], ubYBfAll[yb * kEl], kEl);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(yEv);
                yInFlight[yb] = true;
                ++yStep;
                continue;
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(ubQBf, gQ[qyOff], kEl);
            AscendC::DataCopy(ubBaseOut, gBaseOut[offBase * kEmbed], kEl);
            AscendC::DataCopy(ubLse, gLse[offBase], kG);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(ubQF32, ubQBf, AscendC::RoundMode::CAST_NONE, kEl);
            SanitizeBaseOutF32(ubBaseOut, ubLse, ubLse64, ubLse512, ubMask512, ubZero64, ubNegBig);
            // Vectorized 256-dim dot product: 4 Muls back-to-back (0 barriers!), fold 256->64, 1 WholeReduceSum.
            // Preserves exact ((s0+s1)+(s2+s3))*scale summation order with 5 fewer PipeBarriers per tail token.
            for (uint32_t i = 0u; i < validCnt; ++i) {
                const uint32_t kOff = vIdx[i] * kEmbed;
                AscendC::SetMaskNorm();
                AscendC::SetVectorMask<float>(0, 0xffffffffffffffffULL);
                AscendC::Mul<float, false>(ubProd[0u], ubQF32[0u], ubKF32[kOff + 0u], AscendC::MASK_PLACEHOLDER, kG,
                                           {1, 1, 1, 32, 32, 0});
                AscendC::Mul<float, false>(ubProd[64u], ubQF32[64u], ubKF32[kOff + 64u], AscendC::MASK_PLACEHOLDER, kG,
                                           {1, 1, 1, 32, 32, 0});
                AscendC::Mul<float, false>(ubProd[128u], ubQF32[128u], ubKF32[kOff + 128u], AscendC::MASK_PLACEHOLDER,
                                           kG, {1, 1, 1, 32, 32, 0});
                AscendC::Mul<float, false>(ubProd[192u], ubQF32[192u], ubKF32[kOff + 192u], AscendC::MASK_PLACEHOLDER,
                                           kG, {1, 1, 1, 32, 32, 0});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(ubProd[0u], ubProd[0u], ubProd[64u], AscendC::MASK_PLACEHOLDER, kG,
                                           {1, 1, 1, 32, 32, 32});
                AscendC::Add<float, false>(ubProd[128u], ubProd[128u], ubProd[192u], AscendC::MASK_PLACEHOLDER, kG,
                                           {1, 1, 1, 32, 32, 32});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(ubProd[0u], ubProd[0u], ubProd[128u], AscendC::MASK_PLACEHOLDER, kG,
                                           {1, 1, 1, 32, 32, 32});
                AscendC::ResetMask();
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(ubLogits[i * kG], ubProd[0u], 64, static_cast<int32_t>(kG), 1, 1, 32);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Muls(ubLogits, ubLogits, scale, 32u);
            AscendC::PipeBarrier<PIPE_V>();

            // Merge the base and valid tail tokens on the vector pipeline.
            AscendC::Max(ubPeak, ubLse, ubLogits[0u], kG);
            AscendC::PipeBarrier<PIPE_V>();
            if (validCnt >= 2u) {
                AscendC::Max(ubPeak, ubPeak, ubLogits[8u], kG);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (validCnt >= 3u) {
                AscendC::Max(ubPeak, ubPeak, ubLogits[16u], kG);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Sub(ubExpIn[0u], ubLse, ubPeak, kG);
            AscendC::Sub(ubExpIn[8u], ubLogits[0u], ubPeak, kG);
            if (validCnt >= 2u) AscendC::Sub(ubExpIn[16u], ubLogits[8u], ubPeak, kG);
            if (validCnt >= 3u) AscendC::Sub(ubExpIn[24u], ubLogits[16u], ubPeak, kG);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Exp(ubExpOut, ubExpIn, (validCnt + 1u) * kG);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(ubDenom, ubExpOut[0u], ubExpOut[8u], kG);
            AscendC::PipeBarrier<PIPE_V>();
            if (validCnt >= 2u) {
                AscendC::Add(ubDenom, ubDenom, ubExpOut[16u], kG);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (validCnt >= 3u) {
                AscendC::Add(ubDenom, ubDenom, ubExpOut[24u], kG);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Div(ubInvD, ubOne, ubDenom, kG);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t i = 0u; i <= validCnt; ++i) {
                AscendC::Mul(ubW[i * kG], ubExpOut[i * kG], ubInvD, kG);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Brcb(ubBrcb, ubW, static_cast<uint8_t>(validCnt + 1u), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<float>(0, 0xffffffffffffffffULL);
            AscendC::Mul<float, false>(ubBaseOut[0u], ubBaseOut[0u], ubBrcb[0u], AscendC::MASK_PLACEHOLDER, kG,
                                       {1, 1, 0, 32, 32, 1});
            AscendC::Mul<float, false>(ubBaseOut[64u], ubBaseOut[64u], ubBrcb[0u], AscendC::MASK_PLACEHOLDER, kG,
                                       {1, 1, 0, 32, 32, 1});
            AscendC::Mul<float, false>(ubBaseOut[128u], ubBaseOut[128u], ubBrcb[0u], AscendC::MASK_PLACEHOLDER, kG,
                                       {1, 1, 0, 32, 32, 1});
            AscendC::Mul<float, false>(ubBaseOut[192u], ubBaseOut[192u], ubBrcb[0u], AscendC::MASK_PLACEHOLDER, kG,
                                       {1, 1, 0, 32, 32, 1});
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t i = 0u; i < validCnt; ++i) {
                const uint32_t vOff = vIdx[i] * kEmbed;
                const uint32_t bOff = (i + 1u) * 64u;
                AscendC::MulAddDst<float, float, false>(ubBaseOut[0u], ubBrcb[bOff], ubVF32[vOff + 0u],
                                                        AscendC::MASK_PLACEHOLDER, kG, {1, 0, 1, 32, 1, 0});
                AscendC::MulAddDst<float, float, false>(ubBaseOut[64u], ubBrcb[bOff], ubVF32[vOff + 64u],
                                                        AscendC::MASK_PLACEHOLDER, kG, {1, 0, 1, 32, 1, 0});
                AscendC::MulAddDst<float, float, false>(ubBaseOut[128u], ubBrcb[bOff], ubVF32[vOff + 128u],
                                                        AscendC::MASK_PLACEHOLDER, kG, {1, 0, 1, 32, 1, 0});
                AscendC::MulAddDst<float, float, false>(ubBaseOut[192u], ubBrcb[bOff], ubVF32[vOff + 192u],
                                                        AscendC::MASK_PLACEHOLDER, kG, {1, 0, 1, 32, 1, 0});
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::ResetMask();

            const uint32_t yb = yStep & 1u;
            const AscendC::TEventID yEv = (yb == 0u) ? EVENT_ID2 : EVENT_ID3;
            if (yInFlight[yb]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(yEv);
                yInFlight[yb] = false;
            }
            AscendC::Cast(ubYBfAll[yb * kEl], ubBaseOut, AscendC::RoundMode::CAST_RINT, kEl);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(yEv);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(yEv);
            AscendC::DataCopy(gY[qyOff], ubYBfAll[yb * kEl], kEl);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(yEv);
            yInFlight[yb] = true;
            ++yStep;
        }
    }
    if (yInFlight[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    if (yInFlight[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
}
