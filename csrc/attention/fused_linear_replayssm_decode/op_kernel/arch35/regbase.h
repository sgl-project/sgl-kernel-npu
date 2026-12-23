// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "kernel_operator.h"

namespace ReplaySsmArch35Regbase {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t kVecF32 = VECTOR_REG_WIDTH / sizeof(float);       // 64
constexpr uint32_t kVecBf16 = VECTOR_REG_WIDTH / sizeof(bfloat16_t); // 128

constexpr CastTrait ctBf16ToFp32Zero = {
    RegLayout::ZERO,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};
constexpr CastTrait ctBf16ToFp32One = {
    RegLayout::ONE,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};
constexpr CastTrait ctFp32ToBf16One = {
    RegLayout::ONE,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr CastTrait ctFp32ToBf16Zero = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr CastTrait ctFp32ToBf16ZeroOnly = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// dst[r] = sum_{c=0..alignK-1} mat[r * alignK + c] * vec[c], for alignK in {64, 128}.
__aicore__ inline void RowDotRegbase(LocalTensor<float> &dst, const LocalTensor<float> &mat,
                                     const LocalTensor<float> &vec, uint32_t rows, uint32_t alignK)
{
    __ubuf__ float *dstAddr = (__ubuf__ float *)dst.GetPhyAddr();
    __ubuf__ float *matAddr = (__ubuf__ float *)mat.GetPhyAddr();
    __ubuf__ float *vecAddr = (__ubuf__ float *)vec.GetPhyAddr();

    if (alignK == 128U) {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> v0;
            RegTensor<float> v1;
            RegTensor<float> m0;
            RegTensor<float> m1;
            RegTensor<float> acc;
            RegTensor<float> sumReg;
            DataCopy(v0, vecAddr);
            DataCopy(v1, vecAddr + kVecF32);
            for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
                __ubuf__ float *rowPtr = matAddr + static_cast<uint32_t>(r) * 128U;
                DataCopy(m0, rowPtr);
                DataCopy(m1, rowPtr + kVecF32);
                Mul(acc, m0, v0, maskF32);
                Mula(acc, m1, v1, maskF32);
                ReduceSum(sumReg, acc, maskF32);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + r, sumReg, maskF32);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> v0;
            RegTensor<float> m0;
            RegTensor<float> acc;
            RegTensor<float> sumReg;
            DataCopy(v0, vecAddr);
            for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
                DataCopy(m0, matAddr + static_cast<uint32_t>(r) * kVecF32);
                Mul(acc, m0, v0, maskF32);
                ReduceSum(sumReg, acc, maskF32);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + r, sumReg, maskF32);
            }
        }
    }
}

// Optional L2-norm on q and k, writes normalized qUb/kUb, qScaledUb = q * scale, and curKqOut[0] = dot(k, qScaled).
__aicore__ inline void PrepareQkRegbase(LocalTensor<float> &qUb, LocalTensor<float> &kUb,
                                        LocalTensor<float> &qScaledUb, LocalTensor<float> &curKqOut, uint32_t alignK,
                                        float scale, bool useL2Norm, float eps)
{
    __ubuf__ float *qAddr = (__ubuf__ float *)qUb.GetPhyAddr();
    __ubuf__ float *kAddr = (__ubuf__ float *)kUb.GetPhyAddr();
    __ubuf__ float *qsAddr = (__ubuf__ float *)qScaledUb.GetPhyAddr();
    __ubuf__ float *kqAddr = (__ubuf__ float *)curKqOut.GetPhyAddr();

    if (alignK == 128U) {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();
            RegTensor<float> q0, q1, k0, k1, qs0, qs1, t0, sumReg, rootReg, normReg;
            DataCopy(q0, qAddr);
            DataCopy(q1, qAddr + kVecF32);
            DataCopy(k0, kAddr);
            DataCopy(k1, kAddr + kVecF32);
            if (useL2Norm) {
                Mul(t0, q0, q0, maskF32);
                Mula(t0, q1, q1, maskF32);
                ReduceSum(sumReg, t0, maskF32);
                Adds(sumReg, sumReg, eps, maskFirst);
                Sqrt(rootReg, sumReg, maskFirst);
                MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(normReg, rootReg, maskF32);
                Div(q0, q0, normReg, maskF32);
                Div(q1, q1, normReg, maskF32);
                DataCopy(qAddr, q0, maskF32);
                DataCopy(qAddr + kVecF32, q1, maskF32);

                Mul(t0, k0, k0, maskF32);
                Mula(t0, k1, k1, maskF32);
                ReduceSum(sumReg, t0, maskF32);
                Adds(sumReg, sumReg, eps, maskFirst);
                Sqrt(rootReg, sumReg, maskFirst);
                MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(normReg, rootReg, maskF32);
                Div(k0, k0, normReg, maskF32);
                Div(k1, k1, normReg, maskF32);
                DataCopy(kAddr, k0, maskF32);
                DataCopy(kAddr + kVecF32, k1, maskF32);
            }
            Muls(qs0, q0, scale, maskF32);
            Muls(qs1, q1, scale, maskF32);
            DataCopy(qsAddr, qs0, maskF32);
            DataCopy(qsAddr + kVecF32, qs1, maskF32);
            Mul(t0, k0, qs0, maskF32);
            Mula(t0, k1, qs1, maskF32);
            ReduceSum(sumReg, t0, maskF32);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr, sumReg, maskF32);
        }
    } else {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();
            RegTensor<float> q0, k0, qs0, t0, sumReg, rootReg, normReg;
            DataCopy(q0, qAddr);
            DataCopy(k0, kAddr);
            if (useL2Norm) {
                Mul(t0, q0, q0, maskF32);
                ReduceSum(sumReg, t0, maskF32);
                Adds(sumReg, sumReg, eps, maskFirst);
                Sqrt(rootReg, sumReg, maskFirst);
                MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(normReg, rootReg, maskF32);
                Div(q0, q0, normReg, maskF32);
                DataCopy(qAddr, q0, maskF32);

                Mul(t0, k0, k0, maskF32);
                ReduceSum(sumReg, t0, maskF32);
                Adds(sumReg, sumReg, eps, maskFirst);
                Sqrt(rootReg, sumReg, maskFirst);
                MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(normReg, rootReg, maskF32);
                Div(k0, k0, normReg, maskF32);
                DataCopy(kAddr, k0, maskF32);
            }
            Muls(qs0, q0, scale, maskF32);
            DataCopy(qsAddr, qs0, maskF32);
            Mul(t0, k0, qs0, maskF32);
            ReduceSum(sumReg, t0, maskF32);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr, sumReg, maskF32);
        }
    }
}

// Fused GDN batch gate computation for chunkLen in [1, 64]:
// computes bf16-rounded beta = bf16(sigmoid(b)), g = negExpA * softplus(a + dtBias), alpha = exp(g).
__aicore__ inline void GdnBatchGatesRegbase(const LocalTensor<float> &aValUb, LocalTensor<float> &bValUb,
                                            const LocalTensor<float> &dtTmpUb, const LocalTensor<float> &negATmpUb,
                                            LocalTensor<float> &gVecUb, LocalTensor<float> &alphaOutUb,
                                            uint32_t chunkLen, float softplusThreshold)
{
    __ubuf__ float *aAddr = (__ubuf__ float *)aValUb.GetPhyAddr();
    __ubuf__ float *bAddr = (__ubuf__ float *)bValUb.GetPhyAddr();
    __ubuf__ float *dtAddr = (__ubuf__ float *)dtTmpUb.GetPhyAddr();
    __ubuf__ float *negAAddr = (__ubuf__ float *)negATmpUb.GetPhyAddr();
    __ubuf__ float *gAddr = (__ubuf__ float *)gVecUb.GetPhyAddr();
    __ubuf__ float *alphaAddr = (__ubuf__ float *)alphaOutUb.GetPhyAddr();

    __VEC_SCOPE__
    {
        uint32_t nElems = chunkLen;
        MaskReg maskC = UpdateMask<float>(nElems);
        MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskBf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> aReg, bReg, dtReg, negAReg, xReg, spReg, gReg, alphaReg, oneReg, tmpReg;
        RegTensor<bfloat16_t> bBf16;
        MaskReg leMask;

        DataCopy(aReg, aAddr);
        DataCopy(bReg, bAddr);
        DataCopy(dtReg, dtAddr);
        DataCopy(negAReg, negAAddr);
        MicroAPI::Duplicate<float>(oneReg, 1.0f, maskF32);

        Maxs(tmpReg, bReg, -80.0f, maskC);
        Mins(tmpReg, tmpReg, 80.0f, maskC);
        Neg(tmpReg, tmpReg, maskC);
        Exp(tmpReg, tmpReg, maskC);
        Adds(tmpReg, tmpReg, 1.0f, maskC);
        Div(bReg, oneReg, tmpReg, maskC);
        Cast<bfloat16_t, float, ctFp32ToBf16ZeroOnly>(bBf16, bReg, maskF32);
        Cast<float, bfloat16_t, ctBf16ToFp32Zero>(bReg, bBf16, maskBf16);

        Add(xReg, aReg, dtReg, maskC);
        Mins(spReg, xReg, softplusThreshold, maskC);
        Compares<float, CMPMODE::LE>(leMask, xReg, softplusThreshold, maskC);
        Exp(spReg, spReg, maskC);
        Adds(spReg, spReg, 1.0f, maskC);
        Ln(spReg, spReg, maskC);
        Select(spReg, spReg, xReg, leMask);
        Mul(gReg, negAReg, spReg, maskC);
        Exp(alphaReg, gReg, maskC);

        DataCopy(bAddr, bReg, maskC);
        DataCopy(gAddr, gReg, maskC);
        DataCopy(alphaAddr, alphaReg, maskC);
    }
}

// Fused KDA gate computation:
// computes scalar bf16-rounded beta in betaFp32Ub[0], gCurUb = decay(a + dtBias),
// and when computeZeroWpDecay is true also writes stateDecayUb = exp(max(gCur, -expClampLimit))
// plus qH0Ub/kH0Ub on non-flush.
__aicore__ inline void KdaGateRegbase(const LocalTensor<float> &xUb, const LocalTensor<float> &dtBiasUb,
                                      LocalTensor<float> &betaFp32Ub, LocalTensor<float> &gCurUb,
                                      LocalTensor<float> &stateDecayUb, const LocalTensor<float> &qScaledUb,
                                      const LocalTensor<float> &kUb, LocalTensor<float> &qH0Ub,
                                      LocalTensor<float> &kH0Ub, uint32_t alignK, float aExp,
                                      float softplusThreshold, float expClampLimit, bool useLowerBound,
                                      float lowerBound, bool computeZeroWpDecay, bool isFlush)
{
    __ubuf__ float *xAddr = (__ubuf__ float *)xUb.GetPhyAddr();
    __ubuf__ float *dtAddr = (__ubuf__ float *)dtBiasUb.GetPhyAddr();
    __ubuf__ float *betaAddr = (__ubuf__ float *)betaFp32Ub.GetPhyAddr();
    __ubuf__ float *gCurAddr = (__ubuf__ float *)gCurUb.GetPhyAddr();
    __ubuf__ float *decAddr = (__ubuf__ float *)stateDecayUb.GetPhyAddr();
    __ubuf__ float *qsAddr = (__ubuf__ float *)qScaledUb.GetPhyAddr();
    __ubuf__ float *kAddr = (__ubuf__ float *)kUb.GetPhyAddr();
    __ubuf__ float *qh0Addr = (__ubuf__ float *)qH0Ub.GetPhyAddr();
    __ubuf__ float *kh0Addr = (__ubuf__ float *)kH0Ub.GetPhyAddr();

    if (alignK == 128U) {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskBf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
            MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();
            RegTensor<float> bReg, oneReg, x0, x1, dt0, dt1, t0, t1, g0, g1, d0, d1, q0, q1, kc0, kc1;
            RegTensor<bfloat16_t> bBf16;
            MaskReg leMask0, leMask1;

            MicroAPI::Duplicate<float>(oneReg, 1.0f, maskF32);
            DataCopy(bReg, betaAddr);
            Maxs(bReg, bReg, -80.0f, maskFirst);
            Mins(bReg, bReg, 80.0f, maskFirst);
            Neg(bReg, bReg, maskFirst);
            Exp(bReg, bReg, maskFirst);
            Adds(bReg, bReg, 1.0f, maskFirst);
            Div(bReg, oneReg, bReg, maskFirst);
            Cast<bfloat16_t, float, ctFp32ToBf16ZeroOnly>(bBf16, bReg, maskF32);
            Cast<float, bfloat16_t, ctBf16ToFp32Zero>(bReg, bBf16, maskBf16);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(betaAddr, bReg, maskF32);

            DataCopy(x0, xAddr);
            DataCopy(x1, xAddr + kVecF32);
            DataCopy(dt0, dtAddr);
            DataCopy(dt1, dtAddr + kVecF32);
            Add(x0, x0, dt0, maskF32);
            Add(x1, x1, dt1, maskF32);

            if (useLowerBound) {
                Muls(t0, x0, aExp, maskF32);
                Muls(t1, x1, aExp, maskF32);
                Mins(t0, t0, expClampLimit, maskF32);
                Mins(t1, t1, expClampLimit, maskF32);
                Maxs(t0, t0, -expClampLimit, maskF32);
                Maxs(t1, t1, -expClampLimit, maskF32);
                Neg(t0, t0, maskF32);
                Neg(t1, t1, maskF32);
                Exp(t0, t0, maskF32);
                Exp(t1, t1, maskF32);
                Adds(t0, t0, 1.0f, maskF32);
                Adds(t1, t1, 1.0f, maskF32);
                Div(t0, oneReg, t0, maskF32);
                Div(t1, oneReg, t1, maskF32);
                Muls(g0, t0, lowerBound, maskF32);
                Muls(g1, t1, lowerBound, maskF32);
            } else {
                const float negAExp = -aExp;
                Mins(t0, x0, softplusThreshold, maskF32);
                Mins(t1, x1, softplusThreshold, maskF32);
                Compares<float, CMPMODE::LE>(leMask0, x0, softplusThreshold, maskF32);
                Compares<float, CMPMODE::LE>(leMask1, x1, softplusThreshold, maskF32);
                Exp(t0, t0, maskF32);
                Exp(t1, t1, maskF32);
                Adds(t0, t0, 1.0f, maskF32);
                Adds(t1, t1, 1.0f, maskF32);
                Ln(t0, t0, maskF32);
                Ln(t1, t1, maskF32);
                Select(t0, t0, x0, leMask0);
                Select(t1, t1, x1, leMask1);
                Muls(g0, t0, negAExp, maskF32);
                Muls(g1, t1, negAExp, maskF32);
            }
            DataCopy(gCurAddr, g0, maskF32);
            DataCopy(gCurAddr + kVecF32, g1, maskF32);

            if (computeZeroWpDecay) {
                Maxs(d0, g0, -expClampLimit, maskF32);
                Maxs(d1, g1, -expClampLimit, maskF32);
                Exp(d0, d0, maskF32);
                Exp(d1, d1, maskF32);
                DataCopy(decAddr, d0, maskF32);
                DataCopy(decAddr + kVecF32, d1, maskF32);
                if (!isFlush) {
                    DataCopy(q0, qsAddr);
                    DataCopy(q1, qsAddr + kVecF32);
                    DataCopy(kc0, kAddr);
                    DataCopy(kc1, kAddr + kVecF32);
                    Mul(q0, q0, d0, maskF32);
                    Mul(q1, q1, d1, maskF32);
                    Mul(kc0, kc0, d0, maskF32);
                    Mul(kc1, kc1, d1, maskF32);
                    DataCopy(qh0Addr, q0, maskF32);
                    DataCopy(qh0Addr + kVecF32, q1, maskF32);
                    DataCopy(kh0Addr, kc0, maskF32);
                    DataCopy(kh0Addr + kVecF32, kc1, maskF32);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskBf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
            MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();
            RegTensor<float> bReg, oneReg, x0, dt0, t0, g0, d0, q0, kc0;
            RegTensor<bfloat16_t> bBf16;
            MaskReg leMask0;

            MicroAPI::Duplicate<float>(oneReg, 1.0f, maskF32);
            DataCopy(bReg, betaAddr);
            Maxs(bReg, bReg, -80.0f, maskFirst);
            Mins(bReg, bReg, 80.0f, maskFirst);
            Neg(bReg, bReg, maskFirst);
            Exp(bReg, bReg, maskFirst);
            Adds(bReg, bReg, 1.0f, maskFirst);
            Div(bReg, oneReg, bReg, maskFirst);
            Cast<bfloat16_t, float, ctFp32ToBf16ZeroOnly>(bBf16, bReg, maskF32);
            Cast<float, bfloat16_t, ctBf16ToFp32Zero>(bReg, bBf16, maskBf16);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(betaAddr, bReg, maskF32);

            DataCopy(x0, xAddr);
            DataCopy(dt0, dtAddr);
            Add(x0, x0, dt0, maskF32);

            if (useLowerBound) {
                Muls(t0, x0, aExp, maskF32);
                Mins(t0, t0, expClampLimit, maskF32);
                Maxs(t0, t0, -expClampLimit, maskF32);
                Neg(t0, t0, maskF32);
                Exp(t0, t0, maskF32);
                Adds(t0, t0, 1.0f, maskF32);
                Div(t0, oneReg, t0, maskF32);
                Muls(g0, t0, lowerBound, maskF32);
            } else {
                const float negAExp = -aExp;
                Mins(t0, x0, softplusThreshold, maskF32);
                Compares<float, CMPMODE::LE>(leMask0, x0, softplusThreshold, maskF32);
                Exp(t0, t0, maskF32);
                Adds(t0, t0, 1.0f, maskF32);
                Ln(t0, t0, maskF32);
                Select(t0, t0, x0, leMask0);
                Muls(g0, t0, negAExp, maskF32);
            }
            DataCopy(gCurAddr, g0, maskF32);

            if (computeZeroWpDecay) {
                Maxs(d0, g0, -expClampLimit, maskF32);
                Exp(d0, d0, maskF32);
                DataCopy(decAddr, d0, maskF32);
                if (!isFlush) {
                    DataCopy(q0, qsAddr);
                    DataCopy(kc0, kAddr);
                    Mul(q0, q0, d0, maskF32);
                    Mul(kc0, kc0, d0, maskF32);
                    DataCopy(qh0Addr, q0, maskF32);
                    DataCopy(kh0Addr, kc0, maskF32);
                }
            }
        }
    }
}

// wkHistUb[j, :] = wEffUb[j] * kHistUb[j, :] for j in [0, wpU).
__aicore__ inline void ScaleKHistGdnRegbase(LocalTensor<float> &wkHistUb, const LocalTensor<float> &kHistUb,
                                            const LocalTensor<float> &wEffUb, uint32_t wpU, uint32_t alignK)
{
    __ubuf__ float *dstAddr = (__ubuf__ float *)wkHistUb.GetPhyAddr();
    __ubuf__ float *srcAddr = (__ubuf__ float *)kHistUb.GetPhyAddr();
    __ubuf__ float *wAddr = (__ubuf__ float *)wEffUb.GetPhyAddr();
    const uint16_t wpU16 = static_cast<uint16_t>(wpU);

    if (alignK == 128U) {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> k0, k1, wReg;
            for (uint16_t j = 0; j < wpU16; j++) {
                const uint32_t off = static_cast<uint32_t>(j) * 128U;
                DataCopy<float, LoadDist::DIST_BRC_B32>(wReg, wAddr + j);
                DataCopy(k0, srcAddr + off);
                DataCopy(k1, srcAddr + off + kVecF32);
                Mul(k0, k0, wReg, maskF32);
                Mul(k1, k1, wReg, maskF32);
                DataCopy(dstAddr + off, k0, maskF32);
                DataCopy(dstAddr + off + kVecF32, k1, maskF32);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> k0, wReg;
            for (uint16_t j = 0; j < wpU16; j++) {
                const uint32_t off = static_cast<uint32_t>(j) * kVecF32;
                DataCopy<float, LoadDist::DIST_BRC_B32>(wReg, wAddr + j);
                DataCopy(k0, srcAddr + off);
                Mul(k0, k0, wReg, maskF32);
                DataCopy(dstAddr + off, k0, maskF32);
            }
        }
    }
}

// Single-pass reverse suffix scan for KDA keeping suffix accumulator in registers.
// If isFlush: writes weighted keys (exp(clamp(suffix)) * kHist[j]) in-place into gHistUb[j].
// If !isFlush: writes coefQUb[j], coefKUb[j], qH0Ub, kH0Ub. Always writes stateDecayUb.
__aicore__ inline void KdaPrefixScanRegbase(LocalTensor<float> &gHistUb, const LocalTensor<float> &kHistUb,
                                            const LocalTensor<float> &gCurUb, const LocalTensor<float> &qScaledUb,
                                            const LocalTensor<float> &kUb, LocalTensor<float> &stateDecayUb,
                                            LocalTensor<float> &qH0Ub, LocalTensor<float> &kH0Ub,
                                            LocalTensor<float> &coefQUb, LocalTensor<float> &coefKUb, uint32_t wpU,
                                            uint32_t alignK, bool isFlush, float expClampLimit)
{
    __ubuf__ float *gHistAddr = (__ubuf__ float *)gHistUb.GetPhyAddr();
    __ubuf__ float *kHistAddr = (__ubuf__ float *)kHistUb.GetPhyAddr();
    __ubuf__ float *gCurAddr = (__ubuf__ float *)gCurUb.GetPhyAddr();
    __ubuf__ float *qsAddr = (__ubuf__ float *)qScaledUb.GetPhyAddr();
    __ubuf__ float *kAddr = (__ubuf__ float *)kUb.GetPhyAddr();
    __ubuf__ float *decAddr = (__ubuf__ float *)stateDecayUb.GetPhyAddr();
    __ubuf__ float *qh0Addr = (__ubuf__ float *)qH0Ub.GetPhyAddr();
    __ubuf__ float *kh0Addr = (__ubuf__ float *)kH0Ub.GetPhyAddr();
    __ubuf__ float *cqAddr = (__ubuf__ float *)coefQUb.GetPhyAddr();
    __ubuf__ float *ckAddr = (__ubuf__ float *)coefKUb.GetPhyAddr();

    if (alignK == 128U) {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> suf0, suf1, w0, w1, kh0, kh1, gj0, gj1, q0, q1, kc0, kc1, t0, sumReg;
            DataCopy(suf0, gCurAddr);
            DataCopy(suf1, gCurAddr + kVecF32);
            if (!isFlush) {
                DataCopy(q0, qsAddr);
                DataCopy(q1, qsAddr + kVecF32);
                DataCopy(kc0, kAddr);
                DataCopy(kc1, kAddr + kVecF32);
            }
            const uint16_t wpU16 = static_cast<uint16_t>(wpU);
            for (uint16_t step = 0; step < wpU16; step++) {
                const uint16_t j = static_cast<uint16_t>(wpU16 - 1U - step);
                const uint32_t off = static_cast<uint32_t>(j) * 128U;
                DataCopy(gj0, gHistAddr + off);
                DataCopy(gj1, gHistAddr + off + kVecF32);
                DataCopy(kh0, kHistAddr + off);
                DataCopy(kh1, kHistAddr + off + kVecF32);

                Maxs(w0, suf0, -expClampLimit, maskF32);
                Maxs(w1, suf1, -expClampLimit, maskF32);
                Exp(w0, w0, maskF32);
                Exp(w1, w1, maskF32);
                Mul(kh0, kh0, w0, maskF32);
                Mul(kh1, kh1, w1, maskF32);
                if (isFlush) {
                    DataCopy(gHistAddr + off, kh0, maskF32);
                    DataCopy(gHistAddr + off + kVecF32, kh1, maskF32);
                } else {
                    Mul(t0, kh0, q0, maskF32);
                    Mula(t0, kh1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(cqAddr + j, sumReg, maskF32);

                    Mul(t0, kh0, kc0, maskF32);
                    Mula(t0, kh1, kc1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ckAddr + j, sumReg, maskF32);
                }
                Add(suf0, suf0, gj0, maskF32);
                Add(suf1, suf1, gj1, maskF32);
            }
            Maxs(w0, suf0, -expClampLimit, maskF32);
            Maxs(w1, suf1, -expClampLimit, maskF32);
            Exp(w0, w0, maskF32);
            Exp(w1, w1, maskF32);
            DataCopy(decAddr, w0, maskF32);
            DataCopy(decAddr + kVecF32, w1, maskF32);
            if (!isFlush) {
                Mul(q0, q0, w0, maskF32);
                Mul(q1, q1, w1, maskF32);
                Mul(kc0, kc0, w0, maskF32);
                Mul(kc1, kc1, w1, maskF32);
                DataCopy(qh0Addr, q0, maskF32);
                DataCopy(qh0Addr + kVecF32, q1, maskF32);
                DataCopy(kh0Addr, kc0, maskF32);
                DataCopy(kh0Addr + kVecF32, kc1, maskF32);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> suf0, w0, kh0, gj0, q0, kc0, t0, sumReg;
            DataCopy(suf0, gCurAddr);
            if (!isFlush) {
                DataCopy(q0, qsAddr);
                DataCopy(kc0, kAddr);
            }
            const uint16_t wpU16 = static_cast<uint16_t>(wpU);
            for (uint16_t step = 0; step < wpU16; step++) {
                const uint16_t j = static_cast<uint16_t>(wpU16 - 1U - step);
                const uint32_t off = static_cast<uint32_t>(j) * kVecF32;
                DataCopy(gj0, gHistAddr + off);
                DataCopy(kh0, kHistAddr + off);

                Maxs(w0, suf0, -expClampLimit, maskF32);
                Exp(w0, w0, maskF32);
                Mul(kh0, kh0, w0, maskF32);
                if (isFlush) {
                    DataCopy(gHistAddr + off, kh0, maskF32);
                } else {
                    Mul(t0, kh0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(cqAddr + j, sumReg, maskF32);

                    Mul(t0, kh0, kc0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ckAddr + j, sumReg, maskF32);
                }
                Add(suf0, suf0, gj0, maskF32);
            }
            Maxs(w0, suf0, -expClampLimit, maskF32);
            Exp(w0, w0, maskF32);
            DataCopy(decAddr, w0, maskF32);
            if (!isFlush) {
                Mul(q0, q0, w0, maskF32);
                Mul(kc0, kc0, w0, maskF32);
                DataCopy(qh0Addr, q0, maskF32);
                DataCopy(kh0Addr, kc0, maskF32);
            }
        }
    }
}

// Non-flush V-tile compute:
//   Pass 1: single load per state row computes both sk[v] and sq[v] in registers (2-row unrolled).
//   Pass 2: accumulates ring corrections into sq/sk, computes dCur = beta*(v-sk) and sq += curKq*dCur.
// Caller casts sqUb -> attnOutLocal and dCurUb -> dCurOutLocal.
// Note: when StateT == bfloat16_t and alignK == 64, caller pre-casts stateInBuf -> stateFloatScratch.
template <typename StateT>
__aicore__ inline void FusedNonFlushTileRegbase(const LocalTensor<StateT> &stateInBuf,
                                                const LocalTensor<float> &stateFloatScratch,
                                                const LocalTensor<float> &dHistFloatUb,
                                                const LocalTensor<float> &qH0Ub, const LocalTensor<float> &kH0Ub,
                                                const LocalTensor<float> &vSliceUb, LocalTensor<float> &skUb,
                                                LocalTensor<float> &sqUb, LocalTensor<float> &dCurUb,
                                                const LocalTensor<float> &coefQUb, const LocalTensor<float> &coefKUb,
                                                uint32_t curSingleV, uint32_t curAlignV, uint32_t alignK,
                                                uint32_t wpU, float betaVal, float curKq)
{
    __ubuf__ float *qh0Addr = (__ubuf__ float *)qH0Ub.GetPhyAddr();
    __ubuf__ float *kh0Addr = (__ubuf__ float *)kH0Ub.GetPhyAddr();
    __ubuf__ float *skAddr = (__ubuf__ float *)skUb.GetPhyAddr();
    __ubuf__ float *sqAddr = (__ubuf__ float *)sqUb.GetPhyAddr();
    __ubuf__ float *vAddr = (__ubuf__ float *)vSliceUb.GetPhyAddr();
    __ubuf__ float *dCurAddr = (__ubuf__ float *)dCurUb.GetPhyAddr();
    __ubuf__ float *dHistAddr = (__ubuf__ float *)dHistFloatUb.GetPhyAddr();
    __ubuf__ float *cqAddr = (__ubuf__ float *)coefQUb.GetPhyAddr();
    __ubuf__ float *ckAddr = (__ubuf__ float *)coefKUb.GetPhyAddr();

    const uint32_t pairEnd = curSingleV & ~1U;
    const uint16_t numPairs = static_cast<uint16_t>(pairEnd >> 1);
    const uint16_t wpU16 = static_cast<uint16_t>(wpU);

    if constexpr (sizeof(StateT) == sizeof(bfloat16_t)) {
        if (alignK == 128U) {
            __ubuf__ bfloat16_t *stAddr = (__ubuf__ bfloat16_t *)stateInBuf.GetPhyAddr();
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                MaskReg maskBf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
                RegTensor<float> q0, q1, k0, k1, sa0, sa1, sb0, sb1, t0, sumReg;
                RegTensor<bfloat16_t> bfA, bfB;
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(q0, q1, qh0Addr);
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(k0, k1, kh0Addr);
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    LoadAlign(bfA, stAddr + r * 128U);
                    LoadAlign(bfB, stAddr + (r + 1U) * 128U);
                    Cast<float, bfloat16_t, ctBf16ToFp32Zero>(sa0, bfA, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32One>(sa1, bfA, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32Zero>(sb0, bfB, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32One>(sb1, bfB, maskBf16);

                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r, sumReg, maskF32);

                    Mul(t0, sb0, k0, maskF32);
                    Mula(t0, sb1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r + 1U, sumReg, maskF32);

                    Mul(t0, sb0, q0, maskF32);
                    Mula(t0, sb1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r + 1U, sumReg, maskF32);
                }
                if (pairEnd < curSingleV) {
                    const uint32_t r = pairEnd;
                    LoadAlign(bfA, stAddr + r * 128U);
                    Cast<float, bfloat16_t, ctBf16ToFp32Zero>(sa0, bfA, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32One>(sa1, bfA, maskBf16);

                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r, sumReg, maskF32);
                }
            }
        } else {
            __ubuf__ float *stAddr = (__ubuf__ float *)stateFloatScratch.GetPhyAddr();
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> q0, k0, sa0, sb0, t0, sumReg;
                DataCopy(q0, qh0Addr);
                DataCopy(k0, kh0Addr);
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    DataCopy(sa0, stAddr + r * kVecF32);
                    DataCopy(sb0, stAddr + (r + 1U) * kVecF32);

                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r, sumReg, maskF32);

                    Mul(t0, sb0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r + 1U, sumReg, maskF32);

                    Mul(t0, sb0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r + 1U, sumReg, maskF32);
                }
                if (pairEnd < curSingleV) {
                    const uint32_t r = pairEnd;
                    DataCopy(sa0, stAddr + r * kVecF32);

                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r, sumReg, maskF32);
                }
            }
        }
    } else {
        __ubuf__ float *stAddr = (__ubuf__ float *)stateInBuf.GetPhyAddr();
        if (alignK == 128U) {
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> q0, q1, k0, k1, sa0, sa1, sb0, sb1, t0, sumReg;
                DataCopy(q0, qh0Addr);
                DataCopy(q1, qh0Addr + kVecF32);
                DataCopy(k0, kh0Addr);
                DataCopy(k1, kh0Addr + kVecF32);
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    __ubuf__ float *ptrA = stAddr + r * 128U;
                    __ubuf__ float *ptrB = ptrA + 128U;
                    DataCopy(sa0, ptrA);
                    DataCopy(sa1, ptrA + kVecF32);
                    DataCopy(sb0, ptrB);
                    DataCopy(sb1, ptrB + kVecF32);

                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r, sumReg, maskF32);

                    Mul(t0, sb0, k0, maskF32);
                    Mula(t0, sb1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r + 1U, sumReg, maskF32);

                    Mul(t0, sb0, q0, maskF32);
                    Mula(t0, sb1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r + 1U, sumReg, maskF32);
                }
                if (pairEnd < curSingleV) {
                    __ubuf__ float *ptrA = stAddr + pairEnd * 128U;
                    DataCopy(sa0, ptrA);
                    DataCopy(sa1, ptrA + kVecF32);

                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + pairEnd, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + pairEnd, sumReg, maskF32);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> q0, k0, sa0, sb0, t0, sumReg;
                DataCopy(q0, qh0Addr);
                DataCopy(k0, kh0Addr);
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    DataCopy(sa0, stAddr + r * kVecF32);
                    DataCopy(sb0, stAddr + (r + 1U) * kVecF32);

                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r, sumReg, maskF32);

                    Mul(t0, sb0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + r + 1U, sumReg, maskF32);

                    Mul(t0, sb0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + r + 1U, sumReg, maskF32);
                }
                if (pairEnd < curSingleV) {
                    DataCopy(sa0, stAddr + pairEnd * kVecF32);

                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(skAddr + pairEnd, sumReg, maskF32);

                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sqAddr + pairEnd, sumReg, maskF32);
                }
            }
        }
    }

    PipeBarrier<PIPE_V>();

    __VEC_SCOPE__
    {
        uint32_t vLen = curSingleV;
        MaskReg maskV = UpdateMask<float>(vLen);
        RegTensor<float> sqReg, skReg, vReg, dReg, dcReg, cqReg, ckReg, tReg;
        DataCopy(sqReg, sqAddr);
        DataCopy(skReg, skAddr);
        DataCopy(vReg, vAddr);
        for (uint16_t j = 0; j < wpU16; j++) {
            DataCopy(dReg, dHistAddr + static_cast<uint32_t>(j) * curAlignV);
            DataCopy<float, LoadDist::DIST_BRC_B32>(cqReg, cqAddr + j);
            DataCopy<float, LoadDist::DIST_BRC_B32>(ckReg, ckAddr + j);
            Mul(tReg, dReg, cqReg, maskV);
            Add<float, MaskMergeMode::MERGING>(sqReg, sqReg, tReg, maskV);
            Mul(tReg, dReg, ckReg, maskV);
            Add<float, MaskMergeMode::MERGING>(skReg, skReg, tReg, maskV);
        }
        Sub(dcReg, vReg, skReg, maskV);
        Muls(dcReg, dcReg, betaVal, maskV);
        Axpy(sqReg, dcReg, curKq, maskV);
        DataCopy(sqAddr, sqReg, maskV);
        DataCopy(dCurAddr, dcReg, maskV);
    }
}

// Single-pass fused flush V-tile compute (2-row unrolled):
//   Loads state rows once, applies decay, accumulates all wpU ring outer products,
//   computes dCur = beta*(v - dot(h,k)), updates h += dCur*k, computes out = dot(h, qScaled),
//   and writes updated state once to stateOutBuf.
// Note: when StateT == bfloat16_t and alignK == 64, caller pre-casts stateInBuf -> stateFloatScratch
//       and casts stateFloatScratch -> stateOutBuf afterward.
template <typename StateT, bool IsKda>
__aicore__ inline void FusedFlushTileRegbase(const LocalTensor<StateT> &stateInBuf, LocalTensor<StateT> &stateOutBuf,
                                             LocalTensor<float> &stateFloatScratch,
                                             const LocalTensor<float> &dHistFloatUb,
                                             const LocalTensor<float> &wkHistUb, const LocalTensor<float> &kUb,
                                             const LocalTensor<float> &qScaledUb,
                                             const LocalTensor<float> &stateDecayVecUb,
                                             const LocalTensor<float> &vSliceUb, LocalTensor<float> &attnFloatUb,
                                             uint32_t curSingleV, uint32_t curAlignV, uint32_t alignK, uint32_t wpU,
                                             float stateDecayScalar, float betaVal)
{
    __ubuf__ float *wkAddr = (__ubuf__ float *)wkHistUb.GetPhyAddr();
    __ubuf__ float *kAddr = (__ubuf__ float *)kUb.GetPhyAddr();
    __ubuf__ float *qsAddr = (__ubuf__ float *)qScaledUb.GetPhyAddr();
    __ubuf__ float *decAddr = (__ubuf__ float *)stateDecayVecUb.GetPhyAddr();
    __ubuf__ float *dHistAddr = (__ubuf__ float *)dHistFloatUb.GetPhyAddr();
    __ubuf__ float *vAddr = (__ubuf__ float *)vSliceUb.GetPhyAddr();
    __ubuf__ float *attnAddr = (__ubuf__ float *)attnFloatUb.GetPhyAddr();

    const uint32_t pairEnd = curSingleV & ~1U;
    const uint16_t numPairs = static_cast<uint16_t>(pairEnd >> 1);
    const uint16_t wpU16 = static_cast<uint16_t>(wpU);

    if constexpr (sizeof(StateT) == sizeof(bfloat16_t)) {
        if (alignK == 128U) {
            __ubuf__ bfloat16_t *stInAddr = (__ubuf__ bfloat16_t *)stateInBuf.GetPhyAddr();
            __ubuf__ bfloat16_t *stOutAddr = (__ubuf__ bfloat16_t *)stateOutBuf.GetPhyAddr();
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                MaskReg maskBf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
                RegTensor<float> k0, k1, q0, q1, dec0, dec1;
                RegTensor<float> sa0, sa1, sb0, sb1, wk0, wk1, dA, dB, t0, sumReg, skBrc, vBrc, dcBrc;
                RegTensor<bfloat16_t> bfA, bfB;
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(k0, k1, kAddr);
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(q0, q1, qsAddr);
                if constexpr (IsKda) {
                    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(dec0, dec1, decAddr);
                }

                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    LoadAlign(bfA, stInAddr + r * 128U);
                    LoadAlign(bfB, stInAddr + (r + 1U) * 128U);
                    Cast<float, bfloat16_t, ctBf16ToFp32Zero>(sa0, bfA, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32One>(sa1, bfA, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32Zero>(sb0, bfB, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32One>(sb1, bfB, maskBf16);

                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                        Mul(sa1, sa1, dec1, maskF32);
                        Mul(sb0, sb0, dec0, maskF32);
                        Mul(sb1, sb1, dec1, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                        Muls(sa1, sa1, stateDecayScalar, maskF32);
                        Muls(sb0, sb0, stateDecayScalar, maskF32);
                        Muls(sb1, sb1, stateDecayScalar, maskF32);
                    }

                    for (uint16_t j = 0; j < wpU16; j++) {
                        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(wk0, wk1, wkAddr + static_cast<uint32_t>(j) * 128U);
                        __ubuf__ float *dPtr = dHistAddr + static_cast<uint32_t>(j) * curAlignV + r;
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dPtr);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dB, dPtr + 1U);
                        Mula(sa0, dA, wk0, maskF32);
                        Mula(sa1, dA, wk1, maskF32);
                        Mula(sb0, dB, wk0, maskF32);
                        Mula(sb1, dB, wk1, maskF32);
                    }

                    // Row A
                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mula(sa1, dcBrc, k1, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);

                    // Row B
                    Mul(t0, sb0, k0, maskF32);
                    Mula(t0, sb1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r + 1U);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sb0, dcBrc, k0, maskF32);
                    Mula(sb1, dcBrc, k1, maskF32);
                    Mul(t0, sb0, q0, maskF32);
                    Mula(t0, sb1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r + 1U, sumReg, maskF32);

                    Cast<bfloat16_t, float, ctFp32ToBf16One>(bfA, sa1, maskF32);
                    Cast<bfloat16_t, float, ctFp32ToBf16Zero>(bfA, sa0, maskF32);
                    StoreAlign(stOutAddr + r * 128U, bfA, maskBf16);
                    Cast<bfloat16_t, float, ctFp32ToBf16One>(bfB, sb1, maskF32);
                    Cast<bfloat16_t, float, ctFp32ToBf16Zero>(bfB, sb0, maskF32);
                    StoreAlign(stOutAddr + (r + 1U) * 128U, bfB, maskBf16);
                }

                if (pairEnd < curSingleV) {
                    const uint32_t r = pairEnd;
                    LoadAlign(bfA, stInAddr + r * 128U);
                    Cast<float, bfloat16_t, ctBf16ToFp32Zero>(sa0, bfA, maskBf16);
                    Cast<float, bfloat16_t, ctBf16ToFp32One>(sa1, bfA, maskBf16);

                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                        Mul(sa1, sa1, dec1, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                        Muls(sa1, sa1, stateDecayScalar, maskF32);
                    }

                    for (uint16_t j = 0; j < wpU16; j++) {
                        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(wk0, wk1, wkAddr + static_cast<uint32_t>(j) * 128U);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dHistAddr + static_cast<uint32_t>(j) * curAlignV + r);
                        Mula(sa0, dA, wk0, maskF32);
                        Mula(sa1, dA, wk1, maskF32);
                    }

                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mula(sa1, dcBrc, k1, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);

                    Cast<bfloat16_t, float, ctFp32ToBf16One>(bfA, sa1, maskF32);
                    Cast<bfloat16_t, float, ctFp32ToBf16Zero>(bfA, sa0, maskF32);
                    StoreAlign(stOutAddr + r * 128U, bfA, maskBf16);
                }
            }
        } else {
            __ubuf__ float *stAddr = (__ubuf__ float *)stateFloatScratch.GetPhyAddr();
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> k0, q0, dec0, sa0, sb0, wk0, dA, dB, t0, sumReg, skBrc, vBrc, dcBrc;
                DataCopy(k0, kAddr);
                DataCopy(q0, qsAddr);
                if constexpr (IsKda) {
                    DataCopy(dec0, decAddr);
                }
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    DataCopy(sa0, stAddr + r * kVecF32);
                    DataCopy(sb0, stAddr + (r + 1U) * kVecF32);
                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                        Mul(sb0, sb0, dec0, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                        Muls(sb0, sb0, stateDecayScalar, maskF32);
                    }
                    for (uint16_t j = 0; j < wpU16; j++) {
                        DataCopy(wk0, wkAddr + static_cast<uint32_t>(j) * kVecF32);
                        __ubuf__ float *dPtr = dHistAddr + static_cast<uint32_t>(j) * curAlignV + r;
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dPtr);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dB, dPtr + 1U);
                        Mula(sa0, dA, wk0, maskF32);
                        Mula(sb0, dB, wk0, maskF32);
                    }

                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);

                    Mul(t0, sb0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r + 1U);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sb0, dcBrc, k0, maskF32);
                    Mul(t0, sb0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r + 1U, sumReg, maskF32);

                    DataCopy(stAddr + r * kVecF32, sa0, maskF32);
                    DataCopy(stAddr + (r + 1U) * kVecF32, sb0, maskF32);
                }
                if (pairEnd < curSingleV) {
                    const uint32_t r = pairEnd;
                    DataCopy(sa0, stAddr + r * kVecF32);
                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                    }
                    for (uint16_t j = 0; j < wpU16; j++) {
                        DataCopy(wk0, wkAddr + static_cast<uint32_t>(j) * kVecF32);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dHistAddr + static_cast<uint32_t>(j) * curAlignV + r);
                        Mula(sa0, dA, wk0, maskF32);
                    }
                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);
                    DataCopy(stAddr + r * kVecF32, sa0, maskF32);
                }
            }
        }
    } else {
        __ubuf__ float *stInAddr = (__ubuf__ float *)stateInBuf.GetPhyAddr();
        __ubuf__ float *stOutAddr = (__ubuf__ float *)stateOutBuf.GetPhyAddr();
        if (alignK == 128U) {
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> k0, k1, q0, q1, dec0, dec1;
                RegTensor<float> sa0, sa1, sb0, sb1, wk0, wk1, dA, dB, t0, sumReg, skBrc, vBrc, dcBrc;
                DataCopy(k0, kAddr);
                DataCopy(k1, kAddr + kVecF32);
                DataCopy(q0, qsAddr);
                DataCopy(q1, qsAddr + kVecF32);
                if constexpr (IsKda) {
                    DataCopy(dec0, decAddr);
                    DataCopy(dec1, decAddr + kVecF32);
                }
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    __ubuf__ float *inA = stInAddr + r * 128U;
                    __ubuf__ float *inB = inA + 128U;
                    __ubuf__ float *outA = stOutAddr + r * 128U;
                    __ubuf__ float *outB = outA + 128U;
                    DataCopy(sa0, inA);
                    DataCopy(sa1, inA + kVecF32);
                    DataCopy(sb0, inB);
                    DataCopy(sb1, inB + kVecF32);

                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                        Mul(sa1, sa1, dec1, maskF32);
                        Mul(sb0, sb0, dec0, maskF32);
                        Mul(sb1, sb1, dec1, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                        Muls(sa1, sa1, stateDecayScalar, maskF32);
                        Muls(sb0, sb0, stateDecayScalar, maskF32);
                        Muls(sb1, sb1, stateDecayScalar, maskF32);
                    }

                    for (uint16_t j = 0; j < wpU16; j++) {
                        __ubuf__ float *wkPtr = wkAddr + static_cast<uint32_t>(j) * 128U;
                        DataCopy(wk0, wkPtr);
                        DataCopy(wk1, wkPtr + kVecF32);
                        __ubuf__ float *dPtr = dHistAddr + static_cast<uint32_t>(j) * curAlignV + r;
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dPtr);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dB, dPtr + 1U);
                        Mula(sa0, dA, wk0, maskF32);
                        Mula(sa1, dA, wk1, maskF32);
                        Mula(sb0, dB, wk0, maskF32);
                        Mula(sb1, dB, wk1, maskF32);
                    }

                    // Row A
                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mula(sa1, dcBrc, k1, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);

                    // Row B
                    Mul(t0, sb0, k0, maskF32);
                    Mula(t0, sb1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r + 1U);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sb0, dcBrc, k0, maskF32);
                    Mula(sb1, dcBrc, k1, maskF32);
                    Mul(t0, sb0, q0, maskF32);
                    Mula(t0, sb1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r + 1U, sumReg, maskF32);

                    DataCopy(outA, sa0, maskF32);
                    DataCopy(outA + kVecF32, sa1, maskF32);
                    DataCopy(outB, sb0, maskF32);
                    DataCopy(outB + kVecF32, sb1, maskF32);
                }
                if (pairEnd < curSingleV) {
                    const uint32_t r = pairEnd;
                    __ubuf__ float *inA = stInAddr + r * 128U;
                    __ubuf__ float *outA = stOutAddr + r * 128U;
                    DataCopy(sa0, inA);
                    DataCopy(sa1, inA + kVecF32);
                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                        Mul(sa1, sa1, dec1, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                        Muls(sa1, sa1, stateDecayScalar, maskF32);
                    }
                    for (uint16_t j = 0; j < wpU16; j++) {
                        __ubuf__ float *wkPtr = wkAddr + static_cast<uint32_t>(j) * 128U;
                        DataCopy(wk0, wkPtr);
                        DataCopy(wk1, wkPtr + kVecF32);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dHistAddr + static_cast<uint32_t>(j) * curAlignV + r);
                        Mula(sa0, dA, wk0, maskF32);
                        Mula(sa1, dA, wk1, maskF32);
                    }
                    Mul(t0, sa0, k0, maskF32);
                    Mula(t0, sa1, k1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mula(sa1, dcBrc, k1, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    Mula(t0, sa1, q1, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);
                    DataCopy(outA, sa0, maskF32);
                    DataCopy(outA + kVecF32, sa1, maskF32);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> k0, q0, dec0, sa0, sb0, wk0, dA, dB, t0, sumReg, skBrc, vBrc, dcBrc;
                DataCopy(k0, kAddr);
                DataCopy(q0, qsAddr);
                if constexpr (IsKda) {
                    DataCopy(dec0, decAddr);
                }
                for (uint16_t pi = 0; pi < numPairs; pi++) {
                    const uint32_t r = static_cast<uint32_t>(pi) * 2U;
                    DataCopy(sa0, stInAddr + r * kVecF32);
                    DataCopy(sb0, stInAddr + (r + 1U) * kVecF32);
                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                        Mul(sb0, sb0, dec0, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                        Muls(sb0, sb0, stateDecayScalar, maskF32);
                    }
                    for (uint16_t j = 0; j < wpU16; j++) {
                        DataCopy(wk0, wkAddr + static_cast<uint32_t>(j) * kVecF32);
                        __ubuf__ float *dPtr = dHistAddr + static_cast<uint32_t>(j) * curAlignV + r;
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dPtr);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dB, dPtr + 1U);
                        Mula(sa0, dA, wk0, maskF32);
                        Mula(sb0, dB, wk0, maskF32);
                    }

                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);

                    Mul(t0, sb0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r + 1U);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sb0, dcBrc, k0, maskF32);
                    Mul(t0, sb0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r + 1U, sumReg, maskF32);

                    DataCopy(stOutAddr + r * kVecF32, sa0, maskF32);
                    DataCopy(stOutAddr + (r + 1U) * kVecF32, sb0, maskF32);
                }
                if (pairEnd < curSingleV) {
                    const uint32_t r = pairEnd;
                    DataCopy(sa0, stInAddr + r * kVecF32);
                    if constexpr (IsKda) {
                        Mul(sa0, sa0, dec0, maskF32);
                    } else {
                        Muls(sa0, sa0, stateDecayScalar, maskF32);
                    }
                    for (uint16_t j = 0; j < wpU16; j++) {
                        DataCopy(wk0, wkAddr + static_cast<uint32_t>(j) * kVecF32);
                        DataCopy<float, LoadDist::DIST_BRC_B32>(dA, dHistAddr + static_cast<uint32_t>(j) * curAlignV + r);
                        Mula(sa0, dA, wk0, maskF32);
                    }
                    Mul(t0, sa0, k0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    MicroAPI::Duplicate<float, HighLowPart::LOWEST, MaskMergeMode::ZEROING>(skBrc, sumReg, maskF32);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(vBrc, vAddr + r);
                    Sub(dcBrc, vBrc, skBrc, maskF32);
                    Muls(dcBrc, dcBrc, betaVal, maskF32);
                    Mula(sa0, dcBrc, k0, maskF32);
                    Mul(t0, sa0, q0, maskF32);
                    ReduceSum(sumReg, t0, maskF32);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnAddr + r, sumReg, maskF32);
                    DataCopy(stOutAddr + r * kVecF32, sa0, maskF32);
                }
            }
        }
    }
}

} // namespace ReplaySsmArch35Regbase

