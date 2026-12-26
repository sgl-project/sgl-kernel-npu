#pragma once

#include "arch35/vf/lightning_indexer_v2_vector1.h"

namespace liV2Vector1 {
namespace Reg = AscendC::Reg;

template <int Head>
__simd_callee__ inline void LegacyHeadProduct(Reg::RegTensor<float> &result, __ubuf__ float *dots,
                                              Reg::RegTensor<float> &weights, Reg::MaskReg &mask)
{
    Reg::RegTensor<float> weight;
    Reg::LoadAlign<float>(result, dots + Head * 128);
    BroadcastLane(weight, weights, Head);
    Reg::Relu(result, result, mask);
    Reg::Mul(result, result, weight, mask);
}

template <int FirstHead, int Distance>
__simd_callee__ inline void LegacySum(Reg::RegTensor<float> &result, __ubuf__ float *dots,
                                      Reg::RegTensor<float> &weights, Reg::MaskReg &mask)
{
    Reg::RegTensor<float> upper;
    if constexpr (Distance == 16) {
        LegacyHeadProduct<FirstHead>(result, dots, weights, mask);
        LegacyHeadProduct<FirstHead + Distance>(upper, dots, weights, mask);
    } else {
        LegacySum<FirstHead, Distance * 2>(result, dots, weights, mask);
        LegacySum<FirstHead + Distance, Distance * 2>(upper, dots, weights, mask);
    }
    Reg::Add(result, result, upper, mask);
}

#ifdef LC_LSA_REDUCE_PAIR
template <int Head>
__simd_callee__ inline void LegacyPairProduct(Reg::RegTensor<float> (&result)[2], __ubuf__ float *dots,
                                              __ubuf__ float *weights, uint32_t vlStride, Reg::MaskReg &mask)
{
    Reg::RegTensor<float> weight;
    Reg::LoadAlign<float>(result[0], dots + Head * 128);
    Reg::LoadAlign<float>(result[1], dots + Head * 128 + vlStride);
    BroadcastLane(weight, weights, Head);
    Reg::Relu(result[0], result[0], mask);
    Reg::Relu(result[1], result[1], mask);
    Reg::Mul(result[0], result[0], weight, mask);
    Reg::Mul(result[1], result[1], weight, mask);
}

template <int FirstHead, int Distance>
__simd_callee__ inline void LegacyPairSum(Reg::RegTensor<float> (&result)[2], __ubuf__ float *dots,
                                          __ubuf__ float *weights, uint32_t vlStride, Reg::MaskReg &mask)
{
    Reg::RegTensor<float> upper[2];
    if constexpr (Distance == 16) {
        LegacyPairProduct<FirstHead>(result, dots, weights, vlStride, mask);
        LegacyPairProduct<FirstHead + Distance>(upper, dots, weights, vlStride, mask);
    } else {
        LegacyPairSum<FirstHead, Distance * 2>(result, dots, weights, vlStride, mask);
        LegacyPairSum<FirstHead + Distance, Distance * 2>(upper, dots, weights, vlStride, mask);
    }
    Reg::Add(result[0], result[0], upper[0], mask);
    Reg::Add(result[1], result[1], upper[1], mask);
}
#endif

__simd_vf__ inline void LegacySumPlane(__ubuf__ uint32_t *output, __ubuf__ float *dots, __ubuf__ float *weights,
                                       uint32_t vlStride)
{
    Reg::MaskReg mask = Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> sum[2];
#ifdef LC_LSA_REDUCE_PAIR
    LegacyPairSum<0, 1>(sum, dots, weights, vlStride, mask);
#else
    Reg::RegTensor<float> regWeights;
    Reg::LoadAlign<float>(regWeights, weights);
    LegacySum<0, 1>(sum[0], dots, regWeights, mask);
    LegacySum<0, 1>(sum[1], dots + vlStride, regWeights, mask);
#endif

    FloatSortConstCtx<float> context;
    InitFloatSortConstCtx(context, mask);
    Reg::RegTensor<uint32_t> sort0, sort1;
    FloatX2ToSortableKey<float>(sort0, sort1, sum[0], sum[1], context, mask);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM>(output, sort0, mask);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM>(output + 64, sort1, mask);
}

template <typename QK_T, typename W_T, typename SCORE_T>
__aicore__ inline void BatchLegacyMulWeightAndReduceSum(const LocalTensor<SCORE_T> &output, uint32_t outputStride,
                                                        const LocalTensor<QK_T> &dots, uint32_t dotVlStride,
                                                        uint32_t dotStride, const LocalTensor<W_T> &weights,
                                                        uint32_t weightStride, int heads, int rows)
{
    if (heads != 32) {
        BatchMulWeightAndReduceSum(output, outputStride, dots, dotVlStride, dotStride, weights, weightStride, heads,
                                   rows);
        return;
    }
    auto out = reinterpret_cast<__ubuf__ uint32_t *>(output.GetPhyAddr());
    auto qk = reinterpret_cast<__ubuf__ float *>(dots.GetPhyAddr());
    auto w = reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr());
    for (int row = 0; row < rows; ++row) {
        LegacySumPlane(out + row * outputStride, qk + row * dotStride, w + row * weightStride, dotVlStride);
    }
}
}  // namespace liV2Vector1
