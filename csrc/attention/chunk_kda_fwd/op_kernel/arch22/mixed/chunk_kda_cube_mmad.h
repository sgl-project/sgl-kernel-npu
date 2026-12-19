/**
 * Copyright (c) 2026 Duet contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHUNK_KDA_CUBE_MMAD_H
#define CHUNK_KDA_CUBE_MMAD_H

namespace kda_ieee {
using namespace AscendC;

// C220 ND-to-NZ uses a 32-byte inner block. The 512-byte fractals
// transferred by LoadData2D contain 16 rows of that block.
template <int M, int K, int N, bool TransposeA = false, bool TransposeB = false, typename T>
__aicore__ inline void QueueDot(const LocalTensor<T> &a, const LocalTensor<T> &b, const LocalTensor<T> &left,
                                const LocalTensor<T> &right, const LocalTensor<float> &out, bool initialize)
{
    static_assert(M % 16 == 0 && K % 16 == 0 && N % 16 == 0);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    // IMG2COL copies the two 16-bit formats with the same layout encoding.
    using LoadT = std::conditional_t<std::is_same_v<T, bfloat16_t>, half, T>;
    auto aL0 = reinterpret_cast<__ca__ LoadT *>(left.GetPhyAddr());
    auto aL1 = reinterpret_cast<__cbuf__ LoadT *>(a.GetPhyAddr());
    if constexpr (TransposeA) {
        set_fmatrix(K | (1U << 16));
        img2colv2_cbuf_to_ca(aL0, aL1, M, K, 0, 0, 1, 1, 1, 1, 1, 1, false, false, true, false, M);
    } else {
        set_fmatrix(M | (1U << 16));
        img2colv2_cbuf_to_ca(aL0, aL1, K, M, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, K);
    }
    if constexpr (TransposeB) {
        LoadData(right, b, LoadData2DParams{0, K * N * sizeof(T) / 512, 1, 0, 0, false, 0});
    } else {
        auto bL0 = reinterpret_cast<__cb__ LoadT *>(right.GetPhyAddr());
        auto bL1 = reinterpret_cast<__cbuf__ LoadT *>(b.GetPhyAddr());
        set_fmatrix_b(K | (1U << 16));
        img2colv2_cbuf_to_cb(bL0, bL1, N, K, 0, 0, 1, 1, 1, 1, 1, 1, false, false, true, true, N);
    }
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    Mmad(out, left, right, MmadParams{M, N, K, 0, false, initialize});
}

}  // namespace kda_ieee

#endif
