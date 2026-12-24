// SPDX-License-Identifier: Apache-2.0
// Adapted from vllm-ascend (c3d9d04a7), csrc/attention/o_proj_allreduce/op_kernel/o_proj_allreduce.cpp.
#include "o_proj_allreduce.h"

template <bool Dynamic, bool Prepared>
__aicore__ inline void RunOProj(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset, GM_ADDR deq, GM_ADDR bias,
                                GM_ADDR out, GM_ADDR base, uint32_t m, uint32_t n, uint32_t k, uint32_t rank,
                                uint32_t rounds, uint32_t tileBytes)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        uint32_t tile = OProj::kHeaderBytes + AscendC::GetBlockIdx() * tileBytes;
        OProj::Project<Prepared>(pipe, x, weight, base + tile, m, k);
    }
    if ASCEND_IS_AIV {
        uint32_t tile = OProj::kHeaderBytes + (AscendC::GetBlockIdx() / OProj::kLanes) * tileBytes;
        OProj::Vector<Dynamic, Prepared>(pipe, x, scale, offset, deq, bias, out, base, tile, m, n, k, rank, rounds);
    }
}

// CANN compiles BF16 and prepared INT8 inputs separately. The tiling key
// selects static or per-token quantization for each input type.
extern "C" __global__ __aicore__ void sgl_oproj_allreduce(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR offset,
                                                          GM_ADDR deq, GM_ADDR bias, GM_ADDR window, GM_ADDR windowRef,
                                                          GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(OProj::TilingData);
    GET_TILING_DATA(data, tiling);
    constexpr bool prepared = AscendC::IsSameType<DTYPE_X, int8_t>::value;
    if (TILING_KEY_IS(1)) {
        RunOProj<false, prepared>(x, weight, scale, offset, deq, bias, out, windowRef, data.m, data.n, data.k,
                                  data.rank, data.rounds, data.tileBytes);
    } else if (TILING_KEY_IS(2)) {
        RunOProj<true, prepared>(x, weight, scale, offset, deq, bias, out, windowRef, data.m, data.n, data.k, data.rank,
                                 data.rounds, data.tileBytes);
    }
}
