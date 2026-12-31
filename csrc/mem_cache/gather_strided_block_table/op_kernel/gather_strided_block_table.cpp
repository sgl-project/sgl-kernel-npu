// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "gather_strided_block_table_tiling.h"
#include "kernel_operator.h"

namespace {

constexpr uint32_t kPageTile = 512u;

template <typename T>
__aicore__ inline void DcciUbLine(const AscendC::LocalTensor<T> &ub)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    __asm__ __volatile__("" ::: "memory");
    dcci(reinterpret_cast<__ubuf__ void *>(ub.GetPhyAddr()),
         static_cast<uint64_t>(AscendC::CacheLine::SINGLE_CACHE_LINE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_UB));
    __asm__ __volatile__("" ::: "memory");
#else
    (void)ub;
#endif
}

template <typename T>
__aicore__ inline void DcciUbAll(const AscendC::LocalTensor<T> &ub)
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

class KernelGatherStridedBlockTable
{
public:
    __aicore__ inline KernelGatherStridedBlockTable() {}

    __aicore__ inline void Run(GM_ADDR reqToTokenGm, GM_ADDR reqPoolIdxGm, GM_ADDR outGm,
                               const optiling::GatherStridedBlockTableTilingData &tiling, AscendC::TPipe *pipe)
    {
        const uint32_t cores = AscendC::GetBlockNum();
        const uint32_t core = AscendC::GetBlockIdx();
        if (tiling.totalOutRows == 0u || tiling.outCols == 0u || tiling.pageShift < 3u || tiling.pageShift > 16u ||
            (tiling.reqStride & 7u) != 0u || core >= tiling.totalOutRows) {
            return;
        }

        const uint32_t pageBlocks = 1u << (tiling.pageShift - 3u);
        const uint16_t srcGap = static_cast<uint16_t>(pageBlocks - 1u);

        AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf, gatherBuf, outBuf, zeroBuf;
        pipe->InitBuffer(idxBuf, 32u);                 // 32 B scalar index line
        pipe->InitBuffer(gatherBuf, kPageTile * 32u);  // 16 KB (512 x 32B blocks)
        pipe->InitBuffer(outBuf, kPageTile * 4u);      // 2 KB (512 int32 block IDs)
        pipe->InitBuffer(zeroBuf, kPageTile * 4u);     // 2 KB (512 int32 zeros)

        const event_t evMte2S = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::MTE2_S>());
        const event_t evSMte2 = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::S_MTE2>());
        const event_t evSMte3 = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::S_MTE3>());
        const event_t evMte3S = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::MTE3_S>());
        const event_t evVMte3 = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::V_MTE3>());

        AscendC::GlobalTensor<int32_t> gReq, gIdx32, gOut;
        AscendC::GlobalTensor<int64_t> gIdx64;
        gReq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reqToTokenGm));
        gIdx32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reqPoolIdxGm));
        gIdx64.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(reqPoolIdxGm));
        gOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(outGm));

        AscendC::LocalTensor<int32_t> idx32 = idxBuf.Get<int32_t>();
        AscendC::LocalTensor<int64_t> idx64 = idxBuf.Get<int64_t>();
        AscendC::LocalTensor<int32_t> gatherUb = gatherBuf.Get<int32_t>();
        AscendC::LocalTensor<int32_t> outUb = outBuf.Get<int32_t>();
        AscendC::LocalTensor<int32_t> zeroUb = zeroBuf.Get<int32_t>();

        AscendC::Duplicate<int32_t>(zeroUb, 0, kPageTile);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMte3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMte3);

        for (uint32_t r = core; r < tiling.totalOutRows; r += cores) {
            const uint64_t outRowBase = static_cast<uint64_t>(r) * tiling.outCols;
            bool validReq = (r < tiling.bs && tiling.maxSeqPages > 0u && tiling.maxReqs > 0u);
            uint64_t reqBase = 0ULL;
            if (validReq) {
                if (tiling.isIdxI64 != 0u) {
                    AscendC::DataCopyPad(idx64, gIdx64[r], AscendC::DataCopyExtParams{1u, 8u, 0u, 0u, 0u},
                                         AscendC::DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
                } else {
                    AscendC::DataCopyPad(idx32, gIdx32[r], AscendC::DataCopyExtParams{1u, 4u, 0u, 0u, 0u},
                                         AscendC::DataCopyPadExtParams<int32_t>{false, 0u, 0u, 0});
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMte2S);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMte2S);
                DcciUbLine(idx32);

                const int64_t reqRaw =
                    (tiling.isIdxI64 != 0u) ? idx64.GetValue(0) : static_cast<int64_t>(idx32.GetValue(0));
                if (reqRaw < 0 || static_cast<uint64_t>(reqRaw) >= tiling.maxReqs) {
                    validReq = false;
                } else {
                    reqBase = static_cast<uint64_t>(reqRaw) * tiling.reqStride;
                }
            }

            if (validReq) {
                for (uint32_t col = 0u; col < tiling.outCols; col += kPageTile) {
                    const uint32_t nOut = ((tiling.outCols - col) < kPageTile) ? (tiling.outCols - col) : kPageTile;
                    const AscendC::DataCopyExtParams outCopy{1u, nOut * 4u, 0u, 0u, 0u};
                    if (col < tiling.maxSeqPages) {
                        const uint32_t nValid = ((tiling.maxSeqPages - col) < nOut) ? (tiling.maxSeqPages - col) : nOut;
                        const AscendC::DataCopyParams gatherCp(static_cast<uint16_t>(nValid), 1u, srcGap, 0u);
                        AscendC::DataCopy(gatherUb, gReq[reqBase + (static_cast<uint64_t>(col) << tiling.pageShift)],
                                          gatherCp);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evMte2S);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evMte2S);
                        DcciUbAll(gatherUb);

                        for (uint32_t i = 0u; i < nValid; ++i) {
                            outUb.SetValue(i, gatherUb.GetValue(i * 8u) >> tiling.pageShift);
                        }
                        for (uint32_t i = nValid; i < nOut; ++i) {
                            outUb.SetValue(i, 0);
                        }
                        DcciUbAll(outUb);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMte2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMte2);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSMte3);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSMte3);
                        AscendC::DataCopyPad(gOut[outRowBase + col], outUb, outCopy);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evMte3S);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evMte3S);
                    } else {
                        AscendC::DataCopyPad(gOut[outRowBase + col], zeroUb, outCopy);
                    }
                }
            } else {
                for (uint32_t col = 0u; col < tiling.outCols; col += kPageTile) {
                    const uint32_t nOut = ((tiling.outCols - col) < kPageTile) ? (tiling.outCols - col) : kPageTile;
                    AscendC::DataCopyPad(gOut[outRowBase + col], zeroUb,
                                         AscendC::DataCopyExtParams{1u, nOut * 4u, 0u, 0u, 0u});
                }
            }
        }

        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_S>(evMte2S);
        pipe->ReleaseEventID<AscendC::HardEvent::S_MTE2>(evSMte2);
        pipe->ReleaseEventID<AscendC::HardEvent::S_MTE3>(evSMte3);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_S>(evMte3S);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVMte3);
    }
};

}  // namespace

extern "C" __global__ __aicore__ void sgl_gather_strided_block_table(GM_ADDR req_to_token, GM_ADDR req_pool_indices,
                                                                     GM_ADDR out_block_tables, GM_ADDR workspace,
                                                                     GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::GatherStridedBlockTableTilingData);
    GET_TILING_DATA(data, tiling);
    AscendC::TPipe pipe;
    KernelGatherStridedBlockTable kernel;
    kernel.Run(req_to_token, req_pool_indices, out_block_tables, data, &pipe);
}
