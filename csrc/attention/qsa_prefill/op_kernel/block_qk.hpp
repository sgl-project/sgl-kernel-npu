/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QSA_PREFILL_BLOCK_MMAD_QK_HPP
#define QSA_PREFILL_BLOCK_MMAD_QK_HPP

#include "attn_infra/base_defs.hpp"
#include "attn_infra/arch/resource.hpp"
#include "attn_infra/coord.hpp"
#include "attn_infra/gemm/dispatch_policy.hpp"
#include "attn_infra/gemm/helper.hpp"
#include "attn_infra/gemm_coord.hpp"
#include "attn_infra/gemm/tile_common/tile_copy.hpp"
#include "attn_infra/gemm/tile_common/tile_mmad.hpp"

////////////////////////////////////////////////////////////////////

#include "policies.hpp"
#include "compact_dma.hpp"

namespace NpuArch::Gemm::Block {
////////////////////////////////////////////////////////////////////

template <bool PAGED_CACHE_FLAG_, bool ENABLE_UNIT_FLAG_, class L1TileShape_, class L0TileShape_, class AType_,
          class BType_, class CType_, class BiasType_, class TileCopy_, class TileMmad_>
struct BlockMmad<QsaQK<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>, L1TileShape_, L0TileShape_, AType_, BType_, CType_,
                 BiasType_, TileCopy_, TileMmad_> {
public:
    using DispatchPolicy = QsaQK<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;

    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;

    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;

    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;

    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;

    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);

    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;

    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_SIZE / STAGES;

    static constexpr uint32_t BLOCK_SIZE = 16;

    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    __aicore__ inline BlockMmad(Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart = 0)
    {
        l1ATensor = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart);

        for (uint32_t i = 0; i < STAGES; i++) {
            l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart + L1A_SIZE + L1B_SIZE * i);

            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
        }
    }

    __aicore__ inline ~BlockMmad() {}

    __aicore__ inline void loadQGM(AscendC::GlobalTensor<ElementA> gA, LayoutA layoutA, uint32_t rowNum,
                                   uint32_t &singleGroupHeads, uint64_t qStride)
    {
        uint32_t embed = layoutA.shape(1);
        uint32_t rowNumRound = RoundUp<L1AAlignHelper::M_ALIGNED>(rowNum);
        uint32_t tokenNumPerGroup = rowNum / singleGroupHeads;

        auto layoutSingleANd = layoutA.GetTileLayout(MakeCoord(singleGroupHeads, embed));

        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);

        copyGmToL1A(l1ATensor, gA, layoutAInL1, layoutSingleANd, tokenNumPerGroup, qStride, tokenNumPerGroup,
                    BLOCK_SIZE, rowNumRound);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
    }

    __aicore__ inline void getBlockShape(GemmCoord &actualShape, uint32_t nL1Idx, uint32_t nL1Loop,
                                         uint32_t stackSeqTile)
    {
        uint32_t nSplitSize = L1TileShape::N;
        if (nL1Idx == nL1Loop - 1) {
            nSplitSize = stackSeqTile - nL1Idx * L1TileShape::N;
        }
        actualShape[1] = nSplitSize;
    }

    __aicore__ inline void LoadKCompact(AscendC::GlobalTensor<ElementB> gB, AscendC::GlobalTensor<uint64_t> gDmaCmds,
                                        bool raw, uint32_t capacity, uint32_t numDma, uint64_t *cacheDst,
                                        uint32_t kActual, uint32_t nActual, uint32_t strideKV, uint32_t l1BufIdx,
                                        AscendC::TEventID mte1Mte2Ev, AscendC::TEventID mte2Mte1Ev)
    {
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
        const uint32_t dstC0Stride = RoundUp(nActual, 16u);
        constexpr uint32_t elemsPerC0 = 32u / sizeof(ElementB);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(mte1Mte2Ev);
        for (uint32_t i = 0u; i < numDma; ++i) {
            const uint64_t cmd =
                raw ? RawSlotCommand(gDmaCmds, i, capacity) : CheckedCommand(gDmaCmds.GetValue(i), capacity, nActual);
            if (!raw) {
                cacheDst[i] = cmd;
            }
            const uint32_t slot = static_cast<uint32_t>(cmd & 0x0FFFFFFFull);
            const uint32_t token = static_cast<uint32_t>((cmd >> 28u) & 0xFFu);
            const uint32_t run = static_cast<uint32_t>(((cmd >> 36u) & 0xFFu) + 1u);
            const uint32_t ndNum = static_cast<uint32_t>(((cmd >> 44u) & 0xFFu) + 1u);
            const uint32_t slotStride = static_cast<uint32_t>((cmd >> 52u) & 0xFFu);
            const uint32_t dstOffset = layoutBInL1.GetOffset(MakeCoord(0u, token));
            AscendC::Nd2NzParams cp;
            cp.ndNum = ndNum;
            cp.nValue = run;
            cp.dValue = kActual;
            cp.srcNdMatrixStride = (ndNum > 1u) ? (slotStride * strideKV) : 0u;
            cp.srcDValue = strideKV;
            cp.dstNzC0Stride = dstC0Stride;
            cp.dstNzNStride = 1;
            // Bits 63:60 encode skipped groups of four destination tokens.
            const uint32_t gap = static_cast<uint32_t>(cmd >> 60u) * 4u;
            cp.dstNzMatrixStride = (ndNum > 1u) ? ((run + gap) * elemsPerC0) : 0u;
            AscendC::DataCopy(l1BTensor[l1BufIdx][dstOffset], gB[static_cast<uint64_t>(slot) * strideKV], cp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2Mte1Ev);
    }

    __aicore__ inline void ComputeQK(AscendC::GlobalTensor<ElementC> gC, LayoutC layoutC, uint32_t mActual,
                                     uint32_t nActual, uint32_t kActual, uint32_t l1BufIdx,
                                     AscendC::TEventID mte1Mte2Ev, AscendC::TEventID mte2Mte1Ev)
    {
        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mActual, kActual);
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
        uint32_t mL0Loop = CeilDiv<L0TileShape::M>(mActual);
        uint32_t kL0Loop = CeilDiv<L0TileShape::K>(kActual);

        for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; mL0Idx++) {
            uint32_t mL0Actual = (mL0Idx < mL0Loop - 1) ? L0TileShape::M : (mActual - mL0Idx * L0TileShape::M);

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

            for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                uint32_t kL0Actual = (kL0Idx < kL0Loop - 1) ? L0TileShape::K : (kActual - kL0Idx * L0TileShape::K);

                LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0Actual, kL0Actual);
                MatrixCoord l1ATileCoord{mL0Idx * L0TileShape::M, kL0Idx * L0TileShape::K};
                auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ATileCoord)];

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                copyL1ToL0A(l0ATensor[l0ABPingPongFlag], l1ATile, layoutAInL0, layoutAInL1);

                LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nActual);
                MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                auto l1BTile = l1BTensor[l1BufIdx][layoutBInL1.GetOffset(l1BTileCoord)];

                if ((mL0Idx == 0) && (kL0Idx == 0)) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2Mte1Ev);
                }

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
                copyL1ToL0B(l0BTensor[l0ABPingPongFlag], l1BTile, layoutBInL0, layoutBInL1);

                if ((mL0Idx == mL0Loop - 1) && (kL0Idx == kL0Loop - 1)) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(mte1Mte2Ev);
                }

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                bool initMmad = kL0Idx == 0;
                tileMmad(l0CTensor[l0CPingPongFlag], l0ATensor[l0ABPingPongFlag], l0BTensor[l0ABPingPongFlag],
                         RoundUp<L1AAlignHelper::M_ALIGNED>(mL0Actual), nActual, kL0Actual, initMmad);

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);

                l0ABPingPongFlag = 1 - l0ABPingPongFlag;
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

            MatrixCoord gmCTileCoord{mL0Idx * L0TileShape::M, 0};
            LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL0Actual, nActual));
            auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0Actual, nActual));

            copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[l0CPingPongFlag], layoutCTile, layoutInL0C);

            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            l0CPingPongFlag = 1 - l0CPingPongFlag;
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                                      AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable,
                                      AscendC::GlobalTensor<int32_t> gSelectIdx, LayoutA layoutA, LayoutB layoutB,
                                      LayoutC layoutC, GemmCoord actualOriShape, uint32_t nIdx, uint32_t nLoop,
                                      uint32_t &blockSize, uint32_t strideKV, uint32_t &y, uint32_t selectNum,
                                      uint32_t kvYBlockNum, uint32_t kvCapacity, const int32_t *selectedSlots)
    {
        uint32_t rowNum = actualOriShape[0];
        uint32_t stackSeqTile = actualOriShape[1];
        uint32_t embed = actualOriShape[2];

        GemmCoord actualShape{rowNum, 0, embed};
        GemmCoord actualNextShape{rowNum, 0, embed};

        uint32_t gBOffset = 0;
        uint32_t gBNextOffset = 0;

        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);

        uint32_t tileNNumPerPaged = blockSize / L1TileShape::N;
        uint32_t nL1Loop = CeilDiv<L1TileShape::N>(stackSeqTile);

        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            uint32_t nowNIdx = nIdx + nL1Idx / tileNNumPerPaged;

            getBlockShape(actualShape, nL1Idx, nL1Loop, stackSeqTile);

            uint32_t mActual = actualShape.m();
            uint32_t kActual = actualShape.k();
            uint32_t nActual = actualShape.n();
            uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(mActual);

            LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag);
            bool malformed = false;
            for (uint32_t token = 0; token < nActual;) {
                uint32_t slot = 0;
                uint32_t run = 1;
                if (!malformed) {
                    slot = static_cast<uint32_t>(gSelectIdx.GetValue(nL1Idx * L1TileShape::N + token));
                    run = static_cast<uint32_t>(gBlockTable.GetValue(nL1Idx * L1TileShape::N + token));
                    // Defensive: prepare never emits 0, a run crossing the
                    // tile, or an out-of-range slot, but a malformed descriptor
                    // would otherwise spin forever or copy out of bounds. Fill
                    // any remaining tile entries from in-bounds slot 0 so MMAD
                    // never reads uninitialized L1 memory.
                    if (run == 0 || run > nActual - token || slot >= kvCapacity || run > kvCapacity - slot) {
                        malformed = true;
                        slot = 0;
                        run = 1;
                    }
                }
                uint32_t dstOffset = layoutBInL1.GetOffset(MakeCoord(0u, token));
                AscendC::Nd2NzParams cp;
                cp.ndNum = 1;
                cp.nValue = run;
                cp.dValue = kActual;
                cp.srcNdMatrixStride = 0;
                cp.srcDValue = strideKV;
                cp.dstNzC0Stride = RoundUp(nActual, 16u);
                cp.dstNzNStride = 1;
                cp.dstNzMatrixStride = 0;
                AscendC::DataCopy(l1BTensor[l1KvPingPongFlag][dstOffset], gB[static_cast<uint64_t>(slot) * strideKV],
                                  cp);
                token += run;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);

            uint32_t mL0Loop = CeilDiv<L0TileShape::M>(mActual);
            uint32_t kL0Loop = CeilDiv<L0TileShape::K>(kActual);

            for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; mL0Idx++) {
                uint32_t mL0Actual = (mL0Idx < mL0Loop - 1) ? L0TileShape::M : (mActual - mL0Idx * L0TileShape::M);

                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                    uint32_t kL0Actual = (kL0Idx < kL0Loop - 1) ? L0TileShape::K : (kActual - kL0Idx * L0TileShape::K);

                    LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0Actual, kL0Actual);
                    MatrixCoord l1ATileCoord{mL0Idx * L0TileShape::M, kL0Idx * L0TileShape::K};
                    auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ATileCoord)];

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    copyL1ToL0A(l0ATensor[l0ABPingPongFlag], l1ATile, layoutAInL0, layoutAInL1);

                    LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nActual);
                    MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                    auto l1BTile = l1BTensor[l1KvPingPongFlag][layoutBInL1.GetOffset(l1BTileCoord)];

                    if ((mL0Idx == 0) && (kL0Idx == 0)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
                    copyL1ToL0B(l0BTensor[l0ABPingPongFlag], l1BTile, layoutBInL0, layoutBInL1);

                    if ((mL0Idx == mL0Loop - 1) && (kL0Idx == kL0Loop - 1)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                    bool initMmad = kL0Idx == 0;
                    tileMmad(l0CTensor[l0CPingPongFlag], l0ATensor[l0ABPingPongFlag], l0BTensor[l0ABPingPongFlag],
                             RoundUp<L1AAlignHelper::M_ALIGNED>(mL0Actual), nActual, kL0Actual, initMmad);

                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);

                    l0ABPingPongFlag = 1 - l0ABPingPongFlag;
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

                MatrixCoord gmCTileCoord{mL0Idx * L0TileShape::M, nL1Idx * L1TileShape::N};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL0Actual, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0Actual, nActual));

                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[l0CPingPongFlag], layoutCTile, layoutInL0C);

                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                l0CPingPongFlag = 1 - l0CPingPongFlag;
            }

            l1KvPingPongFlag = 1 - l1KvPingPongFlag;
        }
    }

protected:
    AscendC::LocalTensor<ElementA> l1ATensor;
    AscendC::LocalTensor<ElementB> l1BTensor[STAGES];

    AscendC::LocalTensor<ElementA> l0ATensor[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensor[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[STAGES];

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;

    uint32_t l1KvPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;
};

////////////////////////////////////////////////////////////////////

}  // namespace NpuArch::Gemm::Block

#endif  // QSA_PREFILL_BLOCK_MMAD_QK_HPP
