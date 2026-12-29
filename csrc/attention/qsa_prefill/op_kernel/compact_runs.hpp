// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#pragma once
#include "arch22/kernel_utils.hpp"

using namespace NpuArch;

namespace SasaKernelArch22 {

template <class BlockMmadQK, class BlockMmadPV>
class CompactRuns
{
public:
    using ArchTag = typename BlockMmadPV::ArchTag;
    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = float;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = float;
    using ElementO = float;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    static constexpr uint32_t PRE_LAUNCH = 2u;
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1u;
    static constexpr uint64_t WORKSPACE_BLOCK_SIZE_DB = 32768ull;  // 128 * 256 elements exact fit.
    static constexpr uint32_t QK_READY_ID = 1u;
    static constexpr uint32_t SOFTMAX_READY_ID = 2u;
    static constexpr uint32_t PV_READY_ID = 3u;
    static constexpr uint32_t kDmaPerTile = 64u;
    static constexpr uint32_t kMaxTiles = 64u;

    // AIV double-tile (rowTile=32) UB layout (total = 195,584 B < 196,608 B):
    //   lsUb/loUb : [     0 ..  65,536)  2 x 32 x 256 fp32 (pingpong S aliased with pingpong O_tmp!)
    //   lpUb      : [ 65,536 ..  98,304) 2 x 32 x 256 bf16 (pingpong P)
    //   goUb      : [ 98,304 .. 163,840) 64 x 256 fp32 (resident accumulator)
    //   tvUb      : [163,840 .. 172,032) 2048 fp32 (reduce/brcb scratch: 32*256/64*8=1024 + 1024 stage2)
    //   lmUb      : [172,032 .. 173,056) 256 fp32
    //   hmUb      : [173,056 .. 174,080) 256 fp32
    //   gmUb      : [174,080 .. 175,104) 256 fp32
    //   llUb      : [175,104 .. 176,128) 256 fp32
    //   glUb      : [176,128 .. 177,152) 256 fp32
    //   dmUb      : [177,152 .. 180,224) 3 x 256 fp32 (stages 0..2)
    //   ubAddMask : [180,224 .. 189,440) 9 x 256 fp32 (up to 9 sub-queries/sub-block)
    //   ubMaskU16 : [189,440 .. 189,952) 256 u16
    //   ubBitPat  : [189,952 .. 190,464) 256 u16
    //   ubAndU16  : [190,464 .. 190,976) 256 u16
    //   ubAndH16  : [190,976 .. 195,584) 9 x 256 f16 (batched mask cast!)
    static constexpr uint32_t kSoftmaxTileElems = 8192u;  // 32 rows * 256 cols
    static constexpr uint32_t kFloatBlockSize = 8u;
    static constexpr uint32_t kFloatVecSize = 64u;
    static constexpr uint32_t kHalfBlockSize = 16u;
    static constexpr uint32_t kReduceUbOffset = 1024u;
    static constexpr uint32_t kMaxRowSubCore = 256u;

    __aicore__ inline CompactRuns() {}

#ifdef __DAV_C220_VEC__
    __aicore__ inline void SetVecMask(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t temp = static_cast<uint64_t>(len) % 64ull;
        for (uint64_t i = 0; i < temp; ++i) {
            mask |= (1ull << i);
        }
        if (len == 128 || len == 0) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= 64) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    __aicore__ inline void SetBlockReduceMask(int32_t len)
    {
        if (len > 8 || len < 1) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        uint64_t subMask = (1ull << len) - 1ull;
        uint64_t maskValue = (subMask << 48) + (subMask << 32) + (subMask << 16) + subMask + (subMask << 56) +
                             (subMask << 40) + (subMask << 24) + (subMask << 8);
        AscendC::SetVectorMask<int8_t>(maskValue, maskValue);
    }

    __aicore__ inline void RowmaxTile(const AscendC::LocalTensor<float> &srcUb,
                                      const AscendC::LocalTensor<float> &dstUb, const AscendC::LocalTensor<float> &tvUb,
                                      uint32_t numRowsRound, uint32_t colNum, uint32_t colPad)
    {
        if (colNum == 256u) {
            AscendC::BlockReduceMax<float, false>(tvUb, srcUb, numRowsRound * colPad / kFloatVecSize, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMask(32);
            AscendC::BlockReduceMax<float, false>(tvUb[kReduceUbOffset], tvUb, numRowsRound, 0, 1, 1, 4);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask(4);
            AscendC::BlockReduceMax<float, false>(dstUb, tvUb[kReduceUbOffset],
                                                  CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        if (colNum >= kFloatVecSize) {
            AscendC::BlockReduceMax<float, false>(tvUb, srcUb, numRowsRound, 0, 1, 1, colPad / kFloatBlockSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(dstUb, tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize),
                                                  0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t ci = 1u; ci < colNum / kFloatVecSize; ++ci) {
                AscendC::BlockReduceMax<float, false>(tvUb, srcUb[ci * kFloatVecSize], numRowsRound, 0, 1, 1,
                                                      colPad / kFloatBlockSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceMax<float, false>(
                    tvUb[kReduceUbOffset], tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetVecMask(numRowsRound);
                AscendC::Max<float, false>(dstUb, dstUb, tvUb[kReduceUbOffset], 1ull, 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
        }
        if (colNum % kFloatVecSize > 0u) {
            SetVecMask(colNum % kFloatVecSize);
            AscendC::BlockReduceMax<float, false>(tvUb, srcUb[(colNum / kFloatVecSize) * kFloatVecSize], numRowsRound,
                                                  0, 1, 1, colPad / kFloatBlockSize);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask(CeilDiv(colNum % kFloatVecSize, kFloatBlockSize));
            if (colNum < kFloatVecSize) {
                AscendC::BlockReduceMax<float, false>(
                    dstUb, tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::BlockReduceMax<float, false>(
                    tvUb[kReduceUbOffset], tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetVecMask(numRowsRound);
                AscendC::Max<float, false>(dstUb, dstUb, tvUb[kReduceUbOffset], 1ull, 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
    }

    __aicore__ inline void RowsumTile(const AscendC::LocalTensor<float> &srcUb,
                                      const AscendC::LocalTensor<float> &dstUb, const AscendC::LocalTensor<float> &tvUb,
                                      uint32_t numRowsRound, uint32_t colNum, uint32_t colPad)
    {
        if (colNum == 256u) {
            AscendC::BlockReduceSum<float, false>(tvUb, srcUb, numRowsRound * colPad / kFloatVecSize, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMask(32);
            AscendC::BlockReduceSum<float, false>(tvUb[kReduceUbOffset], tvUb, numRowsRound, 0, 1, 1, 4);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask(4);
            AscendC::BlockReduceSum<float, false>(dstUb, tvUb[kReduceUbOffset],
                                                  CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        if (colNum >= kFloatVecSize) {
            AscendC::BlockReduceSum<float, false>(tvUb, srcUb, numRowsRound, 0, 1, 1, colPad / kFloatBlockSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(dstUb, tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize),
                                                  0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t ci = 1u; ci < colNum / kFloatVecSize; ++ci) {
                AscendC::BlockReduceSum<float, false>(tvUb, srcUb[ci * kFloatVecSize], numRowsRound, 0, 1, 1,
                                                      colPad / kFloatBlockSize);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(
                    tvUb[kReduceUbOffset], tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetVecMask(numRowsRound);
                AscendC::Add<float, false>(dstUb, dstUb, tvUb[kReduceUbOffset], 1ull, 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
        }
        if (colNum % kFloatVecSize > 0u) {
            SetVecMask(colNum % kFloatVecSize);
            AscendC::BlockReduceSum<float, false>(tvUb, srcUb[(colNum / kFloatVecSize) * kFloatVecSize], numRowsRound,
                                                  0, 1, 1, colPad / kFloatBlockSize);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask(CeilDiv(colNum % kFloatVecSize, kFloatBlockSize));
            if (colNum < kFloatVecSize) {
                AscendC::BlockReduceSum<float, false>(
                    dstUb, tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::BlockReduceSum<float, false>(
                    tvUb[kReduceUbOffset], tvUb, CeilDiv(numRowsRound * kFloatBlockSize, kFloatVecSize), 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetVecMask(numRowsRound);
                AscendC::Add<float, false>(dstUb, dstUb, tvUb[kReduceUbOffset], 1ull, 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
    }

    __aicore__ inline void RunOnlineSoftmax16(
        AscendC::GlobalTensor<ElementP> gP, AscendC::GlobalTensor<float> gS, const AscendC::LocalTensor<float> &lsUb,
        const AscendC::LocalTensor<ElementP> &lpUb, const AscendC::LocalTensor<float> &tvUb,
        const AscendC::LocalTensor<float> &lmUb, const AscendC::LocalTensor<float> &hmUb,
        const AscendC::LocalTensor<float> &gmUb, const AscendC::LocalTensor<float> &llUb,
        const AscendC::LocalTensor<float> &glUb, const AscendC::LocalTensor<float> &dmUb,
        const AscendC::LocalTensor<float> &ubAddMask, uint32_t rSubStart, uint32_t rSubLen, uint32_t colNum,
        uint32_t colPad, uint32_t headsPerQuery, uint32_t pFirst, bool applyMask, bool isFirstTile, uint32_t stageId)
    {
        if (rSubLen == 0u) {
            NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady_);
            return;
        }
        const uint32_t rowTile = 32u;
        const uint32_t rowLoops = (rSubLen + rowTile - 1u) / rowTile;

        for (uint32_t rli = 0u; rli < rowLoops + 1u; ++rli) {
            if (rli < rowLoops) {
                const uint32_t pp = rli & 1u;
                const uint32_t rOff = rli * rowTile;
                const uint32_t rCnt = min(rowTile, rSubLen - rOff);
                const uint64_t gmOff = static_cast<uint64_t>(rSubStart + rOff) * colPad;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(pp));
                AscendC::DataCopy(lsUb[pp * kSoftmaxTileElems], gS[gmOff], rCnt * colPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(pp));
            }
            if (rli >= 1u) {
                const uint32_t drli = rli - 1u;
                const uint32_t pp = drli & 1u;
                const uint32_t rOff = drli * rowTile;
                const uint32_t rCnt = min(rowTile, rSubLen - rOff);
                const uint32_t rCntRound = RoundUp(rCnt, kFloatBlockSize);
                const uint32_t sOff = pp * kSoftmaxTileElems;
                const uint32_t dmOff = stageId * kMaxRowSubCore + rOff;
                const uint64_t gmOff = static_cast<uint64_t>(rSubStart + rOff) * colPad;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(pp));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                AscendC::Muls<float, false>(lsUb[sOff], lsUb[sOff], scaleValue_, 1ull,
                                            CeilDiv(rCnt * colPad, kFloatVecSize),
                                            AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                if (applyMask) {
                    if (colPad == 256u && headsPerQuery >= 2u && ((rSubStart + rOff) % headsPerQuery == 0u) &&
                        (rCnt % headsPerQuery == 0u)) {
                        const uint32_t qBlocks = rCnt / headsPerQuery;
                        const uint32_t piBase = (rSubStart + rOff) / headsPerQuery - pFirst;
                        for (uint32_t qb = 0u; qb < qBlocks; ++qb) {
                            const uint32_t rowBase = sOff + qb * headsPerQuery * 256u;
                            const uint32_t mBase = (piBase + qb) * 256u;
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                AscendC::Add<float, false>(lsUb[rowBase + sub * kFloatVecSize],
                                                           lsUb[rowBase + sub * kFloatVecSize],
                                                           ubAddMask[mBase + sub * kFloatVecSize], 1ull, headsPerQuery,
                                                           AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 0));
                            }
                        }
                    } else {
                        for (uint32_t r = 0u; r < rCnt; ++r) {
                            const uint32_t pi = (rSubStart + rOff + r) / headsPerQuery - pFirst;
                            AscendC::Add(lsUb[sOff + r * colPad], lsUb[sOff + r * colPad], ubAddMask[pi * 256u],
                                         colPad);
                        }
                        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }

                RowmaxTile(lsUb[sOff], lmUb[rOff], tvUb, rCntRound, colNum, colPad);

                if (isFirstTile) {
                    AscendC::DataCopy(hmUb[rOff], lmUb[rOff],
                                      AscendC::DataCopyParams(1, rCntRound / kFloatBlockSize, 0, 0));
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    SetVecMask(rCnt);
                    AscendC::Max<float, false>(hmUb[rOff], lmUb[rOff], gmUb[rOff], 1ull, 1,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub<float, false>(dmUb[dmOff], gmUb[rOff], hmUb[rOff], 1ull, 1,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp<float, false>(dmUb[dmOff], dmUb[dmOff], 1ull, 1,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::DataCopy(gmUb[rOff], hmUb[rOff],
                                  AscendC::DataCopyParams(1, rCntRound / kFloatBlockSize, 0, 0));
                AscendC::PipeBarrier<PIPE_V>();

                // S = exp(S - hm)
                AscendC::Brcb(tvUb.template ReinterpretCast<uint32_t>(),
                              hmUb[rOff].template ReinterpretCast<uint32_t>(), rCntRound / kFloatBlockSize,
                              AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t sub = 0u; sub < colNum / kFloatVecSize; ++sub) {
                    AscendC::Sub<float, false>(
                        lsUb[sOff + sub * kFloatVecSize], lsUb[sOff + sub * kFloatVecSize], tvUb, 1ull, rCnt,
                        AscendC::BinaryRepeatParams(1, 1, 0, colPad / kFloatBlockSize, colPad / kFloatBlockSize, 1));
                }
                if (colNum % kFloatVecSize > 0u) {
                    SetVecMask(colNum % kFloatVecSize);
                    const uint32_t tailOff = (colNum / kFloatVecSize) * kFloatVecSize;
                    AscendC::Sub<float, false>(
                        lsUb[sOff + tailOff], lsUb[sOff + tailOff], tvUb, 1ull, rCnt,
                        AscendC::BinaryRepeatParams(1, 1, 0, colPad / kFloatBlockSize, colPad / kFloatBlockSize, 1));
                    AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp<float, false>(lsUb[sOff], lsUb[sOff], 1ull, CeilDiv(rCnt * colPad, kFloatVecSize),
                                           AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(static_cast<AscendC::TEventID>(pp));
                AscendC::Cast<ElementP, float, false>(lpUb[sOff], lsUb[sOff], AscendC::RoundMode::CAST_RINT, 1ull,
                                                      CeilDiv(rCnt * colPad, kFloatVecSize),
                                                      AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(pp));

                // Launch MTE3 store of P to GM IMMEDIATELY so it overlaps with RowsumTile on PIPE_V
                // and signals softmaxReady_ to AIC as early as possible.
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(pp));
                AscendC::DataCopy(gP[gmOff], lpUb[sOff], rCnt * colPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(static_cast<AscendC::TEventID>(pp));
                if (drli == rowLoops - 1u) {
                    NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady_);
                }

                RowsumTile(lsUb[sOff], llUb[rOff], tvUb, rCntRound, colNum, colPad);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(pp));

                if (isFirstTile) {
                    AscendC::DataCopy(glUb[rOff], llUb[rOff],
                                      AscendC::DataCopyParams(1, rCntRound / kFloatBlockSize, 0, 0));
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    SetVecMask(rCnt);
                    AscendC::Mul<float, false>(glUb[rOff], dmUb[dmOff], glUb[rOff], 1ull, 1,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add<float, false>(glUb[rOff], glUb[rOff], llUb[rOff], 1ull, 1,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                }
            }
        }
    }

    __aicore__ inline void RunZeroSpillRescaleO16(
        AscendC::GlobalTensor<float> gO, AscendC::GlobalTensor<float> gOTmp, AscendC::GlobalTensor<float> gLse,
        const AscendC::LocalTensor<float> &loUb, const AscendC::LocalTensor<float> &goUb,
        const AscendC::LocalTensor<float> &tvUb, const AscendC::LocalTensor<float> &dmUb,
        const AscendC::LocalTensor<float> &glUb, const AscendC::LocalTensor<float> &gmUb, uint32_t rSubStart,
        uint32_t rSubLen, uint32_t embed, bool isFirstTile, bool isLastTile, uint32_t stageId)
    {
        if (rSubLen == 0u) {
            return;
        }
        const uint32_t halfStep = 32u;
        const uint32_t numHalves = (rSubLen + halfStep - 1u) / halfStep;

        if (!isFirstTile) {
            // Double-buffered MTE2 prefetch of BOTH O_tmp halves into loUb[0..1] (aliased with lsUb)
            // before starting Vector Mul+Add so MTE2 runs completely in parallel with PIPE_V.
            for (uint32_t h = 0u; h < numHalves; ++h) {
                const uint32_t rOff = h * halfStep;
                const uint32_t rCnt = min(halfStep, rSubLen - rOff);
                const uint64_t gmInOff = static_cast<uint64_t>(rSubStart + rOff) * embed;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(h));
                AscendC::DataCopy(loUb[h * kSoftmaxTileElems], gOTmp[gmInOff], rCnt * embed);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(h));
            }
        }

        for (uint32_t h = 0u; h < numHalves; ++h) {
            const uint32_t rOff = h * halfStep;
            const uint32_t rCnt = min(halfStep, rSubLen - rOff);
            const uint32_t rCntRound = RoundUp(rCnt, kFloatBlockSize);
            const uint32_t goOff = rOff * embed;
            const uint64_t gmInOff = static_cast<uint64_t>(rSubStart + rOff) * embed;

            if (isFirstTile) {
                AscendC::DataCopy(goUb[goOff], gOTmp[gmInOff], rCnt * embed);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            } else {
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                AscendC::Brcb(tvUb.template ReinterpretCast<uint32_t>(),
                              dmUb[stageId * kMaxRowSubCore + rOff].template ReinterpretCast<uint32_t>(),
                              rCntRound / kFloatBlockSize, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t vi = 0u; vi < embed / kFloatVecSize; ++vi) {
                    AscendC::Mul<float, false>(
                        goUb[goOff + vi * kFloatVecSize], goUb[goOff + vi * kFloatVecSize], tvUb, 1ull, rCnt,
                        AscendC::BinaryRepeatParams(1, 1, 0, embed / kFloatBlockSize, embed / kFloatBlockSize, 1));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(h));
                AscendC::Add<float, false>(goUb[goOff], goUb[goOff], loUb[h * kSoftmaxTileElems], 1ull,
                                           CeilDiv(rCnt * embed, kFloatVecSize),
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(h));
            }

            if (isLastTile) {
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                AscendC::Brcb(tvUb.template ReinterpretCast<uint32_t>(),
                              glUb[rOff].template ReinterpretCast<uint32_t>(), rCntRound / kFloatBlockSize,
                              AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t vi = 0u; vi < embed / kFloatVecSize; ++vi) {
                    AscendC::Div<float, false>(
                        goUb[goOff + vi * kFloatVecSize], goUb[goOff + vi * kFloatVecSize], tvUb, 1ull, rCnt,
                        AscendC::BinaryRepeatParams(1, 1, 0, embed / kFloatBlockSize, embed / kFloatBlockSize, 1));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::DataCopy(gO[gmInOff], goUb[goOff], rCnt * embed);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            }
        }

        if (isLastTile) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            AscendC::Ln<float, false>(glUb, glUb, 1ull, CeilDiv(rSubLen, kFloatVecSize),
                                      AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(glUb, glUb, gmUb, 1ull, CeilDiv(rSubLen, kFloatVecSize),
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::DataCopyPad(gLse[rSubStart], glUb,
                                 AscendC::DataCopyExtParams(1, rSubLen * sizeof(float), 0, 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        }
    }
#endif

    __aicore__ inline void operator()(SasaKernelParamsArch22 const &params)
    {
        __gm__ optiling::SglQsaPrefillRunsTilingData *tilingData =
            reinterpret_cast<__gm__ optiling::SglQsaPrefillRunsTilingData *>(params.tiling);
        FetchTilingData(tilingData);

        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ *)params.q);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK *)params.k);
        AscendC::GlobalTensor<ElementV> gV;
        gV.SetGlobalBuffer((__gm__ ElementV *)params.v);
        AscendC::GlobalTensor<uint64_t> gDmaCmds;
        gDmaCmds.SetGlobalBuffer((__gm__ uint64_t *)params.selectIdx);
        AscendC::GlobalTensor<int32_t> gDmaCnts;
        gDmaCnts.SetGlobalBuffer((__gm__ int32_t *)params.blockTable + static_cast<uint64_t>(maxQSeqlen_) * 2048);
        AscendC::GlobalTensor<int32_t> gSelectNumIdx;
        gSelectNumIdx.SetGlobalBuffer((__gm__ int32_t *)params.selectNumIdx);
        AscendC::GlobalTensor<uint16_t> gValidMask16;
        gValidMask16.SetGlobalBuffer((__gm__ uint16_t *)params.blockTable);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO *)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float *)params.softmaxLse);

        uint64_t identityIdxSize = RoundUp(static_cast<uint64_t>(topK_) * sizeof(int32_t), static_cast<uint64_t>(512));
        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS *)(params.workSpace + identityIdxSize));
        AscendC::GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP *)(params.workSpace + identityIdxSize + mm1OutSize_));
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer(
            (__gm__ ElementOTmp *)(params.workSpace + identityIdxSize + mm1OutSize_ + smOnlineOutSize_));

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

#ifdef __DAV_C220_CUBE__
        for (uint32_t e = 0u; e < 8u; ++e) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<AscendC::TEventID>(e));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<AscendC::TEventID>(e));
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        // L1 budget = 128*256*2 (64 KB Q) + 2*256*256*2 (256 KB K) + 2*64*256*2 (64 KB P) + 256*256*2 (128 KB V) = 512
        // KB.
        static constexpr uint32_t L1_QK_SIZE =
            BlockMmadQK::L1TileShape::M * BlockMmadQK::L1TileShape::K * sizeof(ElementQ) +
            BlockMmadQK::L1TileShape::N * BlockMmadQK::L1TileShape::K * sizeof(ElementK) * 2;
        BlockMmadQK blockMmadQK(resource);
        BlockMmadPV blockMmadPV(resource, L1_QK_SIZE);
        coreIdx = AscendC::GetBlockIdx();
#endif

#ifdef __DAV_C220_VEC__
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

        auto lsUb = resource.ubBuf.template GetBufferByByte<float>(0);
        auto loUb = resource.ubBuf.template GetBufferByByte<float>(0);
        auto lpUb = resource.ubBuf.template GetBufferByByte<ElementP>(65536);
        auto goUb = resource.ubBuf.template GetBufferByByte<float>(98304);
        auto tvUb = resource.ubBuf.template GetBufferByByte<float>(163840);
        auto lmUb = resource.ubBuf.template GetBufferByByte<float>(172032);
        auto hmUb = resource.ubBuf.template GetBufferByByte<float>(173056);
        auto gmUb = resource.ubBuf.template GetBufferByByte<float>(174080);
        auto llUb = resource.ubBuf.template GetBufferByByte<float>(175104);
        auto glUb = resource.ubBuf.template GetBufferByByte<float>(176128);
        auto dmUb = resource.ubBuf.template GetBufferByByte<float>(177152);
        auto ubAddMask = resource.ubBuf.template GetBufferByByte<float>(180224);
        auto ubMaskU16 = resource.ubBuf.template GetBufferByByte<uint16_t>(189440);
        auto ubMaskZ16 = resource.ubBuf.template GetBufferByByte<int16_t>(189440);
        auto ubBitPatU16 = resource.ubBuf.template GetBufferByByte<uint16_t>(189952);
        auto ubAndU16 = resource.ubBuf.template GetBufferByByte<uint16_t>(190464);
        auto ubAndI16 = resource.ubBuf.template GetBufferByByte<int16_t>(190464);
        auto ubAndH16 = resource.ubBuf.template GetBufferByByte<half>(190976);

        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif

        const uint32_t qGroup = 16u;
        const uint32_t headsPerQuery = groupSize_ / qGroup;
        const int64_t strideQO = static_cast<int64_t>(qHeads_) * embed_;
        const int64_t strideKVRow = kvHeads_ * embed_;
        const uint32_t embedRound = RoundUp(embed_, 16u);

        for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum_; taskIdx += coreNum) {
            const uint32_t qToken = taskIdx / kvHeads_;
            const uint32_t kvHeadIdx = taskIdx % kvHeads_;
            const uint32_t originalRow = qToken * qGroup;
            if (originalRow >= maxQSeqlen_) {
                continue;
            }
            const uint32_t queries = min(qGroup, maxQSeqlen_ - originalRow);
            uint32_t step = 1u;

            for (uint32_t sub = 0u; sub < queries; sub += step) {
                const uint32_t descriptorRow = originalRow + sub;
                const int64_t cntBase = static_cast<int64_t>(descriptorRow) * 16ll;
                const int32_t rawValid = gSelectNumIdx.GetValue(cntBase + 0);
                const int32_t rawStep = gSelectNumIdx.GetValue(cntBase + 1);
                const uint64_t sharedTileBits =
                    static_cast<uint32_t>(gSelectNumIdx.GetValue(cntBase + 2)) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(gSelectNumIdx.GetValue(cntBase + 3))) << 32u);

                step = (rawStep > 0) ? static_cast<uint32_t>(rawStep) : 1u;
                if (sub + step > queries) {
                    step = queries - sub;
                }

                uint32_t validCount = (rawValid > 0) ? static_cast<uint32_t>(rawValid) : 0u;
                if (validCount == 0u) {
                    step = 1u;
#ifdef __DAV_C220_VEC__
                    // Only one vector subcore needs to clear an empty query.
                    const uint32_t emptyRowNum = headsPerQuery;
                    const uint32_t emptyQHeadStart = kvHeadIdx * groupSize_ + sub * headsPerQuery;
                    const int64_t emptyLseOff = static_cast<int64_t>(qToken) * qHeads_ + emptyQHeadStart;
                    if (AscendC::GetSubBlockIdx() == 0u) {
                        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                        AscendC::Duplicate<float>(gmUb, -1.0e38f, RoundUp(emptyRowNum, 8u));
                        AscendC::Duplicate<float>(loUb, 0.f, emptyRowNum * 256);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID7);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID7);
                        AscendC::DataCopyPad(gLse[emptyLseOff], gmUb,
                                             AscendC::DataCopyExtParams(1, emptyRowNum * sizeof(float), 0, 0, 0));
                        AscendC::DataCopy(gO[emptyLseOff * 256], loUb, emptyRowNum * 256);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
                    }
#endif
                    continue;
                }
                const bool raw = gSelectNumIdx.GetValue(cntBase + 4) == 0;
                validCount = min(validCount, raw ? 2048u : min(16384u, step * 2048u));

                const uint32_t rowNum = step * headsPerQuery;
                const uint32_t rowNumRound = RoundUp(rowNum, 16u);
                const uint32_t qHeadStart = kvHeadIdx * groupSize_ + sub * headsPerQuery;
                const int64_t gmOffsetQ =
                    static_cast<int64_t>(qToken) * strideQO + static_cast<int64_t>(qHeadStart) * embed_;
                const int64_t gmOffsetO = gmOffsetQ;
                const int64_t gmOffsetLse = static_cast<int64_t>(qToken) * qHeads_ + qHeadStart;

                const uint32_t kvSLoopNum = (validCount + 255u) / 256u;
                uint32_t validTileSize[64];
                for (uint32_t j = 0u; j < kvSLoopNum; ++j) {
                    validTileSize[j] = min(static_cast<uint32_t>(256), validCount - j * 256u);
                }

#ifdef __DAV_C220_CUBE__
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
                LayoutQ gmQLayout(rowNum, embed_);
                uint32_t groupSizeAct = rowNum;
                blockMmadQK.loadQGM(gQ[gmOffsetQ], gmQLayout, rowNum, groupSizeAct, embed_);

                const int64_t gmOffsetK = static_cast<int64_t>(kvHeadIdx) * embed_;
                const int64_t gmOffsetV = gmOffsetK;
                const int64_t dmaCmdRowBase = static_cast<int64_t>(descriptorRow) * 1056u;
                const int64_t dmaCntRowBase = static_cast<int64_t>(descriptorRow) * kMaxTiles;

                uint64_t dmaRing[MAX_CROSS_CORE_BUF_STAGES][kDmaPerTile];
                uint32_t dmaRingCnt[MAX_CROSS_CORE_BUF_STAGES];
                for (uint32_t s = 0u; s < MAX_CROSS_CORE_BUF_STAGES; ++s) {
                    dmaRingCnt[s] = 0u;
                }

                struct IssueLoadK16 {
                    BlockMmadQK *qk;
                    AscendC::GlobalTensor<ElementK> gKHead;
                    AscendC::GlobalTensor<uint64_t> gCmds;
                    AscendC::GlobalTensor<int32_t> gCnts;
                    const uint32_t *tileSizes;
                    uint64_t (*ring)[kDmaPerTile];
                    uint32_t *ringCnt;
                    int64_t cmdRowBase;
                    int64_t cntRowBase;
                    uint32_t embed;
                    uint32_t strideKV;
                    bool raw;
                    uint32_t capacity;

                    __aicore__ inline void LoadTile(uint32_t tileIdx) const
                    {
                        const uint32_t buf = tileIdx & 1u;
                        const AscendC::TEventID ev = static_cast<AscendC::TEventID>(5u + buf);
                        const uint32_t st = tileIdx % MAX_CROSS_CORE_BUF_STAGES;
                        const uint32_t numDma =
                            raw ? tileSizes[tileIdx]
                                : min(64u, static_cast<uint32_t>(gCnts.GetValue(cntRowBase + tileIdx)));
                        ringCnt[st] = numDma;
                        const int64_t off = cmdRowBase + static_cast<int64_t>(tileIdx) * (raw ? 128u : kDmaPerTile);
                        qk->LoadKCompact(gKHead, gCmds[off], raw, capacity, numDma, ring[st], embed, tileSizes[tileIdx],
                                         strideKV, buf, ev, ev);
                    }
                };

                struct NextKCallback16 {
                    IssueLoadK16 loader;
                    uint32_t nextTile;
                    bool active;

                    __aicore__ inline void operator()() const
                    {
                        if (active) {
                            loader.LoadTile(nextTile);
                        }
                    }
                };

                const IssueLoadK16 kLoader{&blockMmadQK,
                                           gK[gmOffsetK],
                                           gDmaCmds,
                                           gDmaCnts,
                                           validTileSize,
                                           dmaRing,
                                           dmaRingCnt,
                                           dmaCmdRowBase,
                                           dmaCntRowBase,
                                           embed_,
                                           static_cast<uint32_t>(strideKVRow),
                                           raw,
                                           maxBlocksPerBatch_};
                kLoader.LoadTile(0u);
#endif

#ifdef __DAV_C220_VEC__
                const uint32_t subIdx = AscendC::GetSubBlockIdx();
                const uint32_t qNSplit = rowNum / 2u;
                const uint32_t rSubStart = (rowNum == 1u) ? 0u : (subIdx * qNSplit);
                const uint32_t rSubLen =
                    (rowNum == 1u) ? ((subIdx == 1u) ? 1u : 0u) : ((subIdx == 1u) ? (rowNum - qNSplit) : qNSplit);
                const uint32_t pFirst = (rSubLen > 0u) ? (rSubStart / headsPerQuery) : 0u;
                const uint32_t pLast = (rSubLen > 0u) ? ((rSubStart + rSubLen - 1u) / headsPerQuery) : 0u;
                const uint32_t pCnt = (rSubLen > 0u) ? (pLast - pFirst + 1u) : 0u;
#endif

                for (uint32_t kvBlockIdx = 0u; kvBlockIdx < kvSLoopNum + PRE_LAUNCH; ++kvBlockIdx) {
                    if (kvBlockIdx < kvSLoopNum) {
                        const uint32_t kvSTileSizeAct = validTileSize[kvBlockIdx];
                        const uint32_t stageId = kvBlockIdx % MAX_CROSS_CORE_BUF_STAGES;
                        const uint64_t gmOffsetS =
                            static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * MAX_CROSS_CORE_BUF_STAGES +
                            static_cast<uint64_t>(stageId) * WORKSPACE_BLOCK_SIZE_DB;

#ifdef __DAV_C220_CUBE__
                        if (kvBlockIdx < PRE_LAUNCH) {
                            if (kvBlockIdx + 1u < kvSLoopNum) {
                                kLoader.LoadTile(kvBlockIdx + 1u);
                            }
                        } else {
                            const uint32_t pvTile = kvBlockIdx - PRE_LAUNCH;
                            const uint32_t st = pvTile % MAX_CROSS_CORE_BUF_STAGES;
                            blockMmadPV.LoadVFromCache(gV[gmOffsetV], dmaRing[st],
                                                       gDmaCmds[dmaCmdRowBase + pvTile * 128u], raw, maxBlocksPerBatch_,
                                                       dmaRingCnt[st], validTileSize[pvTile], embed_,
                                                       static_cast<uint32_t>(strideKVRow));
                        }

                        LayoutS ubSLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16u));
                        const uint32_t kBuf = kvBlockIdx & 1u;
                        const AscendC::TEventID kEv = static_cast<AscendC::TEventID>(5u + kBuf);
                        blockMmadQK.ComputeQK(gS[gmOffsetS], ubSLayout, rowNum, kvSTileSizeAct, embed_, kBuf, kEv, kEv);
                        NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady_);
#endif

#ifdef __DAV_C220_VEC__
                        const uint64_t gmOffsetP = gmOffsetS;
                        const uint32_t colPad = RoundUp(kvSTileSizeAct, 16u);
                        const bool applyMask = (((sharedTileBits >> kvBlockIdx) & 1u) == 0u && rSubLen > 0u);

                        // Pre-expand 16-bit membership mask before waiting on qkReady_.
                        if (applyMask) {
                            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                            AscendC::Duplicate<int16_t>(ubMaskZ16, static_cast<int16_t>(0), 256);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);

                            AscendC::DataCopyPad(
                                ubMaskU16, gValidMask16[static_cast<int64_t>(descriptorRow) * 4096u + kvBlockIdx * 256],
                                AscendC::DataCopyExtParams(1, kvSTileSizeAct * 2u, 0, 0, 0),
                                AscendC::DataCopyPadExtParams<uint16_t>(false, 0, 0, 0));
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);

                            for (uint32_t pi = 0u; pi < pCnt; ++pi) {
                                const uint32_t bitIdx = pFirst + pi;
                                const uint16_t bitMask16 = static_cast<uint16_t>(1u << bitIdx);
                                AscendC::Duplicate<uint16_t>(ubBitPatU16, bitMask16, 256);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::And(ubAndU16, ubMaskU16, ubBitPatU16, 256);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Cast(ubAndH16[pi * 256u], ubAndI16, AscendC::RoundMode::CAST_NONE, 256);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            const uint32_t maskTotal = pCnt * 256u;
                            AscendC::Cast(ubAddMask, ubAndH16, AscendC::RoundMode::CAST_NONE, maskTotal);
                            AscendC::PipeBarrier<PIPE_V>();
                            if (pFirst + pCnt - 1u == 15u) {
                                const uint32_t off15 = (pCnt - 1u) * 256u;
                                AscendC::Abs(ubAddMask[off15], ubAddMask[off15], 256);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            AscendC::Mins(ubAddMask, ubAddMask, 1.0f, maskTotal);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Adds(ubAddMask, ubAddMask, -1.0f, maskTotal);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(ubAddMask, ubAddMask, 1.0e20f, maskTotal);
                            AscendC::PipeBarrier<PIPE_V>();
                        }

                        NpuArch::Arch::CrossCoreWaitFlag(qkReady_);

                        RunOnlineSoftmax16(gP[gmOffsetP], gS[gmOffsetS], lsUb, lpUb, tvUb, lmUb, hmUb, gmUb, llUb, glUb,
                                           dmUb, ubAddMask, rSubStart, rSubLen, kvSTileSizeAct, colPad, headsPerQuery,
                                           pFirst, applyMask, (kvBlockIdx == 0u), stageId);
#endif
                    }

                    if (kvBlockIdx >= PRE_LAUNCH) {
                        const uint32_t kvBlockIdxDe = kvBlockIdx - PRE_LAUNCH;
                        const uint32_t kvSTileSizeAct = validTileSize[kvBlockIdxDe];
                        const uint32_t stageId = kvBlockIdxDe % MAX_CROSS_CORE_BUF_STAGES;
                        const uint64_t gmOffsetP =
                            static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * MAX_CROSS_CORE_BUF_STAGES +
                            static_cast<uint64_t>(stageId) * WORKSPACE_BLOCK_SIZE_DB;
                        const uint64_t gmOffsetOTmp = gmOffsetP;

#ifdef __DAV_C220_CUBE__
                        if (kvBlockIdx >= kvSLoopNum) {
                            const uint32_t st = kvBlockIdxDe % MAX_CROSS_CORE_BUF_STAGES;
                            blockMmadPV.LoadVFromCache(gV[gmOffsetV], dmaRing[st],
                                                       gDmaCmds[dmaCmdRowBase + kvBlockIdxDe * 128u], raw,
                                                       maxBlocksPerBatch_, dmaRingCnt[st], kvSTileSizeAct, embed_,
                                                       static_cast<uint32_t>(strideKVRow));
                        }

                        LayoutP ubPLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16u));
                        LayoutOTmp ubOTmpLayout(rowNumRound, embedRound);
                        GemmCoord actualBlockShapePV{rowNum, embed_, kvSTileSizeAct};

                        const NextKCallback16 nextK{kLoader, kvBlockIdx + 1u, (kvBlockIdx + 1u < kvSLoopNum)};
                        blockMmadPV.ComputePV(gP[gmOffsetP], gOTmp[gmOffsetOTmp], ubPLayout, ubOTmpLayout,
                                              actualBlockShapePV, softmaxReady_, nextK);
                        NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady_);
#endif

#ifdef __DAV_C220_VEC__
                        NpuArch::Arch::CrossCoreWaitFlag(pvReady_);
                        RunZeroSpillRescaleO16(gO[gmOffsetO], gOTmp[gmOffsetOTmp], gLse[gmOffsetLse], loUb, goUb, tvUb,
                                               dmUb, glUb, gmUb, rSubStart, rSubLen, embed_, (kvBlockIdxDe == 0u),
                                               (kvBlockIdxDe == kvSLoopNum - 1u), stageId);
#endif
                    }
                }
            }
        }

#ifdef __DAV_C220_CUBE__
        for (uint32_t e = 0u; e < 8u; ++e) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<AscendC::TEventID>(e));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<AscendC::TEventID>(e));
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
#endif

#ifdef __DAV_C220_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void FetchTilingData(__gm__ optiling::SglQsaPrefillRunsTilingData *tilingData)
    {
        batch_ = tilingData->batch;
        qHeads_ = tilingData->numHeads;
        kvHeads_ = tilingData->kvHeads;
        embed_ = tilingData->embeddingSize;
        blockSize_ = tilingData->blockSize;
        topK_ = tilingData->topK;
        maxBlocksPerBatch_ = tilingData->maxBlocksPerBatch;
        totalTaskNum_ = tilingData->totalTaskNum;
        firstBatchTaskNum_ = tilingData->firstBatchTaskNum;
        scaleValue_ = tilingData->scaleValue;
        maxQSeqlen_ = tilingData->maxQSeqlen;
        groupSize_ = tilingData->groupSize;
        mm1OutSize_ = tilingData->mm1OutSize;
        smOnlineOutSize_ = tilingData->smOnlineOutSize;
        mm2OutSize_ = tilingData->mm2OutSize;
        updateSize_ = tilingData->updateSize;
    }

private:
    Arch::Resource<ArchTag> resource;
    Arch::CrossCoreFlag qkReady_{QK_READY_ID};
    Arch::CrossCoreFlag softmaxReady_{SOFTMAX_READY_ID};
    Arch::CrossCoreFlag pvReady_{PV_READY_ID};
    uint32_t batch_;
    uint32_t qHeads_;
    uint32_t kvHeads_;
    uint32_t embed_;
    uint32_t blockSize_;
    uint32_t topK_;
    uint32_t maxBlocksPerBatch_;
    uint32_t totalTaskNum_;
    uint32_t firstBatchTaskNum_;
    float scaleValue_;
    uint32_t maxQSeqlen_;
    uint32_t groupSize_;
    uint64_t mm1OutSize_;
    uint64_t smOnlineOutSize_;
    uint64_t mm2OutSize_;
    uint64_t updateSize_;
};

}  // namespace SasaKernelArch22
