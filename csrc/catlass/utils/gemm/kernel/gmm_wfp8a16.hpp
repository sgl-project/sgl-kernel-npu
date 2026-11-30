/**

This program is free software, you can redistribute it and/or modify.
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This file is a part of the CANN Open Software.
Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the
software repository for the full text of the License.
*/
#ifndef CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_FP8_W8A16_HPP
#define CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_FP8_W8A16_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

inline __gm__ struct OpSystemRunCfg g_opSystemRunCfg {
    Catlass::L2_OFFSET
};

namespace Catlass::Gemm::Kernel {

// Template for grouped matmul kernel. Compute grouped C = A * B
template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class ElementGroupList_>
class GroupedMatmulSliceMFP8W8A16
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementPrologueB = typename BlockMmad::PrologueB::ElementSrc;
    using LayoutPrologueB = typename BlockMmad::PrologueB::LayoutSrc;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    using ElementScale = typename BlockMmad::PrologueB::ElementScale;
    using LayoutScale = typename BlockMmad::PrologueB::LayoutScale;

    using MmadParams = typename BlockMmad::Params;
    using ElementGroupList = ElementGroupList_;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t kMaxCachedGroups = 512;

    /// Parameters structure
    struct Params {
        GemmCoord problemShape;
        uint32_t problemCount;
        GM_ADDR ptrGroupList;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrPrologueB;
        LayoutPrologueB layoutPrologueB;
        GM_ADDR ptrC;
        LayoutC layoutC;

        MmadParams mmadParams;
        GM_ADDR ptrPerGroupScale;
        LayoutScale layoutScale;
        uint32_t groupSize;
        GM_ADDR ptrWorkspace;

        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(GemmCoord const &problemShape_, uint32_t problemCount_, GM_ADDR ptrGroupList_, GM_ADDR ptrA_,
               LayoutA const &layoutA_, GM_ADDR ptrPrologueB_, LayoutPrologueB const &layoutPrologueB_, GM_ADDR ptrC_,
               LayoutC const &layoutC_, MmadParams const &mmadParams_, GM_ADDR ptrPerGroupScale_,
               LayoutScale layoutScale_, uint32_t groupSize_, GM_ADDR ptrWorkspace_)
            : problemShape(problemShape_),
              problemCount(problemCount_),
              ptrGroupList(ptrGroupList_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrPrologueB(ptrPrologueB_),
              layoutPrologueB(layoutPrologueB_),
              ptrC(ptrC_),
              layoutC(layoutC_),
              mmadParams(mmadParams_),
              ptrPerGroupScale(ptrPerGroupScale_),
              layoutScale(layoutScale_),
              groupSize(groupSize_),
              ptrWorkspace(ptrWorkspace_)
        {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint32_t problemCount;
        GM_ADDR ptrGroupList;
        GM_ADDR deviceA;
        LayoutA layoutA;
        GM_ADDR devicePrologueB;
        LayoutPrologueB layoutPrologueB;
        GM_ADDR deviceC;
        LayoutC layoutC;
        half deqScalar;
        half deqZeroPoint;
        GM_ADDR deviceScale;
        LayoutScale layoutScale;
        uint32_t groupSize;
        uint32_t aicoreNum;
    };

    static bool CanImplement(const Arguments &args)
    {
        return true;
    }

    static size_t GetWorkspaceSize(const Arguments &args)
    {
        return BlockMmad::STAGES * L1TileShape::K * L1TileShape::N * sizeof(ElementB) * args.aicoreNum;
    }

    static Params ToUnderlyingArguments(const Arguments &args, uint8_t *workspace)
    {
        Params params{args.problemShape,    args.problemCount,
                      args.ptrGroupList,    args.deviceA,
                      args.layoutA,         args.devicePrologueB,
                      args.layoutPrologueB, args.deviceC,
                      args.layoutC,         {{}, {args.deqScalar, args.deqZeroPoint}, {}},
                      args.deviceScale,     args.layoutScale,
                      args.groupSize,       workspace};
        return params;
    }

    CATLASS_HOST_DEVICE
    GroupedMatmulSliceMFP8W8A16() {}

    CATLASS_HOST_DEVICE
    ~GroupedMatmulSliceMFP8W8A16() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource, params.mmadParams);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(reinterpret_cast<__gm__ ElementGroupList *>(params.ptrGroupList));

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        LayoutB layoutBlockB{L1TileShape::K, L1TileShape::N};
        auto gmOffsetB = static_cast<int64_t>(coreIdx) * layoutBlockB.Capacity() * BlockMmad::STAGES;
        AscendC::GlobalTensor<ElementB> gmBlockB;
        gmBlockB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) + gmOffsetB);

        const int64_t n64 = static_cast<int64_t>(params.problemShape.n());
        const int64_t k64 = static_cast<int64_t>(params.problemShape.k());
        uint32_t startCoreIdx = 0;

        if (params.problemCount <= kMaxCachedGroups) {
            uint32_t groupStartM[kMaxCachedGroups];
            uint32_t groupM[kMaxCachedGroups];
            int64_t prevPrefix = 0;
            for (uint32_t g = 0; g < params.problemCount; ++g) {
                int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(g));
                groupStartM[g] = static_cast<uint32_t>(prevPrefix);
                groupM[g] = static_cast<uint32_t>(curPrefix - prevPrefix);
                prevPrefix = curPrefix;
            }

            // Two-pass LPT (heavy-first) scheduling for load balancing across skewed expert token counts:
            // Pass 0: heavy experts (currentM > 128); Pass 1: light experts (0 < currentM <= 128).
            for (uint32_t pass = 0; pass < 2; ++pass) {
                for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
                    uint32_t currentM = groupM[groupIdx];
                    if (currentM == 0) {
                        continue;
                    }
                    bool isHeavy = (currentM > 128);
                    if ((pass == 0 && !isHeavy) || (pass == 1 && isHeavy)) {
                        continue;
                    }

                    int64_t gmGroupOffsetA = static_cast<int64_t>(groupStartM[groupIdx]) * k64;
                    int64_t gmGroupOffsetC = static_cast<int64_t>(groupStartM[groupIdx]) * n64;

                    GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
                    LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
                    LayoutC layoutC = params.layoutC.GetTileLayout(inGroupProblemShape.GetCoordMN());

                    blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
                    uint32_t coreLoops = blockScheduler.GetCoreLoops();

                    uint32_t startLoopIdx =
                        (coreIdx < startCoreIdx) ? (coreIdx + coreNum - startCoreIdx) : (coreIdx - startCoreIdx);
                    for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                        GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                        GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                        MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                        MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                        int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                        int64_t gmOffsetC = layoutC.GetOffset(offsetC);

                        blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmBlockB, layoutBlockB,
                                  gmC[gmGroupOffsetC + gmOffsetC], layoutC, actualBlockShape);
                    }

                    startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
                }
            }
            return;
        }

        // Fallback for problemCount > kMaxCachedGroups
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetC = 0;
        int64_t prevPrefix = 0;
        for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
            int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(groupIdx));
            uint32_t currentM = static_cast<uint32_t>(curPrefix - prevPrefix);
            prevPrefix = curPrefix;
            if (currentM == 0) {
                continue;
            }
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutC layoutC = params.layoutC.GetTileLayout(inGroupProblemShape.GetCoordMN());

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            uint32_t startLoopIdx =
                (coreIdx < startCoreIdx) ? (coreIdx + coreNum - startCoreIdx) : (coreIdx - startCoreIdx);
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);

                blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmBlockB, layoutBlockB,
                          gmC[gmGroupOffsetC + gmOffsetC], layoutC, actualBlockShape);
            }

            gmGroupOffsetA += static_cast<int64_t>(currentM) * k64;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * n64;
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource, params.mmadParams);

        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(reinterpret_cast<__gm__ ElementGroupList *>(params.ptrGroupList));

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        LayoutB layoutBlockB{L1TileShape::K, L1TileShape::N};
        auto gmOffsetB = static_cast<int64_t>(coreIdx) * layoutBlockB.Capacity() * BlockMmad::STAGES;
        AscendC::GlobalTensor<ElementB> gmBlockB;
        gmBlockB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) + gmOffsetB);
        uint32_t groupSize = params.groupSize;

        const int64_t n64 = static_cast<int64_t>(params.problemShape.n());
        const int64_t k64 = static_cast<int64_t>(params.problemShape.k());
        const int64_t bStridePerGroup = k64 * n64;
        const int64_t sStridePerGroup = static_cast<int64_t>((params.problemShape.k() + groupSize - 1) / groupSize) *
                                        static_cast<int64_t>((params.problemShape.n() + groupSize - 1) / groupSize);

        uint32_t startCoreIdx = 0;

        if (params.problemCount <= kMaxCachedGroups) {
            uint32_t groupM[kMaxCachedGroups];
            int64_t prevPrefix = 0;
            for (uint32_t g = 0; g < params.problemCount; ++g) {
                int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(g));
                groupM[g] = static_cast<uint32_t>(curPrefix - prevPrefix);
                prevPrefix = curPrefix;
            }

            // Exact same deterministic two-pass heavy-first order as AIC
            for (uint32_t pass = 0; pass < 2; ++pass) {
                for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
                    uint32_t currentM = groupM[groupIdx];
                    if (currentM == 0) {
                        continue;
                    }
                    bool isHeavy = (currentM > 128);
                    if ((pass == 0 && !isHeavy) || (pass == 1 && isHeavy)) {
                        continue;
                    }

                    int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) * bStridePerGroup;
                    int64_t gmGroupOffsetS = static_cast<int64_t>(groupIdx) * sStridePerGroup;

                    GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
                    LayoutB layoutPrologueB = params.layoutPrologueB;
                    blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
                    uint32_t coreLoops = blockScheduler.GetCoreLoops();

                    AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
                    gmPrologueB.SetGlobalBuffer(
                        reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB + gmGroupOffsetB));
                    if (CeilDiv(currentM, L1TileShape::M) == 1) {
                        gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    }

                    AscendC::GlobalTensor<ElementScale> gmScaleFull;
                    gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(
                        params.ptrPerGroupScale + gmGroupOffsetS * sizeof(ElementScale)));

                    uint32_t startLoopIdx =
                        (coreIdx < startCoreIdx) ? (coreIdx + coreNum - startCoreIdx) : (coreIdx - startCoreIdx);
                    for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                        GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                        GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                        MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                        int64_t gmOffsetBLoc = layoutPrologueB.GetOffset(offsetB);
                        auto layoutBlockPrologueB = layoutPrologueB.GetTileLayout(actualBlockShape.GetCoordKN());

                        uint32_t kOffset = offsetB[0];
                        uint32_t nOffset = offsetB[1];
                        uint32_t kAct = actualBlockShape.k();
                        uint32_t nAct = actualBlockShape.n();

                        uint32_t scaleRowStart = kOffset / groupSize;
                        uint32_t scaleRowEnd = (kOffset + kAct - 1) / groupSize;
                        uint32_t scaleColStart = nOffset / groupSize;
                        uint32_t scaleColEnd = (nOffset + nAct - 1) / groupSize;

                        MatrixCoord offsetScaleCoord{scaleRowStart, scaleColStart};
                        MatrixCoord scaleTileShape{scaleRowEnd - scaleRowStart + 1, scaleColEnd - scaleColStart + 1};

                        auto gmBlockScale = gmScaleFull[params.layoutScale.GetOffset(offsetScaleCoord)];
                        auto layoutBlockScale = params.layoutScale.GetTileLayout(scaleTileShape);

                        blockMmad.Prologue(gmPrologueB[gmOffsetBLoc], layoutBlockPrologueB, gmBlockB, layoutBlockB,
                                           gmBlockScale, layoutBlockScale, groupSize, actualBlockShape);
                    }

                    startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
                }
            }
            return;
        }

        // Fallback for problemCount > kMaxCachedGroups
        int64_t prevPrefix = 0;
        for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
            int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(groupIdx));
            uint32_t currentM = static_cast<uint32_t>(curPrefix - prevPrefix);
            prevPrefix = curPrefix;
            if (currentM == 0) {
                continue;
            }

            int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) * bStridePerGroup;
            int64_t gmGroupOffsetS = static_cast<int64_t>(groupIdx) * sStridePerGroup;

            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            LayoutB layoutPrologueB = params.layoutPrologueB;
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
            gmPrologueB.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB + gmGroupOffsetB));
            if (CeilDiv(currentM, L1TileShape::M) == 1) {
                gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }

            AscendC::GlobalTensor<ElementScale> gmScaleFull;
            gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.ptrPerGroupScale +
                                                                                gmGroupOffsetS * sizeof(ElementScale)));

            uint32_t startLoopIdx =
                (coreIdx < startCoreIdx) ? (coreIdx + coreNum - startCoreIdx) : (coreIdx - startCoreIdx);
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetBLoc = layoutPrologueB.GetOffset(offsetB);
                auto layoutBlockPrologueB = layoutPrologueB.GetTileLayout(actualBlockShape.GetCoordKN());

                uint32_t kOffset = offsetB[0];
                uint32_t nOffset = offsetB[1];
                uint32_t kAct = actualBlockShape.k();
                uint32_t nAct = actualBlockShape.n();

                uint32_t scaleRowStart = kOffset / groupSize;
                uint32_t scaleRowEnd = (kOffset + kAct - 1) / groupSize;
                uint32_t scaleColStart = nOffset / groupSize;
                uint32_t scaleColEnd = (nOffset + nAct - 1) / groupSize;

                MatrixCoord offsetScaleCoord{scaleRowStart, scaleColStart};
                MatrixCoord scaleTileShape{scaleRowEnd - scaleRowStart + 1, scaleColEnd - scaleColStart + 1};

                auto gmBlockScale = gmScaleFull[params.layoutScale.GetOffset(offsetScaleCoord)];
                auto layoutBlockScale = params.layoutScale.GetTileLayout(scaleTileShape);

                blockMmad.Prologue(gmPrologueB[gmOffsetBLoc], layoutBlockPrologueB, gmBlockB, layoutBlockB,
                                   gmBlockScale, layoutBlockScale, groupSize, actualBlockShape);
            }

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
    }

private:
    Arch::Resource<ArchTag> resource;
};

/// L2-resident double-buffered B-strip reuse grouped matmul kernel.
/// - Sorts active experts (M > 0) in descending-M order (exact LPT) for skewed distributions.
/// - Groups up to 4 consecutive M-tiles of each expert per N-tile to reuse each dequantized K x N_tile
///   B-strip in L2 cache at native BF16 Cube speed while AIV prefetches the next strip asynchronously.
/// - Eliminates per-K-tile cross-core syncs for iter >= 1 across both decode and prefill experts.
template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class ElementGroupList_,
          uint32_t STRIP_STAGES = 2>
class GroupedMatmulSliceMFP8W8A16StripReuse
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementPrologueB = typename BlockMmad::PrologueB::ElementSrc;
    using LayoutPrologueB = typename BlockMmad::PrologueB::LayoutSrc;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementScale = typename BlockMmad::PrologueB::ElementScale;
    using LayoutScale = typename BlockMmad::PrologueB::LayoutScale;
    using MmadParams = typename BlockMmad::Params;
    using ElementGroupList = ElementGroupList_;
    using BlockScheduler = BlockScheduler_;

    using Params =
        typename GroupedMatmulSliceMFP8W8A16<BlockMmad_, BlockEpilogue_, BlockScheduler_, ElementGroupList_>::Params;

    static constexpr uint32_t kMaxCachedGroups = 512;
    static constexpr uint32_t kMaxMGroup = 4;

    CATLASS_HOST_DEVICE
    GroupedMatmulSliceMFP8W8A16StripReuse() {}

    CATLASS_HOST_DEVICE
    ~GroupedMatmulSliceMFP8W8A16StripReuse() {}

    static CATLASS_DEVICE void BuildSortedActiveGroups(AscendC::GlobalTensor<ElementGroupList> const &groupList,
                                                       uint32_t problemCount, uint32_t *order, uint32_t *groupStartM,
                                                       uint32_t *groupM, uint32_t &activeCount)
    {
        activeCount = 0;
        int64_t prevPrefix = 0;
        for (uint32_t g = 0; g < problemCount; ++g) {
            int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(g));
            uint32_t m = static_cast<uint32_t>(curPrefix - prevPrefix);
            groupStartM[g] = static_cast<uint32_t>(prevPrefix);
            groupM[g] = m;
            prevPrefix = curPrefix;
            if (m > 0) {
                // Insertion sort descending by M (stable: ties keep original group index order)
                uint32_t pos = activeCount;
                while (pos > 0 && groupM[order[pos - 1]] < m) {
                    order[pos] = order[pos - 1];
                    --pos;
                }
                order[pos] = g;
                ++activeCount;
            }
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        BlockMmad blockMmad(resource, params.mmadParams);

        Arch::CrossCoreFlag flagStripReady[2] = {Arch::CrossCoreFlag(4), Arch::CrossCoreFlag(5)};
        Arch::CrossCoreFlag flagStripDone[2] = {Arch::CrossCoreFlag(6), Arch::CrossCoreFlag(7)};
        Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[0]);
        if constexpr (STRIP_STAGES == 2) {
            Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[1]);
        }

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(reinterpret_cast<__gm__ ElementGroupList *>(params.ptrGroupList));

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        int64_t n64 = static_cast<int64_t>(n);
        int64_t k64 = static_cast<int64_t>(k);
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);

        int64_t stripElems = k64 * static_cast<int64_t>(L1TileShape::N);
        AscendC::GlobalTensor<ElementB> gmStrip[STRIP_STAGES];
        for (uint32_t st = 0; st < STRIP_STAGES; ++st) {
            gmStrip[st].SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) +
                                        static_cast<int64_t>(coreIdx * STRIP_STAGES + st) * stripElems);
        }

        uint32_t startCoreIdx = 0;
        uint32_t iter = 0;

        uint32_t order[kMaxCachedGroups];
        uint32_t groupStartM[kMaxCachedGroups];
        uint32_t groupM[kMaxCachedGroups];
        uint32_t activeCount = 0;
        bool useCached = (params.problemCount <= kMaxCachedGroups);
        if (useCached) {
            BuildSortedActiveGroups(groupList, params.problemCount, order, groupStartM, groupM, activeCount);
        }

        uint32_t loopCount = useCached ? activeCount : params.problemCount;
        int64_t fallbackPrevPrefix = 0;

        for (uint32_t idx = 0; idx < loopCount; ++idx) {
            uint32_t groupIdx = idx;
            uint32_t currentM = 0;
            uint32_t curStartM = 0;
            if (useCached) {
                groupIdx = order[idx];
                currentM = groupM[groupIdx];
                curStartM = groupStartM[groupIdx];
            } else {
                int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(idx));
                curStartM = static_cast<uint32_t>(fallbackPrevPrefix);
                currentM = static_cast<uint32_t>(curPrefix - fallbackPrevPrefix);
                fallbackPrevPrefix = curPrefix;
                if (currentM == 0) {
                    continue;
                }
            }

            int64_t gmGroupOffsetA = static_cast<int64_t>(curStartM) * k64;
            int64_t gmGroupOffsetC = static_cast<int64_t>(curStartM) * n64;
            GemmCoord inGroupProblemShape{currentM, n, k};
            LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutC layoutC = params.layoutC.GetTileLayout(inGroupProblemShape.GetCoordMN());

            uint32_t mTiles = CeilDiv<L1TileShape::M>(currentM);
            uint32_t mGroupCount = CeilDiv(mTiles, kMaxMGroup);
            uint32_t coreLoops = mGroupCount * nTiles;

            uint32_t startLoopIdx =
                (coreIdx < startCoreIdx) ? (coreIdx + coreNum - startCoreIdx) : (coreIdx - startCoreIdx);
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum, ++iter) {
                uint32_t mGroupIdx = loopIdx / nTiles;
                uint32_t nTileIdx = loopIdx % nTiles;
                uint32_t mTileStart = mGroupIdx * kMaxMGroup;
                uint32_t mSubCount = min(kMaxMGroup, mTiles - mTileStart);

                uint32_t nOffset = nTileIdx * L1TileShape::N;
                uint32_t actualN = min(L1TileShape::N, n - nOffset);
                LayoutB layoutStripB{k, actualN};

                uint32_t s = (STRIP_STAGES == 2) ? (iter & 1u) : 0u;
                bool syncFirst = (STRIP_STAGES == 1) || (iter == 0);
                if (!syncFirst) {
                    Catlass::Arch::CrossCoreWaitFlag(flagStripReady[s]);
                }

                for (uint32_t mSub = 0; mSub < mSubCount; ++mSub) {
                    uint32_t mOffset = (mTileStart + mSub) * L1TileShape::M;
                    uint32_t actualM = min(L1TileShape::M, currentM - mOffset);
                    GemmCoord actualSubShape{actualM, actualN, k};

                    int64_t gmOffsetA = layoutA.GetOffset(MatrixCoord{mOffset, 0});
                    int64_t gmOffsetC = layoutC.GetOffset(MatrixCoord{mOffset, nOffset});
                    blockMmad.ComputeFromStrip(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmStrip[s], layoutStripB,
                                               gmC[gmGroupOffsetC + gmOffsetC], layoutC, actualSubShape,
                                               (syncFirst && mSub == 0));
                }
                Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[s]);
            }

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        BlockMmad blockMmad(resource, params.mmadParams);

        Arch::CrossCoreFlag flagStripReady[2] = {Arch::CrossCoreFlag(4), Arch::CrossCoreFlag(5)};
        Arch::CrossCoreFlag flagStripDone[2] = {Arch::CrossCoreFlag(6), Arch::CrossCoreFlag(7)};

        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(reinterpret_cast<__gm__ ElementGroupList *>(params.ptrGroupList));

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        int64_t n64 = static_cast<int64_t>(n);
        int64_t k64 = static_cast<int64_t>(k);
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t groupSize = params.groupSize;
        uint32_t scaleTileRows = (k + groupSize - 1) / groupSize;

        int64_t bStridePerGroup = k64 * n64;
        int64_t sStridePerGroup =
            static_cast<int64_t>(scaleTileRows) * static_cast<int64_t>((n + groupSize - 1) / groupSize);

        int64_t stripElems = k64 * static_cast<int64_t>(L1TileShape::N);
        AscendC::GlobalTensor<ElementB> gmStrip[STRIP_STAGES];
        for (uint32_t st = 0; st < STRIP_STAGES; ++st) {
            gmStrip[st].SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) +
                                        static_cast<int64_t>(coreIdx * STRIP_STAGES + st) * stripElems);
        }

        uint32_t startCoreIdx = 0;
        uint32_t iter = 0;

        uint32_t order[kMaxCachedGroups];
        uint32_t groupStartM[kMaxCachedGroups];
        uint32_t groupM[kMaxCachedGroups];
        uint32_t activeCount = 0;
        bool useCached = (params.problemCount <= kMaxCachedGroups);
        if (useCached) {
            BuildSortedActiveGroups(groupList, params.problemCount, order, groupStartM, groupM, activeCount);
        }

        uint32_t loopCount = useCached ? activeCount : params.problemCount;
        int64_t fallbackPrevPrefix = 0;

        for (uint32_t idx = 0; idx < loopCount; ++idx) {
            uint32_t groupIdx = idx;
            uint32_t currentM = 0;
            if (useCached) {
                groupIdx = order[idx];
                currentM = groupM[groupIdx];
            } else {
                int64_t curPrefix = static_cast<int64_t>(groupList.GetValue(idx));
                currentM = static_cast<uint32_t>(curPrefix - fallbackPrevPrefix);
                fallbackPrevPrefix = curPrefix;
                if (currentM == 0) {
                    continue;
                }
            }

            int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) * bStridePerGroup;
            int64_t gmGroupOffsetS = static_cast<int64_t>(groupIdx) * sStridePerGroup;

            AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
            gmPrologueB.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB + gmGroupOffsetB));
            uint32_t mTiles = CeilDiv<L1TileShape::M>(currentM);
            uint32_t mGroupCount = CeilDiv(mTiles, kMaxMGroup);
            if (mGroupCount == 1) {
                gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }

            AscendC::GlobalTensor<ElementScale> gmScaleFull;
            gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.ptrPerGroupScale +
                                                                                gmGroupOffsetS * sizeof(ElementScale)));

            uint32_t coreLoops = mGroupCount * nTiles;
            uint32_t startLoopIdx =
                (coreIdx < startCoreIdx) ? (coreIdx + coreNum - startCoreIdx) : (coreIdx - startCoreIdx);
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum, ++iter) {
                uint32_t nTileIdx = loopIdx % nTiles;
                uint32_t nOffset = nTileIdx * L1TileShape::N;
                uint32_t actualN = min(L1TileShape::N, n - nOffset);

                GemmCoord stripShape{L1TileShape::M, actualN, k};
                LayoutB layoutStripB{k, actualN};

                auto gmBlockPrologueB = gmPrologueB[params.layoutPrologueB.GetOffset(MatrixCoord{0, nOffset})];
                auto layoutBlockPrologueB = params.layoutPrologueB.GetTileLayout(MatrixCoord{k, actualN});

                uint32_t scaleColStart = nOffset / groupSize;
                uint32_t scaleColEnd = (nOffset + actualN - 1) / groupSize;
                uint32_t scaleTileCols = scaleColEnd - scaleColStart + 1;
                auto gmBlockScale = gmScaleFull[params.layoutScale.GetOffset(MatrixCoord{0, scaleColStart})];
                auto layoutBlockScale = params.layoutScale.GetTileLayout(MatrixCoord{scaleTileRows, scaleTileCols});

                uint32_t s = (STRIP_STAGES == 2) ? (iter & 1u) : 0u;
                bool syncFirst = (STRIP_STAGES == 1) || (iter == 0);
                Catlass::Arch::CrossCoreWaitFlag(flagStripDone[s]);
                blockMmad.PrologueStrip(gmBlockPrologueB, layoutBlockPrologueB, gmStrip[s], layoutStripB, gmBlockScale,
                                        layoutBlockScale, groupSize, stripShape, syncFirst);
                if (!syncFirst) {
                    Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE3>(flagStripReady[s]);
                }
            }

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }

        Catlass::Arch::CrossCoreWaitFlag(flagStripDone[0]);
        if constexpr (STRIP_STAGES == 2) {
            Catlass::Arch::CrossCoreWaitFlag(flagStripDone[1]);
        }
    }

private:
    Arch::Resource<ArchTag> resource;
};

}  // namespace Catlass::Gemm::Kernel

#endif  // CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_FP8_W8A16_HPP
