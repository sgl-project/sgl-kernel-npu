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
#ifndef CATLASS_GEMM_KERNEL_FP8_W8A16_MATMUL_HPP
#define CATLASS_GEMM_KERNEL_FP8_W8A16_MATMUL_HPP

#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"
#include "catlass/gemm/kernel/padding_matmul.hpp"

namespace Catlass::Gemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class FP8W8A16Matmul
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementPrologueB = typename BlockMmad::PrologueB::ElementSrc;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutPrologueB = typename BlockMmad::PrologueB::LayoutSrc;
    using LayoutB = typename BlockMmad::LayoutB;

    using ElementScale = typename BlockMmad::PrologueB::ElementScale;
    using LayoutScale = typename BlockMmad::PrologueB::LayoutScale;

    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    using MmadParams = typename BlockMmad::Params;

    using BlockScheduler = BlockScheduler_;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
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

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(GemmCoord const &problemShape_, GM_ADDR ptrA_, LayoutA const &layoutA_, GM_ADDR ptrPrologueB_,
               LayoutPrologueB const &layoutPrologueB_, GM_ADDR ptrC_, LayoutC const &layoutC_,
               MmadParams const &mmadParams_, GM_ADDR ptrPerGroupScale_, LayoutScale layoutScale_, uint32_t groupSize_,
               GM_ADDR ptrWorkspace_)
            : problemShape(problemShape_),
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

    static size_t GetWorkspaceSize(Arguments const &args)
    {
        return BlockMmad::STAGES * L1TileShape::K * L1TileShape::N * sizeof(ElementB) * args.aicoreNum;
    }

    static Params ToUnderlyingArguments(const Arguments &args, uint8_t *workspace)
    {
        Params params{
            args.problemShape,    args.deviceA,     args.layoutA,   args.devicePrologueB,
            args.layoutPrologueB, args.deviceC,     args.layoutC,   {{}, {args.deqScalar, args.deqZeroPoint}, {}},
            args.deviceScale,     args.layoutScale, args.groupSize, workspace};
        return params;
    }

    // Methods
    CATLASS_DEVICE
    FP8W8A16Matmul() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    /// Executes matmul
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        auto aicoreNum = AscendC::GetBlockNum();
        auto aicoreIdx = AscendC::GetBlockIdx();

        BlockMmad blockMmad(resource, params.mmadParams);

        GemmCoord blockShape = L1TileShape::ToCoord();
        BlockScheduler matmulBlockScheduler(params.problemShape, blockShape.GetCoordMN());
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        // Load A from workspace
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));

        LayoutB layoutBlockB{L1TileShape::K, L1TileShape::N};
        auto gmOffsetB = aicoreIdx * layoutBlockB.Capacity() * BlockMmad::STAGES;
        AscendC::GlobalTensor<ElementB> gmBlockB;
        gmBlockB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) + gmOffsetB);

        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            auto blockIdxCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            auto actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockIdxCoord);
            GemmCoord offsetCoord = blockIdxCoord * blockShape;

            auto gmBlockA = gmA[params.layoutA.GetOffset(offsetCoord.GetCoordMK())];
            auto layoutBlockA = params.layoutA.GetTileLayout(actualBlockShape.GetCoordMK());
            auto gmBlockC = gmC[params.layoutC.GetOffset(offsetCoord.GetCoordMN())];
            auto layoutBlockC = params.layoutC.GetTileLayout(actualBlockShape.GetCoordMN());

            blockMmad(gmBlockA, layoutBlockA, gmBlockB, layoutBlockB, gmBlockC, layoutBlockC, actualBlockShape);
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        auto aicoreNum = AscendC::GetBlockNum();
        auto aicoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        BlockMmad blockMmad(resource, params.mmadParams);
        BlockScheduler matmulBlockScheduler(params.problemShape, L1TileShape::ToCoordMN());

        AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
        gmPrologueB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB));
        gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        LayoutB layoutBlockB{L1TileShape::K, L1TileShape::N};
        auto gmOffsetB = aicoreIdx * layoutBlockB.Capacity() * BlockMmad::STAGES;
        AscendC::GlobalTensor<ElementB> gmBlockB;
        gmBlockB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) + gmOffsetB);

        uint32_t groupSize = params.groupSize;
        AscendC::GlobalTensor<ElementScale> gmScaleFull;
        gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.ptrPerGroupScale));

        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();
        for (uint32_t loopIdx = aicoreIdx; loopIdx < coreLoops; loopIdx += aicoreNum) {
            auto blockIdxCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            auto actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockIdxCoord);
            auto offsetCoordB = blockIdxCoord.GetCoordKN() * L1TileShape::ToCoordKN();
            auto gmBlockPrologueB = gmPrologueB[params.layoutPrologueB.GetOffset(offsetCoordB)];
            auto layoutBlockPrologueB = params.layoutPrologueB.GetTileLayout(actualBlockShape.GetCoordKN());

            uint32_t kOffset = offsetCoordB[0];
            uint32_t nOffset = offsetCoordB[1];
            uint32_t kAct = actualBlockShape.k();
            uint32_t nAct = actualBlockShape.n();

            uint32_t scaleRowStart = kOffset / groupSize;
            uint32_t scaleRowEnd = (kOffset + kAct - 1) / groupSize;
            uint32_t scaleColStart = nOffset / groupSize;
            uint32_t scaleColEnd = (nOffset + nAct - 1) / groupSize;

            uint32_t scaleTileRows = scaleRowEnd - scaleRowStart + 1;
            uint32_t scaleTileCols = scaleColEnd - scaleColStart + 1;

            MatrixCoord offsetScaleCoord{scaleRowStart, scaleColStart};
            MatrixCoord scaleTileShape{scaleTileRows, scaleTileCols};

            auto gmBlockScale = gmScaleFull[params.layoutScale.GetOffset(offsetScaleCoord)];
            auto layoutBlockScale = params.layoutScale.GetTileLayout(scaleTileShape);

            // Compute block-scoped matrix multiply-add
            blockMmad.Prologue(gmBlockPrologueB, layoutBlockPrologueB, gmBlockB, layoutBlockB, gmBlockScale,
                               layoutBlockScale, groupSize, actualBlockShape);
        }
    }

private:
    Arch::Resource<ArchTag> resource;
};

/// L2-resident B-strip reuse matmul kernel for prefill (M >= L1TileShape::M).
/// Dequantizes each K x L1TileShape::N column strip of B once into an L2-resident workspace strip
/// and reuses it across R = 2..4 consecutive M-tiles at native BF16 Cube throughput.
/// STRIP_STAGES = 2 enables async double-buffered strip prefetch; STRIP_STAGES = 1 keeps L2 <= 96 MB for large K.
template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, uint32_t STRIP_STAGES = 2>
class FP8W8A16MatmulStripReuse
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementPrologueB = typename BlockMmad::PrologueB::ElementSrc;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutPrologueB = typename BlockMmad::PrologueB::LayoutSrc;
    using LayoutB = typename BlockMmad::LayoutB;

    using ElementScale = typename BlockMmad::PrologueB::ElementScale;
    using LayoutScale = typename BlockMmad::PrologueB::LayoutScale;

    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using MmadParams = typename BlockMmad::Params;
    using BlockScheduler = BlockScheduler_;

    using Params = typename FP8W8A16Matmul<BlockMmad_, BlockEpilogue_, BlockScheduler_>::Params;

    CATLASS_DEVICE
    FP8W8A16MatmulStripReuse() {}

    static CATLASS_DEVICE uint32_t SelectMGroup(uint32_t mTiles, uint32_t nTiles, uint32_t coreNum)
    {
        if (mTiles < 2u || CeilDiv(mTiles, 2u) * nTiles < coreNum) {
            // Avoid underutilizing AIC cores on narrow-N projections (e.g., GQA k_proj/v_proj N=512)
            return 1u;
        }
        uint32_t cost2 = CeilDiv(CeilDiv(mTiles, 2u) * nTiles, coreNum) * 2u;
        if (mTiles >= 4u && CeilDiv(mTiles, 4u) * nTiles >= coreNum) {
            uint32_t cost4 = CeilDiv(CeilDiv(mTiles, 4u) * nTiles, coreNum) * 4u;
            // Larger B-strip reuse (4x) halves AIV L2 contention; prefer 4 when wave overhead <= 14%
            if (cost4 * 100u <= cost2 * 114u) {
                return 4u;
            }
        }
        return 2u;
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t aicoreIdx = AscendC::GetBlockIdx();

        BlockMmad blockMmad(resource, params.mmadParams);

        Arch::CrossCoreFlag flagStripReady[2] = {Arch::CrossCoreFlag(4), Arch::CrossCoreFlag(5)};
        Arch::CrossCoreFlag flagStripDone[2] = {Arch::CrossCoreFlag(6), Arch::CrossCoreFlag(7)};
        Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[0]);
        if constexpr (STRIP_STAGES == 2) {
            Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[1]);
        }

        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        uint32_t mTiles = CeilDiv<L1TileShape::M>(m);
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t mGroup = SelectMGroup(mTiles, nTiles, aicoreNum);
        uint32_t mGroupCount = CeilDiv(mTiles, mGroup);

        GemmCoord superProblemShape{mGroupCount * L1TileShape::M, n, k};
        BlockScheduler superScheduler(superProblemShape, L1TileShape::ToCoordMN());
        uint32_t coreLoops = superScheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));

        int64_t stripElems = static_cast<int64_t>(k) * static_cast<int64_t>(L1TileShape::N);
        AscendC::GlobalTensor<ElementB> gmStrip[STRIP_STAGES];
        for (uint32_t st = 0; st < STRIP_STAGES; ++st) {
            gmStrip[st].SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) +
                                        static_cast<int64_t>(aicoreIdx * STRIP_STAGES + st) * stripElems);
        }

        uint32_t iter = 0;
        for (uint32_t loopIdx = aicoreIdx; loopIdx < coreLoops; loopIdx += aicoreNum, ++iter) {
            auto superCoord = superScheduler.GetBlockCoord(loopIdx);
            uint32_t mGroupIdx = superCoord.m();
            uint32_t nTileIdx = superCoord.n();
            uint32_t mTileStart = mGroupIdx * mGroup;
            uint32_t mSubCount = min(mGroup, mTiles - mTileStart);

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
                uint32_t actualM = min(L1TileShape::M, m - mOffset);
                GemmCoord actualSubShape{actualM, actualN, k};

                auto gmBlockA = gmA[params.layoutA.GetOffset(MatrixCoord{mOffset, 0})];
                auto layoutBlockA = params.layoutA.GetTileLayout(actualSubShape.GetCoordMK());
                auto gmBlockC = gmC[params.layoutC.GetOffset(MatrixCoord{mOffset, nOffset})];
                auto layoutBlockC = params.layoutC.GetTileLayout(actualSubShape.GetCoordMN());

                blockMmad.ComputeFromStrip(gmBlockA, layoutBlockA, gmStrip[s], layoutStripB, gmBlockC, layoutBlockC,
                                           actualSubShape, (syncFirst && mSub == 0));
            }
            Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[s]);
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t aicoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        BlockMmad blockMmad(resource, params.mmadParams);

        Arch::CrossCoreFlag flagStripReady[2] = {Arch::CrossCoreFlag(4), Arch::CrossCoreFlag(5)};
        Arch::CrossCoreFlag flagStripDone[2] = {Arch::CrossCoreFlag(6), Arch::CrossCoreFlag(7)};

        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        uint32_t mTiles = CeilDiv<L1TileShape::M>(m);
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t mGroup = SelectMGroup(mTiles, nTiles, aicoreNum);
        uint32_t mGroupCount = CeilDiv(mTiles, mGroup);

        GemmCoord superProblemShape{mGroupCount * L1TileShape::M, n, k};
        BlockScheduler superScheduler(superProblemShape, L1TileShape::ToCoordMN());
        uint32_t coreLoops = superScheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
        gmPrologueB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB));
        gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<ElementScale> gmScaleFull;
        gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.ptrPerGroupScale));

        int64_t stripElems = static_cast<int64_t>(k) * static_cast<int64_t>(L1TileShape::N);
        AscendC::GlobalTensor<ElementB> gmStrip[STRIP_STAGES];
        for (uint32_t st = 0; st < STRIP_STAGES; ++st) {
            gmStrip[st].SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) +
                                        static_cast<int64_t>(aicoreIdx * STRIP_STAGES + st) * stripElems);
        }

        uint32_t groupSize = params.groupSize;
        uint32_t scaleTileRows = (k + groupSize - 1) / groupSize;

        uint32_t iter = 0;
        for (uint32_t loopIdx = aicoreIdx; loopIdx < coreLoops; loopIdx += aicoreNum, ++iter) {
            auto superCoord = superScheduler.GetBlockCoord(loopIdx);
            uint32_t nTileIdx = superCoord.n();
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

        Catlass::Arch::CrossCoreWaitFlag(flagStripDone[0]);
        if constexpr (STRIP_STAGES == 2) {
            Catlass::Arch::CrossCoreWaitFlag(flagStripDone[1]);
        }
    }

private:
    Arch::Resource<ArchTag> resource;
};

// NOTE: Must stay bit-identical to SelectHostFP8SplitK in
// csrc/catlass/op_host/catlass_matmul_fp8.cpp; host workspace sizing
// (ping-pong B buffer + splitK * m * n * 4B FP32 partials) depends on both
// copies returning the exact same splitK for every input.
CATLASS_HOST_DEVICE
uint32_t SelectFP8SplitK(uint32_t m, uint32_t n, uint32_t k, uint32_t tileN, uint32_t aicCoreNum)
{
    uint32_t nTiles = (n + tileN - 1) / tileN;
    uint32_t kBlks = (k + 127u) / 128u;
    bool allowM = (m <= 32u);
    bool largeWeight = (static_cast<uint64_t>(k) * static_cast<uint64_t>(n) >= 12ULL * 1024ULL * 1024ULL);
    bool veryNarrowN = (nTiles < aicCoreNum / 2u);
    if (!allowM || (!largeWeight && !veryNarrowN) || nTiles >= aicCoreNum * 2u || kBlks < 8u) {
        return 1u;
    }
    uint32_t maxS = (kBlks / 4u < 6u) ? (kBlks / 4u) : 6u;
    if (maxS < 2u) {
        return 1u;
    }
    uint32_t bestS = 1u;
    uint64_t bestNum = nTiles;
    uint64_t bestDen = static_cast<uint64_t>((nTiles + aicCoreNum - 1) / aicCoreNum) * aicCoreNum;
    for (uint32_t s = 1u; s <= maxS; ++s) {
        uint64_t tasks = static_cast<uint64_t>(nTiles) * s;
        uint64_t waves = (tasks + aicCoreNum - 1) / aicCoreNum;
        uint64_t slots = waves * aicCoreNum;
        if (tasks * bestDen * 100ULL > bestNum * slots * 102ULL) {
            bestNum = tasks;
            bestDen = slots;
            bestS = s;
            if (tasks == slots) {
                break;
            }
        }
    }
    return bestS;
}

/// Split-K soft-FP8 matmul kernel for small-M (M <= 128) where N-tiles alone underutilize AIC/AIV cores.
/// Splits K along 128-row FP8 scale boundaries across all 24 AIC + 48 AIV cores, writes FP32 partial
/// outputs to independent workspace slices, then reduces FP32 -> BF16 cooperatively across all 48 AIV cores.
template <class BlockMmad_, class ElementOut_>
class FP8W8A16MatmulSplitK
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementPrologueB = typename BlockMmad::PrologueB::ElementSrc;
    using ElementB = typename BlockMmad::ElementB;
    using ElementPartialC = typename BlockMmad::ElementC;  // float
    using ElementOut = ElementOut_;                        // bfloat16_t
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutPrologueB = typename BlockMmad::PrologueB::LayoutSrc;
    using LayoutB = typename BlockMmad::LayoutB;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementScale = typename BlockMmad::PrologueB::ElementScale;
    using LayoutScale = typename BlockMmad::PrologueB::LayoutScale;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using MmadParams = typename BlockMmad::Params;

    struct Params {
        GemmCoord problemShape;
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
        uint32_t splitK;
    };

    CATLASS_HOST_DEVICE
    static uint32_t SelectSplitK(uint32_t n, uint32_t k, uint32_t tileN, uint32_t aicCoreNum)
    {
        uint32_t nTiles = (n + tileN - 1) / tileN;
        uint32_t kBlks = (k + 127u) / 128u;
        if (nTiles >= aicCoreNum * 4u || kBlks < 4u) {
            return 1u;
        }
        uint32_t maxS = (kBlks / 2u < 8u) ? (kBlks / 2u) : 8u;
        uint32_t bestS = 1u;
        uint64_t bestNum = nTiles;
        uint64_t bestDen = static_cast<uint64_t>((nTiles + aicCoreNum - 1) / aicCoreNum) * aicCoreNum;
        for (uint32_t s = 1u; s <= maxS; ++s) {
            uint64_t tasks = static_cast<uint64_t>(nTiles) * s;
            uint64_t waves = (tasks + aicCoreNum - 1) / aicCoreNum;
            uint64_t slots = waves * aicCoreNum;
            if (tasks * bestDen * 100ULL > bestNum * slots * 102ULL) {
                bestNum = tasks;
                bestDen = slots;
                bestS = s;
                if (tasks == slots) {
                    break;
                }
            }
        }
        return bestS;
    }

    CATLASS_DEVICE
    FP8W8A16MatmulSplitK() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t aicoreIdx = AscendC::GetBlockIdx();

        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        uint32_t splitK = params.splitK;
        uint32_t groupSize = params.groupSize;
        uint32_t kBlks = (k + groupSize - 1) / groupSize;
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t totalTasks = nTiles * splitK;

        int64_t bWorkBytes =
            static_cast<int64_t>(BlockMmad::STAGES) * L1TileShape::K * L1TileShape::N * sizeof(ElementB) * aicoreNum;
        bWorkBytes = (bWorkBytes + 511LL) & ~511LL;
        int64_t partialSliceElems = static_cast<int64_t>(m) * static_cast<int64_t>(n);

        {
            BlockMmad blockMmad(resource, params.mmadParams);

            AscendC::GlobalTensor<ElementA> gmA;
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));

            LayoutB layoutBlockB{L1TileShape::K, L1TileShape::N};
            int64_t gmOffsetB = static_cast<int64_t>(aicoreIdx) * layoutBlockB.Capacity() * BlockMmad::STAGES;
            AscendC::GlobalTensor<ElementB> gmBlockB;
            gmBlockB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) + gmOffsetB);

            AscendC::GlobalTensor<ElementPartialC> gmPartialBase;
            gmPartialBase.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPartialC *>(params.ptrWorkspace + bWorkBytes));
            gmPartialBase.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

            for (uint32_t taskIdx = aicoreIdx; taskIdx < totalTasks; taskIdx += aicoreNum) {
                uint32_t nTileIdx = taskIdx / splitK;
                uint32_t kSplitIdx = taskIdx % splitK;
                uint32_t nOffset = nTileIdx * L1TileShape::N;
                uint32_t actualN = min(L1TileShape::N, n - nOffset);

                uint32_t kBlkStart = (kBlks * kSplitIdx) / splitK;
                uint32_t kBlkEnd = (kBlks * (kSplitIdx + 1)) / splitK;
                uint32_t kStart = kBlkStart * groupSize;
                uint32_t kEnd = min(k, kBlkEnd * groupSize);
                uint32_t kActual = kEnd - kStart;

                GemmCoord actualBlockShape{m, actualN, kActual};
                auto gmBlockA = gmA[params.layoutA.GetOffset(MatrixCoord{0, kStart})];
                auto layoutBlockA = params.layoutA.GetTileLayout(actualBlockShape.GetCoordMK());
                auto gmBlockC = gmPartialBase[static_cast<int64_t>(kSplitIdx) * partialSliceElems +
                                              params.layoutC.GetOffset(MatrixCoord{0, nOffset})];
                auto layoutBlockC = params.layoutC.GetTileLayout(actualBlockShape.GetCoordMN());

                blockMmad(gmBlockA, layoutBlockA, gmBlockB, layoutBlockB, gmBlockC, layoutBlockC, actualBlockShape);
            }
        }

        AscendC::SyncAll<false>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t aicoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        uint32_t splitK = params.splitK;
        uint32_t groupSize = params.groupSize;
        uint32_t kBlks = (k + groupSize - 1) / groupSize;
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t totalTasks = nTiles * splitK;

        int64_t bWorkBytes =
            static_cast<int64_t>(BlockMmad::STAGES) * L1TileShape::K * L1TileShape::N * sizeof(ElementB) * aicoreNum;
        bWorkBytes = (bWorkBytes + 511LL) & ~511LL;

        {
            BlockMmad blockMmad(resource, params.mmadParams);

            AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
            gmPrologueB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB));
            gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

            LayoutB layoutBlockB{L1TileShape::K, L1TileShape::N};
            int64_t gmOffsetB = static_cast<int64_t>(aicoreIdx) * layoutBlockB.Capacity() * BlockMmad::STAGES;
            AscendC::GlobalTensor<ElementB> gmBlockB;
            gmBlockB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) + gmOffsetB);

            AscendC::GlobalTensor<ElementScale> gmScaleFull;
            gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.ptrPerGroupScale));

            for (uint32_t taskIdx = aicoreIdx; taskIdx < totalTasks; taskIdx += aicoreNum) {
                uint32_t nTileIdx = taskIdx / splitK;
                uint32_t kSplitIdx = taskIdx % splitK;
                uint32_t nOffset = nTileIdx * L1TileShape::N;
                uint32_t actualN = min(L1TileShape::N, n - nOffset);

                uint32_t kBlkStart = (kBlks * kSplitIdx) / splitK;
                uint32_t kBlkEnd = (kBlks * (kSplitIdx + 1)) / splitK;
                uint32_t kStart = kBlkStart * groupSize;
                uint32_t kEnd = min(k, kBlkEnd * groupSize);
                uint32_t kActual = kEnd - kStart;

                GemmCoord actualBlockShape{m, actualN, kActual};
                auto gmBlockPrologueB = gmPrologueB[params.layoutPrologueB.GetOffset(MatrixCoord{kStart, nOffset})];
                auto layoutBlockPrologueB = params.layoutPrologueB.GetTileLayout(actualBlockShape.GetCoordKN());

                uint32_t scaleRowNum = kBlkEnd - kBlkStart;
                uint32_t scaleColStart = nOffset / groupSize;
                uint32_t scaleColEnd = (nOffset + actualN - 1) / groupSize;
                uint32_t scaleColNum = scaleColEnd - scaleColStart + 1;
                auto gmBlockScale = gmScaleFull[params.layoutScale.GetOffset(MatrixCoord{kBlkStart, scaleColStart})];
                auto layoutBlockScale = params.layoutScale.GetTileLayout(MatrixCoord{scaleRowNum, scaleColNum});

                blockMmad.Prologue(gmBlockPrologueB, layoutBlockPrologueB, gmBlockB, layoutBlockB, gmBlockScale,
                                   layoutBlockScale, groupSize, actualBlockShape);
            }
        }

        // Wait for all AIC Fixpipe writes to gmPartialBase before AIV reduction
        AscendC::SyncAll<false>();

        // Cooperative AIV Split-K FP32 -> BF16 reduction across all 48 AIV cores
        uint64_t totalElems = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivIdx = AscendC::GetBlockIdx();

        AscendC::GlobalTensor<ElementPartialC> gmPartialBase;
        gmPartialBase.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPartialC *>(params.ptrWorkspace + bWorkBytes));
        AscendC::GlobalTensor<ElementOut> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOut *>(params.ptrC));

        // Each chunk reduces up to 2048 elements across splitK slices (2048 * 8 * 4B = 64 KB << 192 KB UB)
        constexpr uint32_t kChunkMax = 2048;
        uint64_t perCore = ((totalElems + aivNum - 1) / aivNum + 63ULL) & ~63ULL;
        uint64_t start = static_cast<uint64_t>(aivIdx) * perCore;
        if (start >= totalElems) {
            return;
        }
        uint64_t end = start + perCore;
        if (end > totalElems) {
            end = totalElems;
        }

        AscendC::LocalTensor<float> accBuf = resource.ubBuf.template GetBufferByByte<float>(0);
        AscendC::LocalTensor<float> sliceBuf =
            resource.ubBuf.template GetBufferByByte<float>(kChunkMax * sizeof(float));
        AscendC::LocalTensor<ElementOut> outBuf =
            resource.ubBuf.template GetBufferByByte<ElementOut>(2 * kChunkMax * sizeof(float));

        for (uint64_t off = start; off < end; off += kChunkMax) {
            uint32_t cnt = (end - off < kChunkMax) ? static_cast<uint32_t>(end - off) : kChunkMax;
            uint32_t cntRound = (cnt + 63u) & ~63u;

            AscendC::DataCopyExtParams inExt(1, cnt * sizeof(float), 0, 0, 0);
            AscendC::DataCopyPadExtParams<float> inPad(false, 0, 0, 0);
            AscendC::DataCopyPad(accBuf, gmPartialBase[off], inExt, inPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t s = 1; s < splitK; ++s) {
                AscendC::DataCopyPad(sliceBuf, gmPartialBase[static_cast<uint64_t>(s) * totalElems + off], inExt,
                                     inPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Add<float>(accBuf, accBuf, sliceBuf, cntRound);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }

            AscendC::Cast<ElementOut, float>(outBuf, accBuf, AscendC::RoundMode::CAST_RINT, cntRound);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            AscendC::DataCopyExtParams outExt(1, cnt * sizeof(ElementOut), 0, 0, 0);
            AscendC::DataCopyPad(gmC[off], outBuf, outExt);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

private:
    Arch::Resource<ArchTag> resource;
};

/// K-chunked L2-resident double-buffered B-strip reuse matmul for large-K prefill (M > 256, K > 8192, e.g., down_proj).
/// Splits K into splitK chunks of <= 6400 rows (aligned to 128-row FP8 scale blocks) so 2 ping-pong K_sub x 128 BF16
/// strips per core fit comfortably inside L2 (<= 75 MB) while multiplying parallelism by splitK to eliminate wave
/// waste.
template <class BlockMmad_, class ElementOut_, uint32_t STRIP_STAGES = 2>
class FP8W8A16MatmulStripReuseSplitK
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementPrologueB = typename BlockMmad::PrologueB::ElementSrc;
    using ElementB = typename BlockMmad::ElementB;
    using ElementPartialC = typename BlockMmad::ElementC;  // float
    using ElementOut = ElementOut_;                        // bfloat16_t
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutPrologueB = typename BlockMmad::PrologueB::LayoutSrc;
    using LayoutB = typename BlockMmad::LayoutB;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementScale = typename BlockMmad::PrologueB::ElementScale;
    using LayoutScale = typename BlockMmad::PrologueB::LayoutScale;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using MmadParams = typename BlockMmad::Params;

    using Params = typename FP8W8A16MatmulSplitK<BlockMmad_, ElementOut_>::Params;

    CATLASS_DEVICE
    FP8W8A16MatmulStripReuseSplitK() {}

    static CATLASS_DEVICE uint32_t SelectMGroup(uint32_t mTiles, uint32_t nTiles, uint32_t splitK, uint32_t coreNum)
    {
        uint32_t baseTasks = nTiles * splitK;
        if (mTiles < 2u || CeilDiv(mTiles, 2u) * baseTasks < coreNum) {
            return 1u;
        }
        uint32_t cost2 = CeilDiv(CeilDiv(mTiles, 2u) * baseTasks, coreNum) * 2u;
        if (mTiles >= 4u && CeilDiv(mTiles, 4u) * baseTasks >= coreNum) {
            uint32_t cost4 = CeilDiv(CeilDiv(mTiles, 4u) * baseTasks, coreNum) * 4u;
            if (cost4 * 100u <= cost2 * 114u) {
                return 4u;
            }
        }
        return 2u;
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t aicoreIdx = AscendC::GetBlockIdx();

        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        uint32_t splitK = params.splitK;
        uint32_t groupSize = params.groupSize;
        uint32_t kBlks = (k + groupSize - 1) / groupSize;
        uint32_t maxKSlice = ((kBlks + splitK - 1) / splitK) * groupSize;
        if (maxKSlice > k) {
            maxKSlice = k;
        }

        uint32_t mTiles = CeilDiv<L1TileShape::M>(m);
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t mGroup = SelectMGroup(mTiles, nTiles, splitK, aicoreNum);
        uint32_t mGroupCount = CeilDiv(mTiles, mGroup);
        uint32_t totalTasks = mGroupCount * nTiles * splitK;

        int64_t stripElems = static_cast<int64_t>(maxKSlice) * static_cast<int64_t>(L1TileShape::N);
        int64_t bWorkBytes = static_cast<int64_t>(aicoreNum) * STRIP_STAGES * stripElems * sizeof(ElementB);
        bWorkBytes = (bWorkBytes + 511LL) & ~511LL;
        int64_t partialSliceElems = static_cast<int64_t>(m) * static_cast<int64_t>(n);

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
            AscendC::GlobalTensor<ElementPartialC> gmPartialBase;
            gmPartialBase.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPartialC *>(params.ptrWorkspace + bWorkBytes));
            gmPartialBase.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

            AscendC::GlobalTensor<ElementB> gmStrip[STRIP_STAGES];
            for (uint32_t st = 0; st < STRIP_STAGES; ++st) {
                gmStrip[st].SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) +
                                            static_cast<int64_t>(aicoreIdx * STRIP_STAGES + st) * stripElems);
            }

            uint32_t iter = 0;
            for (uint32_t taskIdx = aicoreIdx; taskIdx < totalTasks; taskIdx += aicoreNum, ++iter) {
                uint32_t kSplitIdx = taskIdx % splitK;
                uint32_t mnIdx = taskIdx / splitK;
                uint32_t mGroupIdx = mnIdx / nTiles;
                uint32_t nTileIdx = mnIdx % nTiles;

                uint32_t mTileStart = mGroupIdx * mGroup;
                uint32_t mSubCount = min(mGroup, mTiles - mTileStart);
                uint32_t nOffset = nTileIdx * L1TileShape::N;
                uint32_t actualN = min(L1TileShape::N, n - nOffset);

                uint32_t kBlkStart = (kBlks * kSplitIdx) / splitK;
                uint32_t kBlkEnd = (kBlks * (kSplitIdx + 1)) / splitK;
                uint32_t kStart = kBlkStart * groupSize;
                uint32_t kEnd = min(k, kBlkEnd * groupSize);
                uint32_t kActual = kEnd - kStart;

                LayoutB layoutStripB{kActual, actualN};
                uint32_t s = (STRIP_STAGES == 2) ? (iter & 1u) : 0u;
                bool syncFirst = (STRIP_STAGES == 1) || (iter == 0);
                if (!syncFirst) {
                    Catlass::Arch::CrossCoreWaitFlag(flagStripReady[s]);
                }

                for (uint32_t mSub = 0; mSub < mSubCount; ++mSub) {
                    uint32_t mOffset = (mTileStart + mSub) * L1TileShape::M;
                    uint32_t actualM = min(L1TileShape::M, m - mOffset);
                    GemmCoord actualSubShape{actualM, actualN, kActual};

                    auto gmBlockA = gmA[params.layoutA.GetOffset(MatrixCoord{mOffset, kStart})];
                    auto layoutBlockA = params.layoutA.GetTileLayout(actualSubShape.GetCoordMK());
                    auto gmBlockC = gmPartialBase[static_cast<int64_t>(kSplitIdx) * partialSliceElems +
                                                  params.layoutC.GetOffset(MatrixCoord{mOffset, nOffset})];
                    auto layoutBlockC = params.layoutC.GetTileLayout(actualSubShape.GetCoordMN());

                    blockMmad.ComputeFromStrip(gmBlockA, layoutBlockA, gmStrip[s], layoutStripB, gmBlockC, layoutBlockC,
                                               actualSubShape, (syncFirst && mSub == 0));
                }
                Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE2>(flagStripDone[s]);
            }
        }

        AscendC::SyncAll<false>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t aicoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();
        uint32_t splitK = params.splitK;
        uint32_t groupSize = params.groupSize;
        uint32_t kBlks = (k + groupSize - 1) / groupSize;
        uint32_t maxKSlice = ((kBlks + splitK - 1) / splitK) * groupSize;
        if (maxKSlice > k) {
            maxKSlice = k;
        }

        uint32_t mTiles = CeilDiv<L1TileShape::M>(m);
        uint32_t nTiles = CeilDiv<L1TileShape::N>(n);
        uint32_t mGroup = SelectMGroup(mTiles, nTiles, splitK, aicoreNum);
        uint32_t mGroupCount = CeilDiv(mTiles, mGroup);
        uint32_t totalTasks = mGroupCount * nTiles * splitK;

        int64_t stripElems = static_cast<int64_t>(maxKSlice) * static_cast<int64_t>(L1TileShape::N);
        int64_t bWorkBytes = static_cast<int64_t>(aicoreNum) * STRIP_STAGES * stripElems * sizeof(ElementB);
        bWorkBytes = (bWorkBytes + 511LL) & ~511LL;

        {
            BlockMmad blockMmad(resource, params.mmadParams);

            Arch::CrossCoreFlag flagStripReady[2] = {Arch::CrossCoreFlag(4), Arch::CrossCoreFlag(5)};
            Arch::CrossCoreFlag flagStripDone[2] = {Arch::CrossCoreFlag(6), Arch::CrossCoreFlag(7)};

            AscendC::GlobalTensor<ElementPrologueB> gmPrologueB;
            gmPrologueB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrPrologueB));
            gmPrologueB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::GlobalTensor<ElementScale> gmScaleFull;
            gmScaleFull.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.ptrPerGroupScale));

            AscendC::GlobalTensor<ElementB> gmStrip[STRIP_STAGES];
            for (uint32_t st = 0; st < STRIP_STAGES; ++st) {
                gmStrip[st].SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWorkspace) +
                                            static_cast<int64_t>(aicoreIdx * STRIP_STAGES + st) * stripElems);
            }

            uint32_t iter = 0;
            for (uint32_t taskIdx = aicoreIdx; taskIdx < totalTasks; taskIdx += aicoreNum, ++iter) {
                uint32_t kSplitIdx = taskIdx % splitK;
                uint32_t mnIdx = taskIdx / splitK;
                uint32_t nTileIdx = mnIdx % nTiles;
                uint32_t nOffset = nTileIdx * L1TileShape::N;
                uint32_t actualN = min(L1TileShape::N, n - nOffset);

                uint32_t kBlkStart = (kBlks * kSplitIdx) / splitK;
                uint32_t kBlkEnd = (kBlks * (kSplitIdx + 1)) / splitK;
                uint32_t kStart = kBlkStart * groupSize;
                uint32_t kEnd = min(k, kBlkEnd * groupSize);
                uint32_t kActual = kEnd - kStart;

                GemmCoord stripShape{L1TileShape::M, actualN, kActual};
                LayoutB layoutStripB{kActual, actualN};

                auto gmBlockPrologueB = gmPrologueB[params.layoutPrologueB.GetOffset(MatrixCoord{kStart, nOffset})];
                auto layoutBlockPrologueB = params.layoutPrologueB.GetTileLayout(MatrixCoord{kActual, actualN});

                uint32_t scaleRowNum = kBlkEnd - kBlkStart;
                uint32_t scaleColStart = nOffset / groupSize;
                uint32_t scaleColEnd = (nOffset + actualN - 1) / groupSize;
                uint32_t scaleColNum = scaleColEnd - scaleColStart + 1;
                auto gmBlockScale = gmScaleFull[params.layoutScale.GetOffset(MatrixCoord{kBlkStart, scaleColStart})];
                auto layoutBlockScale = params.layoutScale.GetTileLayout(MatrixCoord{scaleRowNum, scaleColNum});

                uint32_t s = (STRIP_STAGES == 2) ? (iter & 1u) : 0u;
                bool syncFirst = (STRIP_STAGES == 1) || (iter == 0);
                Catlass::Arch::CrossCoreWaitFlag(flagStripDone[s]);
                blockMmad.PrologueStrip(gmBlockPrologueB, layoutBlockPrologueB, gmStrip[s], layoutStripB, gmBlockScale,
                                        layoutBlockScale, groupSize, stripShape, syncFirst);
                if (!syncFirst) {
                    Catlass::Arch::CrossCoreSetFlag<0x02, PIPE_MTE3>(flagStripReady[s]);
                }
            }

            Catlass::Arch::CrossCoreWaitFlag(flagStripDone[0]);
            if constexpr (STRIP_STAGES == 2) {
                Catlass::Arch::CrossCoreWaitFlag(flagStripDone[1]);
            }
        }

        AscendC::SyncAll<false>();

        // Cooperative AIV Split-K FP32 -> BF16 reduction
        uint64_t totalElems = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivIdx = AscendC::GetBlockIdx();

        AscendC::GlobalTensor<ElementPartialC> gmPartialBase;
        gmPartialBase.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPartialC *>(params.ptrWorkspace + bWorkBytes));
        gmPartialBase.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<ElementOut> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOut *>(params.ptrC));

        constexpr uint32_t kChunkMax = 16384;
        uint64_t perCore = ((totalElems + aivNum - 1) / aivNum + 63ULL) & ~63ULL;
        uint64_t start = static_cast<uint64_t>(aivIdx) * perCore;
        if (start >= totalElems) {
            return;
        }
        uint64_t end = start + perCore;
        if (end > totalElems) {
            end = totalElems;
        }

        AscendC::LocalTensor<float> accBuf = resource.ubBuf.template GetBufferByByte<float>(0);
        AscendC::LocalTensor<float> sliceBuf =
            resource.ubBuf.template GetBufferByByte<float>(kChunkMax * sizeof(float));
        AscendC::LocalTensor<ElementOut> outBuf =
            resource.ubBuf.template GetBufferByByte<ElementOut>(2 * kChunkMax * sizeof(float));

        for (uint64_t off = start; off < end; off += kChunkMax) {
            uint32_t cnt = (end - off < kChunkMax) ? static_cast<uint32_t>(end - off) : kChunkMax;
            uint32_t cntRound = (cnt + 63u) & ~63u;

            AscendC::DataCopyExtParams inExt(1, cnt * sizeof(float), 0, 0, 0);
            AscendC::DataCopyPadExtParams<float> inPad(false, 0, 0, 0);
            AscendC::DataCopyPad(accBuf, gmPartialBase[off], inExt, inPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t s = 1; s < splitK; ++s) {
                AscendC::DataCopyPad(sliceBuf, gmPartialBase[static_cast<uint64_t>(s) * totalElems + off], inExt,
                                     inPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Add<float>(accBuf, accBuf, sliceBuf, cntRound);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }

            AscendC::Cast<ElementOut, float>(outBuf, accBuf, AscendC::RoundMode::CAST_RINT, cntRound);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            AscendC::DataCopyExtParams outExt(1, cnt * sizeof(ElementOut), 0, 0, 0);
            AscendC::DataCopyPad(gmC[off], outBuf, outExt);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

private:
    Arch::Resource<ArchTag> resource;
};

}  // namespace Catlass::Gemm::Kernel

#endif  // CATLASS_GEMM_KERNEL_FP8_W8A16_MATMUL_HPP
