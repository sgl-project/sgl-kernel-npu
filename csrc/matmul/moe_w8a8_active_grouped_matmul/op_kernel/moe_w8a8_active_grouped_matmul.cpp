// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

/*
 * Active-Expert Indirect Streaming W8A8 MoE GroupedMatmul + SwiGLU + Down Kernel (arch22, MIX_AIC_1_2)
 *
 * Designed for low/medium-batch decode and speculative verification on high-expert MoE models
 * (e.g., DeepSeek-V3, Qwen3-MoE, Qwen3.5-MoE) across Dual-SoC Ascend910B (20 AIC / 40 AIV)
 * and Ascend910_93 (20/40 and 24/48 AIC/AIV) targets:
 *   - Stage 0 (CompactActiveGroups): 1-AIV active-expert scan skipping empty experts via 64-bit
 *     multi-expert zero checks and emitting packed 32-bit tile descriptors
 *     ((rowStart << 16) | (actualM << 10) | expertId) in device memory with zero host sync.
 *   - Stage 1 (MoeW13ActiveSwigluQuantOp): Cube INT8xINT8 (FRACTAL_NZ) W13 GEMM paired with AIV
 *     FP32 dequant + SwiGLU + per-token dynamic symmetric INT8 quantization.
 *   - Stage 2 (MoeW2ActiveDequantBf16Op): Continuous inter-tile + intra-tile streaming ping-pong
 *     Cube engine (L1A[2], L1B[2], L0A[2], L0B[2], L0C[2]) for K2 in {128, 160, 256, 320, 512,
 *     640, 768, 1024}, paired with adaptive Full/Wide-Chunk vs Split-N wave scheduling and AIV
 *     BF16 dequantization.
 */

#include "moe_w8a8_active_grouped_matmul_tiling.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"

namespace {

using ArchTag = Catlass::Arch::AtlasA2;
using DispatchPolicy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
using DispatchPolicyNoUnit = Catlass::Gemm::MmadAtlasA2Pingpong<false>;
using AType = Catlass::Gemm::GemmType<int8_t, Catlass::layout::RowMajor>;
using BType = Catlass::Gemm::GemmType<int8_t, Catlass::layout::zN>;
using CType = Catlass::Gemm::GemmType<int32_t, Catlass::layout::RowMajor>;

// W13 (320-family): K % 64 == 0, k2 in {160, 320, 640}
// L1TileShape::M = 32 satisfies 32B (256-bit) int8 alignment check while actualM <= 16 (mRound = 16).
using W13L1Tile320 = Catlass::GemmShape<32, 320, 512>;
using W13L0Tile320 = Catlass::GemmShape<32, 320, 64>;
using W13BlockMmad320 =
    Catlass::Gemm::Block::BlockMmad<DispatchPolicy, W13L1Tile320, W13L0Tile320, AType, BType, CType>;

// W13 (256-family): K % 64 == 0, k2 in {128, 256, 512, 768, 1024}
using W13L1Tile256 = Catlass::GemmShape<32, 256, 512>;
using W13L0Tile256 = Catlass::GemmShape<32, 256, 64>;
using W13BlockMmad256 =
    Catlass::Gemm::Block::BlockMmad<DispatchPolicy, W13L1Tile256, W13L0Tile256, AType, BType, CType>;

// W2 streaming Cube template: K2 in {128, 160, 256, 320, 512, 640, 768, 1024}, NTile in {512, 256, 128}
template <uint32_t K2Val, uint32_t KPartVal, uint32_t NTileVal>
using W2TplBaseBlockMmad =
    Catlass::Gemm::Block::BlockMmad<DispatchPolicyNoUnit, Catlass::GemmShape<32, NTileVal, K2Val>,
                                    Catlass::GemmShape<32, NTileVal, KPartVal>, AType, BType, CType>;

constexpr uint32_t kStages = 2u;
constexpr uint32_t kMaxTiles = optiling::kMoeActiveMaxTiles;
constexpr uint32_t kHdrTileOffset = optiling::kMoeActiveHdrWords;
constexpr uint32_t kMaxSlotElems = 16u * optiling::kMoeActiveMaxSlotCols;

__aicore__ inline uint32_t AlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

__aicore__ inline void UnpackTileDesc(uint32_t packed, int32_t &expertId, int32_t &rowStart, uint32_t &actualM)
{
    expertId = static_cast<int32_t>(packed & 0x3FFu);
    actualM = (packed >> 10) & 0x3Fu;
    rowStart = static_cast<int32_t>(packed >> 16);
}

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

__aicore__ inline void InvalidateTileTableAic(AscendC::GlobalTensor<uint32_t> &gHdr, uint32_t &outNumTiles)
{
    __asm__ __volatile__("" ::: "memory");
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        gHdr);
    __asm__ __volatile__("" ::: "memory");
    outNumTiles = gHdr.GetValue(0);
}

__aicore__ inline void LoadTileTableAiv(const AscendC::GlobalTensor<uint32_t> &gHdr,
                                        AscendC::LocalTensor<uint32_t> &ubHdr, AscendC::LocalTensor<uint32_t> &ubPacked,
                                        uint32_t &outNumTiles)
{
    AscendC::DataCopy(ubHdr, gHdr, 8u);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    DcciUbLine(ubHdr);
    outNumTiles = ubHdr.GetValue(0);
    if (outNumTiles > 0u) {
        const uint32_t alignedTiles = (outNumTiles + 7u) & ~7u;
        AscendC::DataCopy(ubPacked, gHdr[kHdrTileOffset], alignedTiles);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        DcciUbAll(ubPacked);
    }
}

__aicore__ inline void EmitExpertTiles(__ubuf__ uint32_t *outPtr, uint32_t expId, int32_t rawCnt, int32_t maxRowsI32,
                                       int32_t mTileI32, uint32_t &numTiles, int32_t &runningRow)
{
    const int32_t avail = maxRowsI32 - runningRow;
    const int32_t cnt = (rawCnt > avail) ? avail : rawCnt;
    if (cnt > 0) {
        int32_t rem = cnt;
        int32_t cur = runningRow;
        while (rem > 0 && numTiles < kMaxTiles) {
            const int32_t chunk = (rem > mTileI32) ? mTileI32 : rem;
            outPtr[kHdrTileOffset + numTiles] =
                (static_cast<uint32_t>(cur) << 16) | (static_cast<uint32_t>(chunk) << 10) | expId;
            ++numTiles;
            cur += chunk;
            rem -= chunk;
        }
        runningRow += cnt;
    }
}

// Stage 0: 1-AIV active-expert scan building packed 32-bit M_tile=16 descriptor table
__aicore__ inline void RunCompactActiveGroupsAiv(GM_ADDR groupListGm, GM_ADDR hdrGm, uint32_t totalRows,
                                                 uint32_t numExperts, uint32_t isCumsumInput, uint32_t isInt64Input,
                                                 uint32_t mTileSize)
{
    if (AscendC::GetBlockIdx() != 0u || numExperts == 0u || mTileSize == 0u) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> glBuf, outBuf;
    const uint32_t glBytes = AlignUp(numExperts * (isInt64Input ? 8u : 4u), 64u);
    pipe.InitBuffer(glBuf, glBytes);
    pipe.InitBuffer(outBuf, (kHdrTileOffset + kMaxTiles) * 4u);

    AscendC::LocalTensor<uint32_t> ubOut = outBuf.Get<uint32_t>();
    __ubuf__ uint32_t *outPtr = reinterpret_cast<__ubuf__ uint32_t *>(ubOut.GetPhyAddr());
    for (uint32_t i = 0u; i < kHdrTileOffset; ++i) {
        outPtr[i] = 0u;
    }

    uint32_t numTiles = 0u;
    int32_t runningRow = 0;
    const int32_t maxRowsI32 = static_cast<int32_t>(totalRows);
    const int32_t mTileI32 = static_cast<int32_t>(mTileSize);

    if (isInt64Input != 0u) {
        AscendC::LocalTensor<int64_t> ubGl = glBuf.Get<int64_t>();
        AscendC::GlobalTensor<int64_t> gGl;
        gGl.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(groupListGm));
        if ((numExperts & 3u) == 0u) {
            AscendC::DataCopy(ubGl, gGl, numExperts);
        } else {
            AscendC::DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubGl, gGl, AscendC::DataCopyExtParams{1, numExperts * 8u, 0, 0, 0}, pad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        DcciUbAll(ubGl);

        __ubuf__ const uint64_t *p64 = reinterpret_cast<__ubuf__ const uint64_t *>(ubGl.GetPhyAddr());
        if (isCumsumInput == 0u) {
            uint32_t e = 0u;
            for (; e + 4u <= numExperts; e += 4u) {
                if ((p64[e] | p64[e + 1u] | p64[e + 2u] | p64[e + 3u]) == 0ULL) {
                    continue;
                }
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const int64_t raw = static_cast<int64_t>(p64[e + j]);
                    EmitExpertTiles(outPtr, e + j, (raw > 0) ? static_cast<int32_t>(raw) : 0, maxRowsI32, mTileI32,
                                    numTiles, runningRow);
                }
            }
            for (; e < numExperts; ++e) {
                const int64_t raw = static_cast<int64_t>(p64[e]);
                EmitExpertTiles(outPtr, e, (raw > 0) ? static_cast<int32_t>(raw) : 0, maxRowsI32, mTileI32, numTiles,
                                runningRow);
            }
        } else {
            int64_t prevCs = 0;
            for (uint32_t e = 0u; e < numExperts; ++e) {
                const int64_t raw = static_cast<int64_t>(p64[e]);
                const int64_t diff = raw - prevCs;
                prevCs = raw;
                EmitExpertTiles(outPtr, e, (diff > 0) ? static_cast<int32_t>(diff) : 0, maxRowsI32, mTileI32, numTiles,
                                runningRow);
            }
        }
    } else {
        AscendC::LocalTensor<int32_t> ubGl = glBuf.Get<int32_t>();
        AscendC::GlobalTensor<int32_t> gGl;
        gGl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(groupListGm));
        if ((numExperts & 7u) == 0u) {
            AscendC::DataCopy(ubGl, gGl, numExperts);
        } else {
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubGl, gGl, AscendC::DataCopyExtParams{1, numExperts * 4u, 0, 0, 0}, pad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        DcciUbAll(ubGl);

        __ubuf__ const int32_t *p32 = reinterpret_cast<__ubuf__ const int32_t *>(ubGl.GetPhyAddr());
        __ubuf__ const uint64_t *p64 = reinterpret_cast<__ubuf__ const uint64_t *>(ubGl.GetPhyAddr());
        if (isCumsumInput == 0u) {
            uint32_t e = 0u;
            for (; e + 8u <= numExperts; e += 8u) {
                const uint32_t k = e >> 1;
                if ((p64[k] | p64[k + 1u] | p64[k + 2u] | p64[k + 3u]) == 0ULL) {
                    continue;
                }
                for (uint32_t j = 0u; j < 8u; ++j) {
                    EmitExpertTiles(outPtr, e + j, p32[e + j], maxRowsI32, mTileI32, numTiles, runningRow);
                }
            }
            for (; e < numExperts; ++e) {
                EmitExpertTiles(outPtr, e, p32[e], maxRowsI32, mTileI32, numTiles, runningRow);
            }
        } else {
            int32_t prevCs = 0;
            for (uint32_t e = 0u; e < numExperts; ++e) {
                const int32_t raw = p32[e];
                const int32_t diff = raw - prevCs;
                prevCs = raw;
                EmitExpertTiles(outPtr, e, diff, maxRowsI32, mTileI32, numTiles, runningRow);
            }
        }
    }

    outPtr[0] = numTiles;
    outPtr[1] = static_cast<uint32_t>(runningRow);
    const uint32_t totalU32 = AlignUp(kHdrTileOffset + numTiles, 8u);
    DcciUbAll(ubOut);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    AscendC::GlobalTensor<uint32_t> gHdr;
    gHdr.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(hdrGm));
    AscendC::DataCopy(gHdr, ubOut, totalU32);
}

// Continuous inter-tile + intra-tile streaming Cube engine for W2
template <uint32_t K2Val, uint32_t KPartVal, uint32_t NTileVal>
class W2StreamingMmadTpl : public W2TplBaseBlockMmad<K2Val, KPartVal, NTileVal>
{
public:
    using Base = W2TplBaseBlockMmad<K2Val, KPartVal, NTileVal>;
    using Base::copyGmToL1A;
    using Base::copyGmToL1B;
    using Base::copyL0CToGm;
    using Base::copyL1ToL0A;
    using Base::copyL1ToL0B;
    using Base::l0AEventList;
    using Base::l0AListId;
    using Base::l0ATensorList;
    using Base::l0BEventList;
    using Base::l0BListId;
    using Base::l0BTensorList;
    using Base::l1AEventList;
    using Base::l1ATensorList;
    using Base::l1BEventList;
    using Base::l1BTensorList;
    using Base::STAGES;
    using Base::tileMmad;
    using typename Base::L1AAlignHelper;
    using typename Base::L1TileShape;
    using typename Base::LayoutAInL0;
    using typename Base::LayoutAInL1;
    using typename Base::LayoutBInL0;
    using typename Base::LayoutBInL1;
    using typename Base::LayoutCInL0;

    static constexpr uint32_t K2 = K2Val;
    static constexpr uint32_t NTile = NTileVal;
    static constexpr uint32_t KPart = KPartVal;
    static constexpr uint32_t KPartLoop = K2 / KPart;
    static constexpr uint32_t L0C_PINGPONG_BYTES = 16u * NTile * sizeof(int32_t);

    CATLASS_DEVICE
    explicit W2StreamingMmadTpl(Catlass::Arch::Resource<ArchTag> &resource) : Base(resource)
    {
        l0CTensorList_[0] = resource.l0CBuf.template GetBufferByByte<int32_t>(0);
        l0CTensorList_[1] = resource.l0CBuf.template GetBufferByByte<int32_t>(L0C_PINGPONG_BYTES);
        cFixMEvent_[0] = EVENT_ID0;
        cFixMEvent_[1] = EVENT_ID1;
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }

    CATLASS_DEVICE
    ~W2StreamingMmadTpl()
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }

    CATLASS_DEVICE
    void PreloadTask(const AscendC::GlobalTensor<int8_t> &gmA, uint32_t actualM,
                     const AscendC::GlobalTensor<int8_t> &gmBSubtile, const Catlass::layout::zN &layoutB)
    {
        auto layoutAInL1 = LayoutAInL1::template MakeLayout<int8_t>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<int8_t>(L1TileShape::K, L1TileShape::N);
        Catlass::layout::RowMajor layoutA{actualM, K2};

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[aStage_]);
        auto layoutTileA = layoutA.GetTileLayout(Catlass::MakeCoord(actualM, K2));
        copyGmToL1A(l1ATensorList[aStage_], gmA, layoutAInL1, layoutTileA);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[aStage_]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[bStage_]);
        auto layoutTileB = layoutB.GetTileLayout(Catlass::MakeCoord(K2, NTile));
        copyGmToL1B(l1BTensorList[bStage_], gmBSubtile, layoutBInL1, layoutTileB);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[bStage_]);
    }

    CATLASS_DEVICE
    void ExecuteTask(const AscendC::GlobalTensor<int8_t> &gmBExpert, const Catlass::layout::zN &layoutB,
                     const AscendC::GlobalTensor<int32_t> &gmCSlot, const Catlass::layout::RowMajor &layoutSlotC,
                     uint32_t actualM, uint32_t ntStart, uint32_t ntCount, bool hasNextTask,
                     const AscendC::GlobalTensor<int8_t> &nextGmA, uint32_t nextActualM,
                     const AscendC::GlobalTensor<int8_t> &nextGmBSubtile)
    {
        const uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        auto layoutAInL1 = LayoutAInL1::template MakeLayout<int8_t>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<int8_t>(L1TileShape::K, L1TileShape::N);
        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(Catlass::MakeCoord(mRound, NTile));
        auto layoutTileB = layoutB.GetTileLayout(Catlass::MakeCoord(K2, NTile));

        auto l1ATensor = l1ATensorList[aStage_];

        for (uint32_t idx = 0u; idx < ntCount; ++idx) {
            const uint32_t bNext = 1u - bStage_;
            if (idx + 1u < ntCount) {
                const uint32_t ntNext = ntStart + idx + 1u;
                auto gmTileBNext = gmBExpert[layoutB.GetOffset(Catlass::MatrixCoord{0, ntNext * NTile})];
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[bNext]);
                copyGmToL1B(l1BTensorList[bNext], gmTileBNext, layoutBInL1, layoutTileB);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[bNext]);
            } else if (hasNextTask) {
                const uint32_t aNext = 1u - aStage_;
                Catlass::layout::RowMajor nextLayoutA{nextActualM, K2};
                auto nextTileA = nextLayoutA.GetTileLayout(Catlass::MakeCoord(nextActualM, K2));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[aNext]);
                copyGmToL1A(l1ATensorList[aNext], nextGmA, layoutAInL1, nextTileA);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[aNext]);

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[bNext]);
                copyGmToL1B(l1BTensorList[bNext], nextGmBSubtile, layoutBInL1, layoutTileB);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[bNext]);
            }

            auto l1BTensor = l1BTensorList[bStage_];
            auto l0CTile = l0CTensorList_[cStage_];

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cFixMEvent_[cStage_]);
            if (idx == 0u) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[aStage_]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[bStage_]);

            for (uint32_t kp = 0u; kp < KPartLoop; ++kp) {
                auto l0ATile = l0ATensorList[l0AListId];
                auto l0BTile = l0BTensorList[l0BListId];
                LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<int8_t>(mRound, KPart);
                LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<int8_t>(KPart, NTile);

                auto l1ATile = l1ATensor[layoutAInL1.GetOffset(Catlass::MatrixCoord{0, kp * KPart})];
                auto l1BTile = l1BTensor[layoutBInL1.GetOffset(Catlass::MatrixCoord{kp * KPart, 0})];

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                copyL1ToL0A(l0ATile, l1ATile, layoutAInL0, layoutAInL1);
                if ((idx + 1u == ntCount) && (kp + 1u == KPartLoop)) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[aStage_]);
                }

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                copyL1ToL0B(l0BTile, l1BTile, layoutBInL0, layoutBInL1);
                if (kp + 1u == KPartLoop) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[bStage_]);
                }

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                tileMmad(l0CTile, l0ATile, l0BTile, mRound, NTile, KPart, (kp == 0u), 0b00);

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                l0BListId = (l0BListId + 1u < STAGES) ? (l0BListId + 1u) : 0u;
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                l0AListId = (l0AListId + 1u < STAGES) ? (l0AListId + 1u) : 0u;
            }

            auto layoutBlock = layoutSlotC.GetTileLayout(Catlass::MakeCoord(actualM, NTile));
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cFixMEvent_[cStage_]);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cFixMEvent_[cStage_]);
            copyL0CToGm(gmCSlot[idx * NTile], l0CTile, layoutBlock, layoutInL0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cFixMEvent_[cStage_]);

            cStage_ ^= 1u;
            bStage_ = bNext;
        }

        aStage_ ^= 1u;
    }

private:
    AscendC::LocalTensor<int32_t> l0CTensorList_[2];
    int32_t cFixMEvent_[2];
    uint32_t aStage_{0u};
    uint32_t bStage_{0u};
    uint32_t cStage_{0u};
};

// Stage 1: W13 Active GroupedMatmul + FP32 SwiGLU + Per-Token Dynamic INT8 Quantization
class MoeW13ActiveSwigluQuantOp
{
public:
    CATLASS_DEVICE
    MoeW13ActiveSwigluQuantOp()
    {
        Catlass::Arch::FlagID fid = 0;
        for (uint32_t s = 0u; s < kStages; ++s) {
            flagAicDone_[s] = Catlass::Arch::CrossCoreFlag(fid++);
            flagAivDone_[s] = Catlass::Arch::CrossCoreFlag(fid++);
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void Run(GM_ADDR xInt8Gm, GM_ADDR w13NzGm, GM_ADDR w13ScaleFp32Gm, GM_ADDR xScaleFp32Gm,
                            GM_ADDR hdrGm, GM_ADDR outInt8Gm, GM_ADDR outScaleFp32Gm, GM_ADDR workspaceGm,
                            uint32_t nHalf, uint32_t kDim);

private:
    Catlass::Arch::Resource<ArchTag> resource_;
    Catlass::Arch::CrossCoreFlag flagAicDone_[kStages];
    Catlass::Arch::CrossCoreFlag flagAivDone_[kStages];
};

template <>
CATLASS_DEVICE void MoeW13ActiveSwigluQuantOp::Run<AscendC::AIC>(GM_ADDR xInt8Gm, GM_ADDR w13NzGm,
                                                                 GM_ADDR /*w13ScaleFp32Gm*/, GM_ADDR /*xScaleFp32Gm*/,
                                                                 GM_ADDR hdrGm, GM_ADDR /*outInt8Gm*/,
                                                                 GM_ADDR /*outScaleFp32Gm*/, GM_ADDR workspaceGm,
                                                                 uint32_t nHalf, uint32_t kDim)
{
    const uint32_t K = kDim;
    const uint32_t n13 = 2u * nHalf;
    const uint32_t slotElems = 16u * n13;

    AscendC::GlobalTensor<uint32_t> gHdr;
    gHdr.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(hdrGm));

    uint32_t numTiles = 0u;
    InvalidateTileTableAic(gHdr, numTiles);
    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t coreNum = AscendC::GetBlockNum();
    if (coreIdx >= numTiles) {
        return;
    }

    AscendC::GlobalTensor<int8_t> gmA, gmB;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(xInt8Gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(w13NzGm));
    AscendC::GlobalTensor<int32_t> gmC;
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceGm));

    const auto layoutB = Catlass::layout::zN::MakeLayout<int8_t>(K, n13);

    uint32_t stageId = 0u;
    uint32_t stageUsed = 0u;

    if ((nHalf % 160u) == 0u) {
        W13BlockMmad320 blockMmad(resource_);
        const Catlass::layout::RowMajor layoutSlotC{16, (nHalf == 160u) ? 320u : nHalf};
        for (uint32_t t = coreIdx; t < numTiles; t += coreNum) {
            int32_t expertId = 0;
            int32_t rowStart = 0;
            uint32_t actualM = 0u;
            UnpackTileDesc(gHdr.GetValue(kHdrTileOffset + t), expertId, rowStart, actualM);

            if (stageUsed == kStages) {
                Catlass::Arch::CrossCoreWaitFlag(flagAivDone_[stageId]);
            } else {
                ++stageUsed;
            }

            const int64_t offA = static_cast<int64_t>(rowStart) * static_cast<int64_t>(K);
            const int64_t offB = static_cast<int64_t>(expertId) * static_cast<int64_t>(K) * static_cast<int64_t>(n13);
            const int64_t slotBase =
                static_cast<int64_t>(stageId * coreNum + coreIdx) * static_cast<int64_t>(slotElems);

            const Catlass::layout::RowMajor layoutA{actualM, K};
            const Catlass::GemmCoord shape320{actualM, 320u, K};

            if (nHalf == 160u) {
                blockMmad(gmA[offA], layoutA, gmB[offB], layoutB, gmC[slotBase], layoutSlotC, shape320);
            } else {
                const uint32_t numSub = nHalf / 320u;
                for (uint32_t sub = 0u; sub < numSub; ++sub) {
                    const int64_t offBG = layoutB.GetOffset(Catlass::MatrixCoord{0, sub * 320u});
                    const int64_t offBU = layoutB.GetOffset(Catlass::MatrixCoord{0, nHalf + sub * 320u});
                    blockMmad(gmA[offA], layoutA, gmB[offB + offBG], layoutB, gmC[slotBase + sub * 320u], layoutSlotC,
                              shape320);
                    blockMmad(gmA[offA], layoutA, gmB[offB + offBU], layoutB, gmC[slotBase + 16u * nHalf + sub * 320u],
                              layoutSlotC, shape320);
                }
            }

            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicDone_[stageId]);
            stageId = (stageId + 1u < kStages) ? (stageId + 1u) : 0u;
        }
    } else {
        W13BlockMmad256 blockMmad(resource_);
        const Catlass::layout::RowMajor layoutSlotC{16, (nHalf == 128u) ? 256u : nHalf};
        for (uint32_t t = coreIdx; t < numTiles; t += coreNum) {
            int32_t expertId = 0;
            int32_t rowStart = 0;
            uint32_t actualM = 0u;
            UnpackTileDesc(gHdr.GetValue(kHdrTileOffset + t), expertId, rowStart, actualM);

            if (stageUsed == kStages) {
                Catlass::Arch::CrossCoreWaitFlag(flagAivDone_[stageId]);
            } else {
                ++stageUsed;
            }

            const int64_t offA = static_cast<int64_t>(rowStart) * static_cast<int64_t>(K);
            const int64_t offB = static_cast<int64_t>(expertId) * static_cast<int64_t>(K) * static_cast<int64_t>(n13);
            const int64_t slotBase =
                static_cast<int64_t>(stageId * coreNum + coreIdx) * static_cast<int64_t>(slotElems);

            const Catlass::layout::RowMajor layoutA{actualM, K};
            const Catlass::GemmCoord shape256{actualM, 256u, K};

            if (nHalf == 128u) {
                blockMmad(gmA[offA], layoutA, gmB[offB], layoutB, gmC[slotBase], layoutSlotC, shape256);
            } else {
                const uint32_t numSub = nHalf / 256u;
                for (uint32_t sub = 0u; sub < numSub; ++sub) {
                    const int64_t offBG = layoutB.GetOffset(Catlass::MatrixCoord{0, sub * 256u});
                    const int64_t offBU = layoutB.GetOffset(Catlass::MatrixCoord{0, nHalf + sub * 256u});
                    blockMmad(gmA[offA], layoutA, gmB[offB + offBG], layoutB, gmC[slotBase + sub * 256u], layoutSlotC,
                              shape256);
                    blockMmad(gmA[offA], layoutA, gmB[offB + offBU], layoutB, gmC[slotBase + 16u * nHalf + sub * 256u],
                              layoutSlotC, shape256);
                }
            }

            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicDone_[stageId]);
            stageId = (stageId + 1u < kStages) ? (stageId + 1u) : 0u;
        }
    }

    while (stageUsed > 0u) {
        const uint32_t waitStage = (stageId >= stageUsed) ? (stageId - stageUsed) : (stageId + kStages - stageUsed);
        Catlass::Arch::CrossCoreWaitFlag(flagAivDone_[waitStage]);
        --stageUsed;
    }
}

template <>
CATLASS_DEVICE void MoeW13ActiveSwigluQuantOp::Run<AscendC::AIV>(GM_ADDR /*xInt8Gm*/, GM_ADDR /*w13NzGm*/,
                                                                 GM_ADDR w13ScaleFp32Gm, GM_ADDR xScaleFp32Gm,
                                                                 GM_ADDR hdrGm, GM_ADDR outInt8Gm,
                                                                 GM_ADDR outScaleFp32Gm, GM_ADDR workspaceGm,
                                                                 uint32_t nHalf, uint32_t /*kDim*/)
{
    // Max supported nHalf = 1024; total UB allocation = 48.6 KB << 192 KB per AIV.
    constexpr uint32_t MaxNHalf = 1024u;
    const uint32_t n13 = 2u * nHalf;
    const uint32_t slotElems = 16u * n13;
    const uint32_t redBlocks32 = nHalf / 32u;

    uint32_t ubOff = 0u;
    auto ubHdr = resource_.ubBuf.template GetBufferByByte<uint32_t>(ubOff);
    ubOff += 32u;
    auto ubPacked = resource_.ubBuf.template GetBufferByByte<uint32_t>(ubOff);
    ubOff += kMaxTiles * 4u;

    AscendC::GlobalTensor<uint32_t> gHdr;
    gHdr.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(hdrGm));

    uint32_t numTiles = 0u;
    LoadTileTableAiv(gHdr, ubHdr, ubPacked, numTiles);

    const uint32_t subIdx = AscendC::GetSubBlockIdx();
    const uint32_t subNum = AscendC::GetSubBlockNum();
    const uint32_t coreIdx = AscendC::GetBlockIdx() / subNum;
    const uint32_t coreNum = AscendC::GetBlockNum();
    if (coreIdx >= numTiles) {
        return;
    }

    auto ubWSGate = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubWSUp = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubXS = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += 64u;
    auto ubGateI32 = resource_.ubBuf.template GetBufferByByte<int32_t>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubUpI32 = resource_.ubBuf.template GetBufferByByte<int32_t>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubGateF = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubUpF = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubTmpF = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubOnesF = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubAbsF = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxNHalf * 4u;
    auto ubRedWork = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += 256u;
    auto ubRedRes = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += 32u;
    auto ubHalf = resource_.ubBuf.template GetBufferByByte<half>(ubOff);
    ubOff += MaxNHalf * 2u;
    auto ubOutI8 = resource_.ubBuf.template GetBufferByByte<int8_t>(ubOff);
    ubOff += MaxNHalf;
    auto ubOutS = resource_.ubBuf.template GetBufferByByte<float>(ubOff);

    AscendC::Duplicate(ubOnesF, 1.0f, nHalf);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::GlobalTensor<int32_t> gmC;
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceGm));
    AscendC::GlobalTensor<float> gWS, gXS, gOutS;
    gWS.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(w13ScaleFp32Gm));
    gXS.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xScaleFp32Gm));
    gOutS.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outScaleFp32Gm));
    AscendC::GlobalTensor<int8_t> gOutI8;
    gOutI8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(outInt8Gm));

    AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0};

    int32_t cachedExpert = -1;
    uint32_t stageId = 0u;

    for (uint32_t t = coreIdx; t < numTiles; t += coreNum) {
        int32_t expertId = 0;
        int32_t rowStart = 0;
        uint32_t actualM = 0u;
        UnpackTileDesc(ubPacked.GetValue(t), expertId, rowStart, actualM);
        const int64_t slotBase = static_cast<int64_t>(stageId * coreNum + coreIdx) * static_cast<int64_t>(slotElems);

        Catlass::Arch::CrossCoreWaitFlag(flagAicDone_[stageId]);

        if (subIdx < actualM) {
            if (expertId != cachedExpert) {
                const int64_t wsOff = static_cast<int64_t>(expertId) * static_cast<int64_t>(n13);
                AscendC::DataCopy(ubWSGate, gWS[wsOff], nHalf);
                AscendC::DataCopy(ubWSUp, gWS[wsOff + nHalf], nHalf);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                cachedExpert = expertId;
            }

            AscendC::DataCopyPad(ubXS, gXS[rowStart], AscendC::DataCopyExtParams{1, actualM * 4u, 0, 0, 0}, padF);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            DcciUbLine(ubXS);

            for (uint32_t r = subIdx; r < actualM; r += subNum) {
                const float xs = ubXS.GetValue(r);
                if (nHalf == 160u || nHalf == 128u) {
                    AscendC::DataCopy(ubGateI32, gmC[slotBase + r * n13], nHalf);
                    AscendC::DataCopy(ubUpI32, gmC[slotBase + r * n13 + nHalf], nHalf);
                } else {
                    AscendC::DataCopy(ubGateI32, gmC[slotBase + r * nHalf], nHalf);
                    AscendC::DataCopy(ubUpI32, gmC[slotBase + 16u * nHalf + r * nHalf], nHalf);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(ubGateF, ubGateI32, AscendC::RoundMode::CAST_NONE, nHalf);
                AscendC::Cast(ubUpF, ubUpI32, AscendC::RoundMode::CAST_NONE, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubGateF, ubGateF, ubWSGate, nHalf);
                AscendC::Mul(ubUpF, ubUpF, ubWSUp, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubGateF, ubGateF, xs, nHalf);
                AscendC::Muls(ubUpF, ubUpF, xs, nHalf);
                AscendC::PipeBarrier<PIPE_V>();

                // SwiGLU: silu(gate) * up
                AscendC::Muls(ubTmpF, ubGateF, -1.0f, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubTmpF, ubTmpF, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ubTmpF, ubTmpF, 1.0f, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(ubTmpF, ubOnesF, ubTmpF, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubGateF, ubGateF, ubTmpF, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubGateF, ubGateF, ubUpF, nHalf);
                AscendC::PipeBarrier<PIPE_V>();

                // Per-token symmetric dynamic INT8 quantization
                AscendC::Abs(ubAbsF, ubGateF, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(ubRedWork, ubAbsF, 32, redBlocks32, 1, 1, 4,
                                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(ubRedRes, ubRedWork, redBlocks32, 1, 1, 1, 8,
                                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                DcciUbLine(ubRedRes);

                const float maxAbs = ubRedRes.GetValue(0);
                const float qScale = maxAbs / 127.0f;
                const float invScale = (qScale > 0.0f) ? (1.0f / qScale) : 0.0f;
                ubOutS.SetValue(0, qScale);
                DcciUbLine(ubOutS);

                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::Muls(ubGateF, ubGateF, invScale, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubHalf, ubGateF, AscendC::RoundMode::CAST_RINT, nHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubOutI8, ubHalf, AscendC::RoundMode::CAST_RINT, nHalf);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

                const int64_t outRow = static_cast<int64_t>(rowStart + static_cast<int32_t>(r));
                AscendC::DataCopy(gOutI8[outRow * nHalf], ubOutI8, nHalf);
                AscendC::DataCopyPad(gOutS[outRow], ubOutS, AscendC::DataCopyExtParams{1, 4u, 0, 0, 0});

                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivDone_[stageId]);
        stageId = (stageId + 1u < kStages) ? (stageId + 1u) : 0u;
    }
}

__aicore__ inline uint32_t SelectW2NTile(uint32_t k2Dim)
{
    if (k2Dim >= 1024u) {
        return 128u;
    }
    if (k2Dim >= 512u) {
        return 256u;
    }
    return 512u;
}

// Bound each wide task to <= 2560 columns so AIV subCols <= 1280 (UB <= 177.2 KB <= 192 KB)
// and workspace slot <= 16 * 2560 int32s across all hidden dimensions up to 7168.
__aicore__ inline uint32_t SelectW2WideChunkCols(uint32_t n2Dim)
{
    if (n2Dim <= optiling::kMoeActiveMaxSlotCols) {
        return n2Dim;
    }
    if ((n2Dim % 2048u) == 0u) {
        return 2048u;
    }
    if ((n2Dim % 1024u) == 0u) {
        return 1024u;
    }
    return 512u;
}

__aicore__ inline void DecodeW2Task(uint32_t task, uint32_t wideTasks, uint32_t fullTiles, uint32_t nWideGroups,
                                    uint32_t ntPerWideGroup, uint32_t nSubtiles, uint32_t &tileIdx, uint32_t &ntStart,
                                    uint32_t &ntCount)
{
    if (task < wideTasks) {
        tileIdx = task / nWideGroups;
        const uint32_t grp = task % nWideGroups;
        ntStart = grp * ntPerWideGroup;
        ntCount = ntPerWideGroup;
    } else {
        const uint32_t rem = task - wideTasks;
        tileIdx = fullTiles + (rem / nSubtiles);
        ntStart = rem % nSubtiles;
        ntCount = 1u;
    }
}

// Stage 2: Streaming W2 Active GroupedMatmul + BF16 Dequantization
class MoeW2ActiveDequantBf16Op
{
public:
    CATLASS_DEVICE
    MoeW2ActiveDequantBf16Op()
    {
        Catlass::Arch::FlagID fid = 0;
        for (uint32_t s = 0u; s < kStages; ++s) {
            flagAicDone_[s] = Catlass::Arch::CrossCoreFlag(fid++);
            flagAivDone_[s] = Catlass::Arch::CrossCoreFlag(fid++);
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void Run(GM_ADDR xInt8Gm, GM_ADDR w2NzGm, GM_ADDR w2ScaleFp32Gm, GM_ADDR xScaleFp32Gm, GM_ADDR hdrGm,
                            GM_ADDR outBf16Gm, GM_ADDR workspaceGm, uint32_t fullRowMinTiles, uint32_t k2Dim,
                            uint32_t n2Dim);

private:
    template <uint32_t K2Val, uint32_t KPartVal, uint32_t NTileVal>
    CATLASS_DEVICE void RunAicStreaming(GM_ADDR xInt8Gm, GM_ADDR w2NzGm, GM_ADDR workspaceGm,
                                        AscendC::GlobalTensor<uint32_t> &gHdr, uint32_t wideTasks, uint32_t fullTiles,
                                        uint32_t nWideGroups, uint32_t ntPerWideGroup, uint32_t totalTasks,
                                        uint32_t n2Dim);

    Catlass::Arch::Resource<ArchTag> resource_;
    Catlass::Arch::CrossCoreFlag flagAicDone_[kStages];
    Catlass::Arch::CrossCoreFlag flagAivDone_[kStages];
};

template <uint32_t K2Val, uint32_t KPartVal, uint32_t NTileVal>
CATLASS_DEVICE void MoeW2ActiveDequantBf16Op::RunAicStreaming(GM_ADDR xInt8Gm, GM_ADDR w2NzGm, GM_ADDR workspaceGm,
                                                              AscendC::GlobalTensor<uint32_t> &gHdr, uint32_t wideTasks,
                                                              uint32_t fullTiles, uint32_t nWideGroups,
                                                              uint32_t ntPerWideGroup, uint32_t totalTasks,
                                                              uint32_t n2Dim)
{
    constexpr uint32_t K2 = K2Val;
    constexpr uint32_t NTile = NTileVal;
    const uint32_t N2 = n2Dim;
    const uint32_t nSubtiles = N2 / NTile;

    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t coreNum = AscendC::GetBlockNum();

    W2StreamingMmadTpl<K2Val, KPartVal, NTileVal> mmad(resource_);
    AscendC::GlobalTensor<int8_t> gmA, gmB;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(xInt8Gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(w2NzGm));
    AscendC::GlobalTensor<int32_t> gmC;
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceGm));

    const auto layoutB = Catlass::layout::zN::MakeLayout<int8_t>(K2, N2);

    uint32_t curTile = 0u;
    uint32_t curNtStart = 0u;
    uint32_t curNtCount = 0u;
    DecodeW2Task(coreIdx, wideTasks, fullTiles, nWideGroups, ntPerWideGroup, nSubtiles, curTile, curNtStart,
                 curNtCount);

    int32_t curExp = 0;
    int32_t curRowStart = 0;
    uint32_t curM = 0u;
    UnpackTileDesc(gHdr.GetValue(kHdrTileOffset + curTile), curExp, curRowStart, curM);

    const int64_t firstOffA = static_cast<int64_t>(curRowStart) * static_cast<int64_t>(K2);
    const int64_t firstOffBExp = static_cast<int64_t>(curExp) * static_cast<int64_t>(K2) * static_cast<int64_t>(N2);
    const int64_t firstOffBSub = firstOffBExp + layoutB.GetOffset(Catlass::MatrixCoord{0, curNtStart * NTile});
    mmad.PreloadTask(gmA[firstOffA], curM, gmB[firstOffBSub], layoutB);

    uint32_t stageId = 0u;
    uint32_t stageUsed = 0u;

    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        const uint32_t chunkCols = curNtCount * NTile;
        const Catlass::layout::RowMajor layoutSlotC{16, chunkCols};
        const int64_t offBExp = static_cast<int64_t>(curExp) * static_cast<int64_t>(K2) * static_cast<int64_t>(N2);

        const uint32_t nextTask = task + coreNum;
        const bool hasNext = (nextTask < totalTasks);
        uint32_t nextTile = 0u;
        uint32_t nextNtStart = 0u;
        uint32_t nextNtCount = 0u;
        int32_t nextExp = 0;
        int32_t nextRowStart = 0;
        uint32_t nextM = 0u;
        int64_t nextOffA = 0;
        int64_t nextOffBSub = 0;
        if (hasNext) {
            DecodeW2Task(nextTask, wideTasks, fullTiles, nWideGroups, ntPerWideGroup, nSubtiles, nextTile, nextNtStart,
                         nextNtCount);
            UnpackTileDesc(gHdr.GetValue(kHdrTileOffset + nextTile), nextExp, nextRowStart, nextM);
            nextOffA = static_cast<int64_t>(nextRowStart) * static_cast<int64_t>(K2);
            nextOffBSub = static_cast<int64_t>(nextExp) * static_cast<int64_t>(K2) * static_cast<int64_t>(N2) +
                          layoutB.GetOffset(Catlass::MatrixCoord{0, nextNtStart * NTile});
        }

        if (stageUsed == kStages) {
            Catlass::Arch::CrossCoreWaitFlag(flagAivDone_[stageId]);
        } else {
            ++stageUsed;
        }

        const int64_t slotBase =
            static_cast<int64_t>(stageId * coreNum + coreIdx) * static_cast<int64_t>(kMaxSlotElems);

        mmad.ExecuteTask(gmB[offBExp], layoutB, gmC[slotBase], layoutSlotC, curM, curNtStart, curNtCount, hasNext,
                         gmA[nextOffA], nextM, gmB[nextOffBSub]);

        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicDone_[stageId]);
        stageId = (stageId + 1u < kStages) ? (stageId + 1u) : 0u;

        curTile = nextTile;
        curNtStart = nextNtStart;
        curNtCount = nextNtCount;
        curExp = nextExp;
        curRowStart = nextRowStart;
        curM = nextM;
    }

    while (stageUsed > 0u) {
        const uint32_t waitStage = (stageId >= stageUsed) ? (stageId - stageUsed) : (stageId + kStages - stageUsed);
        Catlass::Arch::CrossCoreWaitFlag(flagAivDone_[waitStage]);
        --stageUsed;
    }
}

template <>
CATLASS_DEVICE void MoeW2ActiveDequantBf16Op::Run<AscendC::AIC>(GM_ADDR xInt8Gm, GM_ADDR w2NzGm,
                                                                GM_ADDR /*w2ScaleFp32Gm*/, GM_ADDR /*xScaleFp32Gm*/,
                                                                GM_ADDR hdrGm, GM_ADDR /*outBf16Gm*/,
                                                                GM_ADDR workspaceGm, uint32_t fullRowMinTiles,
                                                                uint32_t k2Dim, uint32_t n2Dim)
{
    AscendC::GlobalTensor<uint32_t> gHdr;
    gHdr.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(hdrGm));

    uint32_t numTiles = 0u;
    InvalidateTileTableAic(gHdr, numTiles);
    if (numTiles == 0u) {
        return;
    }

    const uint32_t nTile = SelectW2NTile(k2Dim);
    const uint32_t nSubtiles = n2Dim / nTile;
    const uint32_t wChunkCols = SelectW2WideChunkCols(n2Dim);
    const uint32_t nWideGroups = n2Dim / wChunkCols;
    const uint32_t ntPerWideGroup = wChunkCols / nTile;

    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t coreNum = AscendC::GetBlockNum();
    const uint32_t remWaves = numTiles % coreNum;
    const bool splitTail = (remWaves > 0u && remWaves < fullRowMinTiles);
    const uint32_t fullTiles = splitTail ? (numTiles - remWaves) : numTiles;
    const uint32_t tailTiles = numTiles - fullTiles;
    const uint32_t wideTasks = fullTiles * nWideGroups;
    const uint32_t totalTasks = wideTasks + tailTiles * nSubtiles;
    if (coreIdx >= totalTasks) {
        return;
    }

    if (k2Dim == 128u) {
        RunAicStreaming<128u, 32u, 512u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 160u) {
        RunAicStreaming<160u, 32u, 512u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 256u) {
        RunAicStreaming<256u, 64u, 512u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 320u) {
        RunAicStreaming<320u, 64u, 512u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 512u) {
        RunAicStreaming<512u, 64u, 256u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 640u) {
        RunAicStreaming<640u, 64u, 256u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 768u) {
        RunAicStreaming<768u, 64u, 256u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                         ntPerWideGroup, totalTasks, n2Dim);
    } else if (k2Dim == 1024u) {
        RunAicStreaming<1024u, 64u, 128u>(xInt8Gm, w2NzGm, workspaceGm, gHdr, wideTasks, fullTiles, nWideGroups,
                                          ntPerWideGroup, totalTasks, n2Dim);
    }
}

template <>
CATLASS_DEVICE void MoeW2ActiveDequantBf16Op::Run<AscendC::AIV>(GM_ADDR /*xInt8Gm*/, GM_ADDR /*w2NzGm*/,
                                                                GM_ADDR w2ScaleFp32Gm, GM_ADDR xScaleFp32Gm,
                                                                GM_ADDR hdrGm, GM_ADDR outBf16Gm, GM_ADDR workspaceGm,
                                                                uint32_t fullRowMinTiles, uint32_t k2Dim,
                                                                uint32_t n2Dim)
{
    const uint32_t NTile = SelectW2NTile(k2Dim);
    constexpr uint32_t MaxSubCols = optiling::kMoeActiveMaxSlotCols / 2u;  // 1280
    const uint32_t N2 = n2Dim;
    const uint32_t nSubtiles = N2 / NTile;
    const uint32_t wChunkCols = SelectW2WideChunkCols(N2);
    const uint32_t nWideGroups = N2 / wChunkCols;
    const uint32_t ntPerWideGroup = wChunkCols / NTile;

    uint32_t ubOff = 0u;
    auto ubHdr = resource_.ubBuf.template GetBufferByByte<uint32_t>(ubOff);
    ubOff += 32u;
    auto ubPacked = resource_.ubBuf.template GetBufferByByte<uint32_t>(ubOff);
    ubOff += kMaxTiles * 4u;  // 8 KB

    AscendC::GlobalTensor<uint32_t> gHdr;
    gHdr.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(hdrGm));

    uint32_t numTiles = 0u;
    LoadTileTableAiv(gHdr, ubHdr, ubPacked, numTiles);
    if (numTiles == 0u) {
        return;
    }

    const uint32_t subIdx = AscendC::GetSubBlockIdx();
    const uint32_t subNum = AscendC::GetSubBlockNum();
    const uint32_t coreIdx = AscendC::GetBlockIdx() / subNum;
    const uint32_t coreNum = AscendC::GetBlockNum();
    const uint32_t remWaves = numTiles % coreNum;
    const bool splitTail = (remWaves > 0u && remWaves < fullRowMinTiles);
    const uint32_t fullTiles = splitTail ? (numTiles - remWaves) : numTiles;
    const uint32_t tailTiles = numTiles - fullTiles;
    const uint32_t wideTasks = fullTiles * nWideGroups;
    const uint32_t totalTasks = wideTasks + tailTiles * nSubtiles;
    if (coreIdx >= totalTasks) {
        return;
    }

    auto ubWS = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += MaxSubCols * 4u;  // 5,120 B
    auto ubXS = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += 64u;
    const uint32_t offI32 = ubOff;
    auto ubI32 = resource_.ubBuf.template GetBufferByByte<int32_t>(offI32);
    ubOff += 16u * MaxSubCols * 4u;  // 81,920 B
    auto ubF32 = resource_.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += 16u * MaxSubCols * 4u;  // 81,920 B (total UB = 177.2 KB <= 192 KB)
    // Alias ubOutBf over ubI32 after Cast(ubF32, ubI32) finishes
    auto ubOutBf = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(offI32);

    AscendC::GlobalTensor<int32_t> gmC;
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceGm));
    AscendC::GlobalTensor<float> gWS, gXS;
    gWS.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(w2ScaleFp32Gm));
    gXS.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xScaleFp32Gm));
    AscendC::GlobalTensor<bfloat16_t> gOutBf;
    gOutBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(outBf16Gm));

    AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0};

    int32_t cachedKey = -1;
    uint32_t stageId = 0u;

    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        uint32_t t = 0u;
        uint32_t ntStart = 0u;
        uint32_t ntCount = 0u;
        DecodeW2Task(task, wideTasks, fullTiles, nWideGroups, ntPerWideGroup, nSubtiles, t, ntStart, ntCount);
        const uint32_t chunkCols = ntCount * NTile;
        const uint32_t subCols = chunkCols / 2u;
        const uint32_t subColOff = subIdx * subCols;

        int32_t expertId = 0;
        int32_t rowStart = 0;
        uint32_t actualM = 0u;
        UnpackTileDesc(ubPacked.GetValue(t), expertId, rowStart, actualM);

        const uint32_t colBase = ntStart * NTile + subColOff;
        const int32_t wsKey = (expertId << 8) | (static_cast<int32_t>(ntStart) << 1) | ((ntCount > 1u) ? 1 : 0);
        const int64_t slotBase =
            static_cast<int64_t>(stageId * coreNum + coreIdx) * static_cast<int64_t>(kMaxSlotElems);

        const uint16_t cBurstBlocks = static_cast<uint16_t>((subCols * 4u) / 32u);
        const uint16_t cSrcGapBlocks = static_cast<uint16_t>(((chunkCols - subCols) * 4u) / 32u);
        const uint16_t outBurstBlocks = static_cast<uint16_t>((subCols * 2u) / 32u);
        const uint16_t outDstGapBlocks = static_cast<uint16_t>(((N2 - subCols) * 2u) / 32u);

        Catlass::Arch::CrossCoreWaitFlag(flagAicDone_[stageId]);

        if (wsKey != cachedKey) {
            AscendC::DataCopy(ubWS, gWS[static_cast<int64_t>(expertId) * static_cast<int64_t>(N2) + colBase], subCols);
            cachedKey = wsKey;
        }
        AscendC::DataCopyPad(ubXS, gXS[rowStart], AscendC::DataCopyExtParams{1, actualM * 4u, 0, 0, 0}, padF);
        if (actualM == 1u) {
            AscendC::DataCopy(ubI32, gmC[slotBase + subColOff], subCols);
        } else {
            AscendC::DataCopy(ubI32, gmC[slotBase + subColOff],
                              AscendC::DataCopyParams{static_cast<uint16_t>(actualM), cBurstBlocks, cSrcGapBlocks, 0u});
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        DcciUbLine(ubXS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t totalElems = actualM * subCols;
        AscendC::Cast(ubF32, ubI32, AscendC::RoundMode::CAST_NONE, totalElems);
        AscendC::PipeBarrier<PIPE_V>();

        if (actualM == 1u) {
            const float xs0 = ubXS.GetValue(0);
            AscendC::Mul(ubF32, ubF32, ubWS, subCols);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ubF32, ubF32, xs0, subCols);
        } else {
            for (uint32_t r = 0u; r < actualM; ++r) {
                AscendC::Mul(ubF32[r * subCols], ubF32[r * subCols], ubWS, subCols);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t r = 0u; r < actualM; ++r) {
                const float xs = ubXS.GetValue(r);
                AscendC::Muls(ubF32[r * subCols], ubF32[r * subCols], xs, subCols);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubOutBf, ubF32, AscendC::RoundMode::CAST_RINT, totalElems);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        const int64_t dstOff =
            static_cast<int64_t>(rowStart) * static_cast<int64_t>(N2) + static_cast<int64_t>(colBase);
        if (actualM == 1u) {
            AscendC::DataCopy(gOutBf[dstOff], ubOutBf, subCols);
        } else {
            AscendC::DataCopy(
                gOutBf[dstOff], ubOutBf,
                AscendC::DataCopyParams{static_cast<uint16_t>(actualM), outBurstBlocks, 0u, outDstGapBlocks});
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivDone_[stageId]);
        stageId = (stageId + 1u < kStages) ? (stageId + 1u) : 0u;
    }
}

}  // namespace

extern "C" __global__ __aicore__ void sgl_moe_w8a8_active_grouped_matmul(GM_ADDR x, GM_ADDR x_scale, GM_ADDR w13_weight,
                                                                         GM_ADDR w13_scale, GM_ADDR w2_weight,
                                                                         GM_ADDR w2_scale, GM_ADDR group_list,
                                                                         GM_ADDR tile_header, GM_ADDR inter_x,
                                                                         GM_ADDR inter_scale, GM_ADDR out,
                                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(optiling::MoeW8a8ActiveGroupedMatmulTilingData);
    GET_TILING_DATA(data, tiling);

    if (data.stage == 0u) {
        if constexpr (g_coreType == AscendC::AIV) {
            RunCompactActiveGroupsAiv(group_list, tile_header, data.totalRows, data.numExperts, data.isCumsumInput,
                                      data.isInt64GroupList, data.mTileSize);
        }
        return;
    }

    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (data.stage == 1u) {
        MoeW13ActiveSwigluQuantOp op;
        op.Run(x, w13_weight, w13_scale, x_scale, tile_header, inter_x, inter_scale, userWorkspace, data.k2Dim,
               data.k13Dim);
        return;
    }

    if (data.stage == 2u) {
        MoeW2ActiveDequantBf16Op op;
        op.Run(inter_x, w2_weight, w2_scale, inter_scale, tile_header, out, userWorkspace, data.fullRowMinTiles,
               data.k2Dim, data.n2Dim);
    }
}
