/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_epilogue_w4a8post_pertoken_v2.hpp
 * \brief
 */

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_W4A8_POST_PER_TOKEN_V2_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_W4A8_POST_PER_TOKEN_V2_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"

#include "dispatch_policy_custom.hpp"
#include "block_epilogue_pertoken_v2.hpp"
#include "const_args.hpp"
#include "get_tensor_addr.hpp"
#include "hccl_shmem.hpp"
#include "layout3d.hpp"
#include "per_token_v2_route_utils.hpp"

#define NO_POST_PROCESS

namespace Catlass::Epilogue::Block {
namespace detail {
template <bool Enabled, uint32_t Stages>
struct W4CombineBufferState {
    AscendC::LocalTensor<float> ubFp32;
    AscendC::LocalTensor<float> ubFp32L;
};
template <uint32_t Stages>
struct W4CombineBufferState<true, Stages> {
    AscendC::LocalTensor<float> ubFp32List[Stages];
    AscendC::LocalTensor<float> ubFp32LList[Stages];
    int32_t eventUbAuxVMTE2List[Stages];
};
}  // namespace detail

template <uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileCopy_, bool IS_A2_,
          bool EnableBatched_>
class BlockEpilogue<EpilogueAtlasA2W4A8PostPerTokenDequantV2<UB_STAGES_, EnableBatched_>, CType_,
                    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileCopy_, IS_A2_T<IS_A2_>>
    : private detail::W4CombineBufferState<EnableBatched_, UB_STAGES_>
{
public:
    using DispatchPolicy = EpilogueAtlasA2W4A8PostPerTokenDequantV2<UB_STAGES_, EnableBatched_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IS_A2 = IS_A2_T<IS_A2_>::Value;
    static constexpr uint32_t maxM = 128;

    // Data infos
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    using CopyScaleGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, Gemm::GemmType<float, layout::VectorLayout>>;
    // Tile copy
    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyUbToGmD = typename TileCopy_::CopyUbToGmD;

    using TileCopy2 =
        Epilogue::Tile::TileCopy<Arch::AtlasA2, Gemm::GemmType<float32_t, layout::RowMajor>,
                                 Gemm::GemmType<uint64_t, layout::VectorLayout>,
                                 Gemm::GemmType<float, layout::VectorLayout>, Gemm::GemmType<float, layout::RowMajor>>;
    using CopyUbToGmGMM2 = typename TileCopy2::CopyUbToGmD;
    using CopyGMToUBW = typename TileCopy2::CopyGmToUbC;

    struct Params {
        __gm__ int32_t *ptrTokenPerExpert{nullptr};
        int32_t EP;
        int32_t expertPerRank;
        int32_t n2;
        LayoutC layoutC;
        int32_t n0;
        int32_t rank;
        HcclShmem<IS_A2> shmem;
        int64_t offsetD;
        int64_t offsetWinOutD;
        Layout3D tokenPerExpertLayout;
        bool useUbRouteCache{false};
        int32_t ubRouteStride{0};
        AscendC::LocalTensor<int32_t> ubTokenPerExpert;
        AscendC::LocalTensor<int32_t> ubPreSumBeforeRank;

        CATLASS_DEVICE
        Params() {};
        CATLASS_DEVICE
        Params(int32_t EP_, int32_t expertPerRank_, int32_t rank_, __gm__ int32_t *ptrTokenPerExpert_, LayoutC layoutC_,
               int32_t n2_, int32_t n0_, HcclShmem<IS_A2> &shmem_, int64_t offsetD_, Layout3D tokenPerExpertLayout_)
            : ptrTokenPerExpert(ptrTokenPerExpert_),
              EP(EP_),
              expertPerRank(expertPerRank_),
              rank(rank_),
              layoutC(layoutC_),
              n2(n2_),
              n0(n0_),
              shmem(shmem_),
              offsetD(offsetD_),
              tokenPerExpertLayout(tokenPerExpertLayout_)
        {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const &resource, Params const &params = Params{}) : params(params)
    {
        // ub:192KB
        n0 = params.n0;
        size_t ubOffset = 0;
        int32_t eventVMTE2 = 0;
        int32_t eventMTE2V = 0;
        int32_t eventVMTE3 = 0;
        int32_t eventMTE3V = 0;
        for (int32_t i = 0; i < UB_STAGES; ++i) {
            ubCHList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);  // Upper 4 bits
            ubOffset += max_len * sizeof(ElementC);
            ubCLList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);  // Lower 4 bits
            ubOffset += max_len * sizeof(ElementC);
            ubweighAuxList[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += n0 * sizeof(float);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            ubOffset += max_len * sizeof(ElementD);
            scaleUbList[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += maxM * sizeof(float);
            source_scale_offset[i] = -1;

            eventUbTileCVMTE2List[i] = eventVMTE2++;
            eventUbScaleVMTE2List[i] = eventVMTE2++;
            if constexpr (EnableBatched_) {
                this->eventUbAuxVMTE2List[i] = eventVMTE2++;
            }
            eventUbTileCMTE2VList[i] = eventMTE2V++;
            eventUbTileWMTE2VList[i] = eventMTE2V++;
            eventUbTileDVMTE3List[i] = eventVMTE3++;
            eventUbTileDMTE3VList[i] = eventMTE3V++;
        }

        if constexpr (EnableBatched_) {
            static_assert(UB_STAGES == 2, "Split FP32 layout requires two stages");
            for (uint32_t stage = 0; stage < UB_STAGES; ++stage) {
                this->ubFp32List[stage] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
                ubOffset += FP32_STAGE_CAPACITY * sizeof(float);
                this->ubFp32LList[stage] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
                ubOffset += FP32_STAGE_CAPACITY * sizeof(float);
            }
        } else {
            this->ubFp32 = resource.ubBuf.template GetBufferByByte<float>(ubOffset);  // Upper 4 bits to fp32
            ubOffset += max_len * sizeof(float);
            this->ubFp32L = resource.ubBuf.template GetBufferByByte<float>(ubOffset);  // Lower 4 bits to fp32
            ubOffset += max_len * sizeof(float);
        }

        tokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrTokenPerExpert));
        tokenPerExpertLayout = params.tokenPerExpertLayout;
        is_ping = true;
        rankIdx = params.rank;
    }

    CATLASS_DEVICE
    void InitFlag()
    {
        for (int32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbTileDVMTE3List[i]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[i]);
            if constexpr (EnableBatched_) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(this->eventUbAuxVMTE2List[i]);
            }
        }
    }

    CATLASS_DEVICE
    void Finalize()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbTileDVMTE3List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[i]);
            if constexpr (EnableBatched_) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(this->eventUbAuxVMTE2List[i]);
            }
        }
    }
    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE int32_t GetLenRankInExpert(int32_t dstEpIdx, int32_t groupIdx) const
    {
        return ::Catlass::Epilogue::Block::detail::GetLenRankInExpert(params, tokenPerExpert, tokenPerExpertLayout,
                                                                      dstEpIdx, groupIdx);
    }

    CATLASS_DEVICE int32_t GetDstExpertOffset(int32_t dstEpIdx, int32_t groupIdx,
                                              AscendC::GlobalTensor<int32_t> const &preSumBeforeRank) const
    {
        return ::Catlass::Epilogue::Block::detail::GetDstExpertOffset(params, preSumBeforeRank, dstEpIdx, groupIdx);
    }

    CATLASS_DEVICE
    void LoadW4A8Tile(AscendC::GlobalTensor<ElementC> const &gmC, __gm__ float *gmWeightAux, GemmCoord &blockCoord,
                      GemmCoord &actualBlockShape, int32_t groupIdx, int32_t preSrcExpertSum, int32_t listLen,
                      AscendC::LocalTensor<ElementC> &ubCH, AscendC::LocalTensor<ElementC> &ubCL,
                      AscendC::LocalTensor<float> &ubweighAux)
    {
        int64_t gmCOffsetH =
            (static_cast<int64_t>(preSrcExpertSum) * params.n2 + blockCoord.m() * params.n2) + blockCoord.n();
        int64_t gmCOffsetL = gmCOffsetH + params.n2;
        auto gmTileCH = gmC[gmCOffsetH];
        auto gmTileCL = gmC[gmCOffsetL];
        AscendC::GlobalTensor<float> weightAux;
        AscendC::GlobalTensor<float> gmWeighAux;

        int32_t arrayGroupIdx = listLen == 1 ? 0 : groupIdx;
        weightAux.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            GetTensorAddr<float>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(gmWeightAux))));
        int64_t gmOffsetwA = blockCoord.n() + (listLen == 1 ? groupIdx * params.n2 : 0);
        gmWeighAux = weightAux[gmOffsetwA];

        const auto tokenRows = actualBlockShape.m() / MSD_ROWS_PER_TOKEN;
        LayoutC layoutGM{tokenRows, actualBlockShape.n(), params.n2 * MSD_ROWS_PER_TOKEN};
        LayoutC layoutUB{tokenRows, actualBlockShape.n(), n0};

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[ubListId]);
        copyGmToUbC(ubCH, gmTileCH, layoutUB, layoutGM);
        copyGmToUbC(ubCL, gmTileCL, layoutUB, layoutGM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbTileCMTE2VList[ubListId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbTileCMTE2VList[ubListId]);
        DataCopyExtParams copyParamsW{1, static_cast<uint32_t>(actualBlockShape.n() * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParamsW{false, 0, 0, 0};
        if constexpr (EnableBatched_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(this->eventUbAuxVMTE2List[ubListId]);
        }
        AscendC::DataCopyPad(ubweighAux, gmWeighAux, copyParamsW, padParamsW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbTileWMTE2VList[ubListId]);
    }

    CATLASS_DEVICE
    void ReconstructW4A8Tile(GemmCoord &actualBlockShape, uint32_t elements, AscendC::LocalTensor<ElementC> &ubCH,
                             AscendC::LocalTensor<ElementC> &ubCL, AscendC::LocalTensor<float> &ubFp32,
                             AscendC::LocalTensor<float> &ubFp32L, AscendC::LocalTensor<float> &ubweighAux)
    {
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (EnableBatched_) {
            AscendC::Cast(ubFp32, ubCH, AscendC::RoundMode::CAST_NONE, elements);
        } else {
            AscendC::Cast<float, ElementC, false>(ubFp32, ubCH, AscendC::RoundMode::CAST_NONE, -1, repeat,
                                                  {1, 1, 8, 4});
        }
        PipeBarrier<PIPE_V>();
        if constexpr (EnableBatched_) {
            AscendC::Cast(ubFp32L, ubCL, AscendC::RoundMode::CAST_NONE, elements);
        } else {
            AscendC::Cast<float, ElementC, false>(ubFp32L, ubCL, AscendC::RoundMode::CAST_NONE, -1, repeat,
                                                  {1, 1, 8, 4});
        }
        if constexpr (EnableBatched_) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[ubListId]);
        }
        PipeBarrier<PIPE_V>();
        const auto tokenRows = actualBlockShape.m() / MSD_ROWS_PER_TOKEN;
        ReconstructMsd(tokenRows, actualBlockShape.n());
        // Add W4A8 auxiliary matrix on UB
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbTileWMTE2VList[ubListId]);
        for (uint32_t i = 0; i < tokenRows; ++i) {
            AscendC::Add(ubFp32[i * n0], ubFp32[i * n0], ubweighAux, actualBlockShape.n());
        }
        if constexpr (EnableBatched_) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(this->eventUbAuxVMTE2List[ubListId]);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[ubListId]);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void ScaleAndCastW4A8Tile(AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale, GemmCoord &blockCoord,
                              GemmCoord &actualBlockShape, int32_t preSrcExpertSum, uint32_t elements,
                              AscendC::LocalTensor<float> &ubFp32, AscendC::LocalTensor<float> &scaleUb,
                              AscendC::LocalTensor<ElementD> &ubD)
    {
        const auto tokenRows = actualBlockShape.m() / MSD_ROWS_PER_TOKEN;
        int32_t gmScaleOffset = (preSrcExpertSum + blockCoord.m()) / MSD_ROWS_PER_TOKEN;
        layout::VectorLayout scaleLayout{tokenRows};
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);
        if (source_scale_offset[ubListId] != gmScaleOffset) {
            source_scale_offset[ubListId] = gmScaleOffset;
            copyScaleGmToUb(scaleUb, gmPerTokenScale[gmScaleOffset], scaleLayout, scaleLayout);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        const auto scaleRepeats = (actualBlockShape.n() + (SCALE_REPEAT_GROUP_ELEMENTS - 1)) /
                                  SCALE_REPEAT_GROUP_ELEMENTS * SCALE_REPEATS_PER_GROUP;
        for (int32_t row = 0; row < tokenRows; ++row) {
            float scale = scaleUb(row);
            Muls<float, false>(ubFp32[n0 * row], ubFp32[n0 * row], scale, -1, scaleRepeats, {1, 1, 8, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbTileDVMTE3List[ubListId]);
        if constexpr (EnableBatched_) {
            AscendC::Cast(ubD, ubFp32, AscendC::RoundMode::CAST_RINT, elements);
        } else {
            AscendC::Cast<ElementD, float, false>(ubD, ubFp32, AscendC::RoundMode::CAST_RINT, -1, repeat, {1, 1, 4, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbTileDMTE3VList[ubListId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventUbTileDMTE3VList[ubListId]);
    }

    CATLASS_DEVICE
    void CopyW4A8PeerTile(int32_t dstEpIdx, int32_t stData, int32_t preSrcExpertSum, GemmCoord &blockCoord,
                          AscendC::GlobalTensor<ElementD> &gmTileD, AscendC::LocalTensor<ElementD> &ubD,
                          int32_t tileOffset, LayoutC &layoutGM2, LayoutC &layoutUB2)
    {
        if constexpr (IS_A2) {
            bool isCrossServer = (dstEpIdx / SERVER_RANK_SIZE_A2) != (params.rank / SERVER_RANK_SIZE_A2);
            if (isCrossServer) {
                AscendC::GlobalTensor<ElementD> gmLocalWindowsOut;
                gmLocalWindowsOut.SetGlobalBuffer(
                    reinterpret_cast<__gm__ ElementD *>(params.shmem.windowsOutAddr() + params.offsetWinOutD));
                MatrixCoord srcOffset{(uint32_t)(stData + preSrcExpertSum / MSD_ROWS_PER_TOKEN), blockCoord.n()};
                int64_t gmSrcOffset = params.layoutC.GetOffset(srcOffset);
                auto gmTileLocal = gmLocalWindowsOut[gmSrcOffset];
                copyUbToGmD(gmTileLocal, ubD[tileOffset * n0], layoutGM2, layoutUB2);
            } else {
                copyUbToGmD(gmTileD, ubD[tileOffset * n0], layoutGM2, layoutUB2);
            }
        } else {
            copyUbToGmD(gmTileD, ubD[tileOffset * n0], layoutGM2, layoutUB2);
        }
    }

    CATLASS_DEVICE
    void WriteW4A8PeerTiles(GemmCoord &blockCoord, GemmCoord &actualBlockShape, int32_t groupIdx,
                            int32_t preSrcExpertSum, AscendC::GlobalTensor<int32_t> &preSumBeforeRank,
                            AscendC::LocalTensor<ElementD> &ubD)
    {
        int32_t lenTile = actualBlockShape.m() / MSD_ROWS_PER_TOKEN;
        int32_t stTile = blockCoord.m() / MSD_ROWS_PER_TOKEN;
        int32_t edTile = stTile + lenTile;
        int32_t preSumRankInExpert = 0;
        int32_t tileOffset = 0;

        for (int32_t dstEpIdx = 0; dstEpIdx < params.EP; dstEpIdx++) {
            int32_t lenRankInExpert = GetLenRankInExpert(dstEpIdx, groupIdx);
            int32_t dstExpertOffset = GetDstExpertOffset(dstEpIdx, groupIdx, preSumBeforeRank);
            auto routeRange =
                ::Catlass::Epilogue::Block::detail::GetRouteRange(lenRankInExpert, stTile, edTile, preSumRankInExpert);
            if (routeRange.action == ::Catlass::Epilogue::Block::detail::RouteAction::STOP) {
                break;
            }
            if (routeRange.action == ::Catlass::Epilogue::Block::detail::RouteAction::SKIP) {
                continue;
            }
            int32_t stData = routeRange.stData;
            uint32_t lenData = routeRange.lenData;
            uint32_t dstOffsetInExpert = routeRange.dstOffsetInExpert;
            AscendC::GlobalTensor<ElementD> gmRemotePeer;
            __gm__ void *dstPeermemPtr = params.shmem(params.offsetD, dstEpIdx);
            gmRemotePeer.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD *>(dstPeermemPtr));
            MatrixCoord dstOffset{dstOffsetInExpert + dstExpertOffset, blockCoord.n()};
            int64_t gmDstOffset = params.layoutC.GetOffset(dstOffset);
            auto gmTileD = gmRemotePeer[gmDstOffset];
            LayoutC layoutGM2{lenData, actualBlockShape.n(), params.n2};
            LayoutC layoutUB2{lenData, actualBlockShape.n(), n0};
            CopyW4A8PeerTile(dstEpIdx, stData, preSrcExpertSum, blockCoord, gmTileD, ubD, tileOffset, layoutGM2,
                             layoutUB2);
            tileOffset += lenData;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbTileDVMTE3List[ubListId]);
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementC> const &gmC,
                    AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale, __gm__ float *gmWeightAux,
                    GemmCoord &blockCoord, GemmCoord &actualBlockShape, int32_t groupIdx, int32_t preSrcExpertSum,
                    AscendC::GlobalTensor<int32_t> preSumBeforeRank, int32_t listLen)
    {
        auto &ubCH = ubCHList[ubListId];
        auto &ubCL = ubCLList[ubListId];
        auto &ubD = ubDList[ubListId];
        auto &scaleUb = scaleUbList[ubListId];
        auto &ubweighAux = ubweighAuxList[ubListId];
        auto &ubFp32 = GetFp32Buffer();
        auto &ubFp32L = GetFp32LowBuffer();
        const uint32_t elements = actualBlockShape.m() / MSD_ROWS_PER_TOKEN * n0;
        LoadW4A8Tile(gmC, gmWeightAux, blockCoord, actualBlockShape, groupIdx, preSrcExpertSum, listLen, ubCH, ubCL,
                     ubweighAux);
        ReconstructW4A8Tile(actualBlockShape, elements, ubCH, ubCL, ubFp32, ubFp32L, ubweighAux);
        ScaleAndCastW4A8Tile(gmPerTokenScale, blockCoord, actualBlockShape, preSrcExpertSum, elements, ubFp32, scaleUb,
                             ubD);
        WriteW4A8PeerTiles(blockCoord, actualBlockShape, groupIdx, preSrcExpertSum, preSumBeforeRank, ubD);
        ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
    }

    // Dense shared-expert GMM2 epilogue. It reconstructs the two MSD rows,
    // adds the selected shared bias, applies the per-token activation scale and
    // publishes a local BF16 result instead of dispatching to peer memory.
    CATLASS_DEVICE
    void ScaleAndStoreSharedExpertTile(AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale,
                                       AscendC::GlobalTensor<ElementD> const &gmD, uint32_t rowStart, uint32_t colStart,
                                       uint32_t actualM, uint32_t actualN, uint32_t blockN,
                                       AscendC::LocalTensor<float> &ubFp32, AscendC::LocalTensor<float> &scaleUb,
                                       AscendC::LocalTensor<ElementD> &ubD)
    {
        layout::VectorLayout scaleLayout{actualM};
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);
        copyScaleGmToUb(scaleUb, gmPerTokenScale[rowStart], scaleLayout, scaleLayout);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        const auto scaleRepeats =
            (actualN + (SCALE_REPEAT_GROUP_ELEMENTS - 1)) / SCALE_REPEAT_GROUP_ELEMENTS * SCALE_REPEATS_PER_GROUP;
        for (uint32_t row = 0U; row < actualM; ++row) {
            const float scale = scaleUb(row);
            AscendC::Muls<float, false>(ubFp32[n0 * row], ubFp32[n0 * row], scale, -1, scaleRepeats, {1, 1, 8, 8});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbTileDVMTE3List[ubListId]);
        AscendC::Cast<ElementD, float, false>(ubD, ubFp32, AscendC::RoundMode::CAST_RINT, -1, repeat, {1, 1, 4, 8});
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbTileDMTE3VList[ubListId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventUbTileDMTE3VList[ubListId]);
        LayoutD layoutDGM{actualM, actualN, blockN};
        LayoutD layoutDUB{actualM, actualN, static_cast<uint32_t>(n0)};
        copyUbToGmD(gmD[static_cast<uint64_t>(rowStart) * blockN + colStart], ubD, layoutDGM, layoutDUB);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbTileDVMTE3List[ubListId]);
    }

    CATLASS_DEVICE
    void WriteSharedExpertTile(AscendC::GlobalTensor<ElementC> const &gmC,
                               AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale,
                               AscendC::GlobalTensor<float> const &weightAux,
                               AscendC::GlobalTensor<ElementD> const &gmD, uint32_t rowStart, uint32_t colStart,
                               uint32_t actualM, uint32_t actualN, uint32_t blockN)
    {
        auto &ubCH = ubCHList[ubListId];
        auto &ubCL = ubCLList[ubListId];
        auto &ubD = ubDList[ubListId];
        auto &scaleUb = scaleUbList[ubListId];
        auto &ubweighAux = ubweighAuxList[ubListId];
        auto &ubFp32 = GetFp32Buffer();
        auto &ubFp32L = GetFp32LowBuffer();
        auto gmTileCH = gmC[(static_cast<uint64_t>(rowStart) * MSD_ROWS_PER_TOKEN) * blockN + colStart];
        auto gmTileCL = gmTileCH[blockN];

        LayoutC layoutGM{actualM, actualN, blockN * MSD_ROWS_PER_TOKEN};
        LayoutC layoutUB{actualM, actualN, static_cast<uint32_t>(n0)};
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[ubListId]);
        copyGmToUbC(ubCH, gmTileCH, layoutUB, layoutGM);
        copyGmToUbC(ubCL, gmTileCL, layoutUB, layoutGM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbTileCMTE2VList[ubListId]);

        DataCopyExtParams copyParamsW{1, static_cast<uint32_t>(actualN * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParamsW{false, 0, 0, 0};
        AscendC::DataCopyPad(ubweighAux, weightAux[colStart], copyParamsW, padParamsW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbTileWMTE2VList[ubListId]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbTileCMTE2VList[ubListId]);
        AscendC::Cast<float, ElementC, false>(ubFp32, ubCH, AscendC::RoundMode::CAST_NONE, -1, repeat, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast<float, ElementC, false>(ubFp32L, ubCL, AscendC::RoundMode::CAST_NONE, -1, repeat, {1, 1, 8, 4});
        AscendC::PipeBarrier<PIPE_V>();
        ReconstructMsd(actualM, actualN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbTileWMTE2VList[ubListId]);
        for (uint32_t row = 0U; row < actualM; ++row) {
            AscendC::Add(ubFp32[row * n0], ubFp32[row * n0], ubweighAux, actualN);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbTileCVMTE2List[ubListId]);
        // The scale load only synchronizes MTE2 with scalar reads; drain
        // the bias adds before the in-place vector multiply below.
        AscendC::PipeBarrier<PIPE_V>();

        ScaleAndStoreSharedExpertTile(gmPerTokenScale, gmD, rowStart, colStart, actualM, actualN, blockN, ubFp32,
                                      scaleUb, ubD);
        ubListId = (ubListId + 1U < UB_STAGES) ? ubListId + 1U : 0U;
    }

    CATLASS_DEVICE
    void SharedExpert(AscendC::GlobalTensor<ElementC> const &gmC,
                      AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale,
                      AscendC::GlobalTensor<float> const &weightAux, AscendC::GlobalTensor<ElementD> const &gmD,
                      uint32_t blockM, uint32_t blockN, uint32_t epilogueCoreNum)
    {
        static_assert(!EnableBatched_, "Shared output uses the dense epilogue, independently of routed batching");
        InitFlag();
        constexpr uint32_t ROW_TILE = 32U;
        const uint32_t rowTiles = (blockM + ROW_TILE - 1U) / ROW_TILE;
        const uint32_t colTiles = (blockN + static_cast<uint32_t>(n0) - 1U) / static_cast<uint32_t>(n0);
        const uint32_t taskCount = rowTiles * colTiles;
        const uint32_t coreIdx = get_block_idx() + get_subblockid() * get_block_num();

        for (uint32_t taskIdx = coreIdx; taskIdx < taskCount; taskIdx += epilogueCoreNum) {
            const uint32_t rowTileIdx = taskIdx / colTiles;
            const uint32_t colTileIdx = taskIdx % colTiles;
            const uint32_t rowStart = rowTileIdx * ROW_TILE;
            const uint32_t colStart = colTileIdx * static_cast<uint32_t>(n0);
            const uint32_t actualM = min(ROW_TILE, blockM - rowStart);
            const uint32_t actualN = min(static_cast<uint32_t>(n0), blockN - colStart);

            WriteSharedExpertTile(gmC, gmPerTokenScale, weightAux, gmD, rowStart, colStart, actualM, actualN, blockN);
        }
        Finalize();
    }

private:
    // Round the scale width in pairs of 64-element FP32 vector repeats.
    static constexpr int32_t SCALE_REPEAT_GROUP_ELEMENTS = 128;
    static constexpr int32_t SCALE_REPEATS_PER_GROUP = 2;

    CATLASS_DEVICE
    void ReconstructMsd(uint32_t rows, uint32_t columns)
    {
        auto &ubFp32 = GetFp32Buffer();
        auto &ubFp32L = GetFp32LowBuffer();
        if (columns == static_cast<uint32_t>(n0)) {
            AscendC::Muls(ubFp32, ubFp32, 16.0F, rows * columns);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubFp32, ubFp32, ubFp32L, rows * columns);
        } else {
            // UB rows retain n0 stride even when the last tile has fewer columns.
            for (uint32_t row = 0U; row < rows; ++row) {
                const uint32_t offset = row * n0;
                AscendC::Muls(ubFp32[offset], ubFp32[offset], 16.0F, columns);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubFp32[offset], ubFp32[offset], ubFp32L[offset], columns);
            }
        }
    }

    CATLASS_DEVICE AscendC::LocalTensor<float> &GetFp32Buffer()
    {
        if constexpr (EnableBatched_) {
            return this->ubFp32List[ubListId];
        } else {
            return this->ubFp32;
        }
    }
    CATLASS_DEVICE AscendC::LocalTensor<float> &GetFp32LowBuffer()
    {
        if constexpr (EnableBatched_) {
            return this->ubFp32LList[ubListId];
        } else {
            return this->ubFp32L;
        }
    }
    Params params;
    AscendC::LocalTensor<ElementC> ubCHList[UB_STAGES];
    AscendC::LocalTensor<ElementC> ubCLList[UB_STAGES];
    AscendC::LocalTensor<float> ubweighAuxList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];
    static constexpr uint32_t FP32_STAGE_CAPACITY = 16 * 256;
    AscendC::LocalTensor<float> scaleUbList[UB_STAGES];

    int32_t max_len = 32 * 256;
    int32_t n0;
    bool is_ping = false;

    int32_t repeat = 128;

    int32_t eventUbTileCVMTE2List[UB_STAGES];
    int32_t eventUbTileCMTE2VList[UB_STAGES];
    int32_t eventUbTileWMTE2VList[UB_STAGES];
    int32_t eventUbTileDVMTE3List[UB_STAGES];
    int32_t eventUbTileDMTE3VList[UB_STAGES];
    int32_t eventUbScaleVMTE2List[UB_STAGES];
    int32_t source_scale_offset[UB_STAGES];

    uint32_t ubListId{0};

    CopyGmToUbC copyGmToUbC;
    CopyUbToGmD copyUbToGmD;
    CopyUbToGmGMM2 copyUbToGmGMM2;
    CopyGMToUBW copyGMToUBW;

    CopyScaleGmToUb copyScaleGmToUb;
    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    Layout3D tokenPerExpertLayout;

    int32_t rankIdx;
};
}  // namespace Catlass::Epilogue::Block
#endif
