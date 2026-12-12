/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_KERNEL_A2_HPP
#define MEGA_MOE_KERNEL_A2_HPP
#include <limits>
#include "kernel_operator.h"
// A2 跨 server：flag 等待按经过时间限界，需要 GetSystemCycle()
#include "basic_api/kernel_operator_sys_var_intf.h"

#include "utils/copy_l0c_to_gm_custom.hpp"

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"

#include "utils/block_mmad_preload_async_fixpipe_quant.hpp"
#include "utils/copy_gm_to_l1_custom.hpp"
#include "utils/block_epilogue_pertoken_swiglu.hpp"
#include "utils/block_epilogue_pertoken_v2.hpp"
#include "utils/hccl_shmem.hpp"
#include "utils/routing_count_utils.hpp"
#include "a2_a3_copy_helpers.hpp"
#include "a2_routing_helpers.hpp"
#include "utils/const_args.hpp"
#include "utils/block_epilogue_pertoken_swiglu.hpp"
#include "utils/block_epilogue_w4a8post_pertoken_swiglu.hpp"
#include "utils/block_epilogue_w4a8post_pertoken_v2.hpp"
#include "mega_moe_tiling_a2a3.h"
#include "utils/layout3d.hpp"

#include "moe_permute_prologue/moe_permute_prologue.hpp"
#include "unpermute/mc2_mega_moe_moe_token_unpermute.h"
#include "utils/get_tensor_addr.hpp"
#include "mega_moe_exception_dump_policy.h"

namespace Catlass::Gemm::Kernel {

using namespace AscendC;
using namespace Mc2Tiling;

// A2 device kernel shared by the A16W16 (bf16/fp16) and A8W8-INT / A8W4-INT (int8 / w4a8) paths.
// All dtype and platform selection is compile-time via the trailing bool template parameters; the
// differing regions are guarded by if constexpr so each instantiation emits only its own code.
template <class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_,
          class BlockEpilogue2_, bool IsInt8_, bool IsW4A8_ = false, bool BatchedDispatch = false>
class MegaMoeKernelA2
{
public:
    static constexpr bool IS_INT8 = IsInt8_;
    static constexpr uint32_t DISPATCH_BATCH_ROWS = 8;
    static constexpr uint32_t DISPATCH_PEER_WORKERS = MegaMoeConfig::A2_DISPATCH_PEER_WORKERS;
    static constexpr uint32_t SCALE_BATCH_ROWS = 32;
    static constexpr uint32_t DISPATCH_EXPERT_BATCH = 8;
    static constexpr uint32_t RECV_PEER_WORKERS = 4;
    static constexpr uint32_t LARGE_PERMUTE_CHUNK = 8192;
    static constexpr bool COMPACT_DISPATCH_ROWS = true;
    static constexpr bool IS_W4A8 = IsW4A8_;
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using ElementScale = uint64_t;
    using LayoutScale = typename layout::VectorLayout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = typename layout::VectorLayout;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue1 = BlockEpilogue1_;
    using BlockEpilogue2 = BlockEpilogue2_;
    using ElementD1 = typename BlockEpilogue1::ElementD;
    using LayoutD1 = typename BlockEpilogue1::LayoutD;
    using ElementTopkWeights = DTYPE_TOPK_WEIGHTS;
    using ElementD2 = typename BlockEpilogue2::ElementD;
    using LayoutD2 = typename BlockEpilogue2::LayoutD;
    using ElementABefore = std::conditional_t<IsInt8_, int8_t, ElementA>;

    static constexpr int32_t UB_MOVE_NUM = 16 * 1024;

    struct Params {
        uint32_t dispatchExpertBatch{DISPATCH_EXPERT_BATCH};
        bool decodeFastPath{false};
        GemmCoord problemShape;
        __gm__ ElementABefore *ptrA;
        LayoutA layoutA;
        LayoutA layoutA2;
        __gm__ ElementB *ptrB1;
        LayoutB layoutB1;
        __gm__ float *ptrBias1;
        __gm__ ElementB *ptrB2;
        LayoutB layoutB2;
        __gm__ float *ptrBias2;
        __gm__ ElementScale *ptrScale1;
        LayoutScale layoutScale1;
        __gm__ ElementScale *ptrScale2;
        LayoutScale layoutScale2;
        __gm__ ElementD2 *ptrOutput;
        LayoutD1 layoutD1;
        LayoutD2 layoutD2;
        GM_ADDR ptrWorkspace;
        GM_ADDR ptrExpertTokenNums;
        int32_t EP;
        int32_t listLen;
        int32_t expertPerRank;
        uint64_t maxOutputSize;
        // for reuse workspace, gmm1 out preRow Stride use max(n,k)
        uint32_t gmmOutPreRowStride;
        GM_ADDR expertIdx;
        GM_ADDR moeInitRoutingQuantV2Scale;
        GM_ADDR moeInitRoutingQuantV2Offset;
        GM_ADDR expandedX;
        GM_ADDR expandedRowIdx;
        GM_ADDR expertTokensCountOrCumsum;
        GM_ADDR expertTokensBeforeCapacity;
        GM_ADDR dynamicQuantScale;
        GM_ADDR probs;
        GM_ADDR ptrXActiveMask;
        GM_ADDR ptrScales;
        int64_t topK;
        uint32_t epilogueCoreNum;
        uint32_t epilogueGranularity{0};
        float swigluLimit;
        uint32_t activationCode{0};
        float activationParams1{Epilogue::SwigluOaiActivation::DEFAULT_ALPHA};
        float activationParams2{Epilogue::SituActivation::DEFAULT_BETA};
        GM_ADDR contextGM{nullptr};
        GM_ADDR tilingGM{nullptr};

        CATLASS_HOST_DEVICE Params() {}

        CATLASS_HOST_DEVICE
        Params(GemmCoord problemShape_, uint32_t EP_, uint32_t listLen_, uint32_t expertPerRank_,
               uint64_t maxOutputSize_, int64_t topK_, uint32_t epilogueCoreNum_, GM_ADDR contextGM_, GM_ADDR ptrA_,
               LayoutA layoutA_, LayoutA layoutA2_, GM_ADDR ptrB1_, LayoutB layoutB1_, GM_ADDR ptrBias1_,
               GM_ADDR ptrB2_, LayoutB layoutB2_, GM_ADDR ptrBias2_, GM_ADDR ptrScale1_, LayoutScale layoutScale1_,
               GM_ADDR ptrScale2_, LayoutScale layoutScale2_, GM_ADDR ptrOutput_, LayoutD1 layoutD1_,
               LayoutD2 layoutD2_, GM_ADDR expertIdx_, GM_ADDR moeInitRoutingQuantV2Scale_,
               GM_ADDR moeInitRoutingQuantV2Offset_, GM_ADDR expertTokensBeforeCapacity_, GM_ADDR probs_,
               GM_ADDR ptrWorkspace_, GM_ADDR gmExpertTokenNums_, GM_ADDR ptrXActiveMask_, GM_ADDR ptrScales_,
               uint32_t epilogueGranularity_ = 0, float swigluLimit_ = std::numeric_limits<float>::infinity(),
               uint32_t activationCode_ = 0, float activationParams1_ = Epilogue::SwigluOaiActivation::DEFAULT_ALPHA,
               float activationParams2_ = Epilogue::SituActivation::DEFAULT_BETA, GM_ADDR tilingGM_ = nullptr)
            : problemShape(problemShape_),
              EP(EP_),
              listLen(listLen_),
              expertPerRank(expertPerRank_),
              maxOutputSize(maxOutputSize_),
              topK(topK_),
              epilogueCoreNum(epilogueCoreNum_),
              epilogueGranularity(epilogueGranularity_),
              swigluLimit(swigluLimit_),
              activationCode(activationCode_),
              activationParams1(activationParams1_),
              activationParams2(activationParams2_),
              contextGM(contextGM_),
              tilingGM(tilingGM_),
              ptrA(reinterpret_cast<__gm__ ElementABefore *>(ptrA_)),
              layoutA(layoutA_),
              layoutA2(layoutA2_),
              ptrB1(reinterpret_cast<__gm__ ElementB *>(ptrB1_)),
              layoutB1(layoutB1_),
              ptrBias1(reinterpret_cast<__gm__ float *>(ptrBias1_)),
              ptrB2(reinterpret_cast<__gm__ ElementB *>(ptrB2_)),
              layoutB2(layoutB2_),
              ptrBias2(reinterpret_cast<__gm__ float *>(ptrBias2_)),
              ptrScale1(reinterpret_cast<__gm__ ElementScale *>(ptrScale1_)),
              layoutScale1(layoutScale1_),
              ptrScale2(reinterpret_cast<__gm__ ElementScale *>(ptrScale2_)),
              layoutScale2(layoutScale2_),
              ptrOutput(reinterpret_cast<__gm__ ElementD2 *>(ptrOutput_)),
              layoutD1(layoutD1_),
              layoutD2(layoutD2_),
              expertIdx(expertIdx_),
              moeInitRoutingQuantV2Scale(moeInitRoutingQuantV2Scale_),
              moeInitRoutingQuantV2Offset(moeInitRoutingQuantV2Offset_),
              expertTokensBeforeCapacity(expertTokensBeforeCapacity_),
              probs(probs_),
              ptrXActiveMask(ptrXActiveMask_),
              ptrScales(ptrScales_),
              ptrWorkspace(ptrWorkspace_),
              ptrExpertTokenNums(gmExpertTokenNums_)
        {
            gmmOutPreRowStride = problemShape.n() > problemShape.k() ? problemShape.n() : problemShape.k();
        }
    };

    // Batched dispatch preserves the arithmetic and row layout for each weight dtype.
    CATLASS_DEVICE static int64_t PermuteChunk(Params const &params)
    {
        return MegaMoeConfig::GetPermuteChunk(BatchedDispatch);
    }

    CATLASS_DEVICE static uint32_t RoutingPadding(Params const &params)
    {
        return COMPACT_DISPATCH_ROWS && BatchedDispatch ? BYTE_PER_BLK : ALIGN_512;
    }

    CATLASS_DEVICE void DispatchExpertGroups(Params const &params, int32_t rank, uint16_t &syncgmm1Idx,
                                             uint32_t &dequantSum1, uint32_t &dequantSum2)
    {
        if constexpr (!BatchedDispatch) {
            uint32_t prevGroupSum1Arr[MAX_RANK_PER_CORE] = {0};
            uint32_t prevGroupSum2 = 0;
            for (int32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
                // rank 本轮专家组接收的 token 总数（所有 source rank 之和）
                uint32_t currentRankM =
                    static_cast<uint32_t>(cumsumMM(tokenPerExpertLayout(params.EP - 1, rank, groupIdx)));

                SendExpertTokens(params, rank, groupIdx, prevGroupSum1Arr);
                if constexpr (IS_INT8) {
                    AscendC::SyncAll<true>();  // 等待所有 core 发送完成
                }

                RecvExpertTokens(params, rank, groupIdx, prevGroupSum2);
                AscendC::SyncAll<true>();  // 等待所有 core 接收完成，后续 GEMM 可用

                // 更新下一轮 groupIdx 的基准偏移
                prevGroupSum2 += currentRankM;  // rank 累计收到的 token 数

                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                syncgmm1Idx++;

                // Token 计数（用于 epilogue SwiGLU 输入范围）
                AccumulateSplitDequantRows(currentRankM, groupIdx, params.epilogueGranularity, params.maxOutputSize,
                                           dequantSum1, dequantSum2);
            }
        } else {
            const int32_t dispatchGroups = params.dispatchExpertBatch;
            for (int32_t firstGroup = 0; firstGroup < params.expertPerRank; firstGroup += dispatchGroups) {
                const int32_t groups = min(dispatchGroups, static_cast<int32_t>(params.expertPerRank) - firstGroup);
                const bool batchHasRows = !UseDecodeFastPath<BatchedDispatch>(params) ||
                                          Detail::HasDispatchBatchRows(params, firstGroup, groups, ubTpeSendCache,
                                                                       ubTpeRecvCache, expertPerRankAligned);
                if (batchHasRows) {
                    SendExpertBatch(params, firstGroup, groups);
                    AscendC::SyncAll<true>();
                    PublishExpertBatch(params, rank, firstGroup, groups);
                    RecvExpertBatch(params, firstGroup, groups);
                }
                for (int32_t offset = 0; offset < groups; ++offset) {
                    const int32_t groupIdx = firstGroup + offset;
                    const uint32_t currentRankM =
                        static_cast<uint32_t>(cumsumMM(tokenPerExpertLayout(params.EP - 1, rank, groupIdx)));
                    AccumulateSplitDequantRows(currentRankM, groupIdx, params.epilogueGranularity, params.maxOutputSize,
                                               dequantSum1, dequantSum2);
                }
                if (batchHasRows) {
                    AscendC::SyncAll<true>();
                }
                // Decode consumes one event per batch, including empty batches.
                const int32_t notifications = UseDecodeFastPath<BatchedDispatch>(params) ? 1 : groups;
                for (int32_t offset = 0; offset < notifications; ++offset) {
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                    syncgmm1Idx++;
                }
            }
        }
    }

    CATLASS_DEVICE
    MegaMoeKernelA2(Params const &params)
    {
        if ASCEND_IS_AIC {
            coreIdx = AscendC::GetBlockIdx();
            coreNum = AscendC::GetBlockNum();
        }

        if ASCEND_IS_AIV {
            coreIdx = get_block_idx() + get_subblockid() * get_block_num();
            coreNum = get_block_num() * get_subblockdim();
        }
        initBuffer(params);
    }

    CATLASS_DEVICE
    ~MegaMoeKernelA2() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        const int64_t bs = params.problemShape.m();
        const int64_t permuteChunk = PermuteChunk(params);
        const int64_t numChunks = (bs + permuteChunk - 1) / permuteChunk;
        for (int64_t chunkIdx = 0; chunkIdx < numChunks; ++chunkIdx) {
            // cumsumMM 每 chunk 指向独立缓冲区（不复用，规避跨 chunk cache 陈旧读）；
            // syncgmm / C2V / V2C 握手按 chunk 归零复用（与 AIV 每 chunk 的 set 序列严格配对）
            cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                workspaceInfo.ptrcumsumMM +
                chunkIdx * static_cast<int64_t>(paddedExpertNumAligned) * params.EP * sizeof(int32_t)));
            GMM1(params);
            AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
            GMM2(params);
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        DispatchAndCombine(params);
    }

private:
    CATLASS_DEVICE int32_t RuntimeRank(Params const &params) const
    {
        (void)params;
        return shmem.Rank();
    }

    CATLASS_DEVICE
    void InitRouteCache(Params const &params)
    {
        if ASCEND_IS_AIV {
            // 路由表 UB 缓存：dispatch/combine/epilogue 读取 tokenPerExpert / preSumBeforeRank
            // 一律经本核 UB 副本（MTE 搬入），避免 AIV 直接标量读 GM。
            // winIn TPE / preSum 缓冲跨 chunk 复用，标量读 D-Cache 陈旧风险由此规避。
            // 布局：UB 顶部往下依次 4 份 EP*expertPerRank（[TPE 发送视图][TPE 接收视图]
            // [preSumDispatch][preSumCombine]），低地址区为既有临时缓冲区（SendTokensV3 / epilogue /
            // CombineV2 rdma），互不踩踏；每 chunk 在 allgather + cumsum 完成后由 CacheRouteTablesToUb 刷新。
            routeCacheNum = params.EP * params.expertPerRank;
            expertPerRankAligned = AlignUp(params.expertPerRank, 8);
            uint32_t routeCacheBytes = AlignUp(routeCacheNum * sizeof(int32_t), BYTE_PER_BLK);
            uint32_t tpeCacheBytes = AlignUp(params.EP * expertPerRankAligned * sizeof(int32_t), BYTE_PER_BLK);
            const uint32_t batchOffsetBytes = BatchedDispatch ? 2 * routeCacheBytes : 0;
            uint32_t routeCacheUbOffset = ArchTag::UB_SIZE - 3 * routeCacheBytes - tpeCacheBytes - batchOffsetBytes;
            ubTpeSendCache = resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset);
            ubTpeSendCache.SetSize(routeCacheNum);
            ubTpeRecvCache = resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset + routeCacheBytes);
            ubPreSumDispatchCache =
                resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset + routeCacheBytes + tpeCacheBytes);
            ubPreSumDispatchCache.SetSize(routeCacheNum);
            ubPreSumCombineCache = resource.ubBuf.template GetBufferByByte<int32_t>(
                routeCacheUbOffset + 2 * routeCacheBytes + tpeCacheBytes);
            ubPreSumCombineCache.SetSize(routeCacheNum);
            if constexpr (BatchedDispatch) {
                ubBatchSendBase = resource.ubBuf.template GetBufferByByte<int32_t>(ArchTag::UB_SIZE - batchOffsetBytes);
                ubBatchRecvBase = resource.ubBuf.template GetBufferByByte<int32_t>(ArchTag::UB_SIZE - routeCacheBytes);
            }
        }
    }

    CATLASS_DEVICE void initBuffer(Params const &params)
    {
        auto tmpContext = reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext *>(params.contextGM);
        shmem.initShmem(tmpContext);
        if ASCEND_IS_AIV {
            GM_ADDR dumpBase = shmem();
            exceptionDump_.Init(dumpBase, params.tilingGM);
        }
        qp_info_ = reinterpret_cast<__gm__ HcclAiRMAInfo *>(
            reinterpret_cast<__gm__ HcclA2CombineOpParam *>(shmem.WinContext_)->aiRMAInfo);
        const int32_t rank = RuntimeRank(params);
        serverId_ = static_cast<int32_t>(rank / SERVER_RANK_SIZE_A2);
        workspaceInfo = WorkspaceInfo(params);
        peermemInfo = PeermemInfo(params, shmem);

        cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrcumsumMM));
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(shmem() + peermemInfo.offsetA));
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC));
        gmPermutedToken.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedToken));
        gmC2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC2));
        // per-token scale 的 GM 视图仅 int8 使用；bf16/fp16 的 peermem/workspace 布局里没有该区
        if constexpr (IS_INT8) {
            gmPerTokenScale1.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementPerTokenScale *>(shmem() + peermemInfo.offsetPeerPerTokenScale));
            gmPerTokenScale2.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale2));
        }
        tokenPerExpert.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(shmem() + peermemInfo.offsetPeerTokenPerExpert));
        paddedExpertNumAligned = AlignUp(params.EP * params.expertPerRank + 1, ALIGN_128);
        tokenPerExpertLayout = Layout3D(paddedExpertNumAligned, params.expertPerRank);
        preSumBeforeRankForDispatch.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrSumBeforeRankForDispatch));
        preSumBeforeRankForCombine.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrSumBeforeRankForCombine));

        InitRouteCache(params);
    }

    template <typename T>
    CATLASS_DEVICE void CopyGMToGM(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src, int32_t elemNum,
                                   int32_t ubMoveNum)
    {
        Detail::CopyGMToGMShared<ArchTag>(resource, dst, src, elemNum, ubMoveNum);
    }

    template <typename T, typename CopyIn, typename CopyOut>
    CATLASS_DEVICE void SendSelfTokensBatched(AscendC::GlobalTensor<T> &dst, AscendC::GlobalTensor<T> &src,
                                              int32_t rows, uint32_t stride, AscendC::LocalTensor<T> &buffer,
                                              CopyIn &copy_in, CopyOut &copyOut, uint32_t hidden, int32_t rowStart)
    {
        AscendC::GlobalTensor<ElementPerTokenScale> scaleOut;
        scaleOut.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(shmem() + peermemInfo.offsetPeerPerTokenScale));
        auto compactScale = resource.ubBuf.template GetBufferByByte<float>(DISPATCH_BATCH_ROWS * stride * sizeof(T));
        auto packedFloat = buffer.template ReinterpretCast<float>();
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        for (int32_t first = 0; first < rows; first += DISPATCH_BATCH_ROWS) {
            const uint32_t count = min(static_cast<uint32_t>(rows - first), DISPATCH_BATCH_ROWS);
            const auto offset = static_cast<int64_t>(first) * stride;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            copy_in(buffer, src[offset], layout::RowMajor{count, stride}, layout::RowMajor{count, stride});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            copyOut(dst[offset], buffer, layout::RowMajor{count, hidden, stride},
                    layout::RowMajor{count, hidden, stride});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t row = 0; row < count; ++row) {
                compactScale.SetValue(row, packedFloat.GetValue((row * stride + hidden) * sizeof(T) / sizeof(float)));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(scaleOut[rowStart + first], compactScale,
                                 {1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    template <typename T, typename CopyIn, typename CopyOut>
    CATLASS_DEVICE void SendSelfTokens(AscendC::GlobalTensor<T> &dst, AscendC::GlobalTensor<T> &src, int32_t rows,
                                       uint32_t copyInNum, AscendC::LocalTensor<T> &bufT, CopyIn &copyGmToUb,
                                       CopyOut &copyUbToGm, uint32_t hiddenSize, int32_t rowStart,
                                       AscendC::LocalTensor<float> &bufScale)
    {
        if constexpr (IS_INT8) {
            if constexpr (BatchedDispatch) {
                SendSelfTokensBatched(dst, src, rows, copyInNum, bufT, copyGmToUb, copyUbToGm, hiddenSize, rowStart);
                return;
            }
        }
        if constexpr (!IS_INT8) {
            if constexpr (BatchedDispatch) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                for (int32_t first = 0; first < rows; first += DISPATCH_BATCH_ROWS) {
                    const uint32_t count = min(static_cast<uint32_t>(rows - first), DISPATCH_BATCH_ROWS);
                    const int64_t offset = static_cast<int64_t>(first) * copyInNum;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    copyGmToUb(bufT, src[offset], layout::RowMajor{count, copyInNum},
                               layout::RowMajor{count, copyInNum});
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    copyUbToGm(dst[offset], bufT, layout::RowMajor{count, copyInNum},
                               layout::RowMajor{count, copyInNum});
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                return;
            }
        }
        AscendC::GlobalTensor<ElementPerTokenScale> gmScale;
        if constexpr (IS_INT8) {
            gmScale.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementPerTokenScale *>(shmem() + peermemInfo.offsetPeerPerTokenScale));
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        for (int32_t i = 0; i < rows; ++i) {
            auto offset = i * copyInNum;
            // windowsOut → UB (MTE2)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            copyGmToUb(bufT, src[offset], layout::RowMajor{1, copyInNum}, layout::RowMajor{1, copyInNum});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            // UB → 本地 peer mem（只写 hiddenSize 有效数据）
            copyUbToGm(dst[offset], bufT, layout::RowMajor{1, hiddenSize}, layout::RowMajor{1, hiddenSize});
            // scale 分离写入独立 gmScale 区（仅 int8 行尾携带）
            if constexpr (IS_INT8) {
                AscendC::DataCopyPad(gmScale[rowStart + i], bufScale, {1, 4, 0, 0, 0});
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    template <typename T, typename CopyIn, typename CopyOut>
    CATLASS_DEVICE void SendSameServerTokens(AscendC::GlobalTensor<T> &dst, AscendC::GlobalTensor<T> &src, int32_t rows,
                                             uint32_t copyInNum, AscendC::LocalTensor<T> &bufT, CopyIn &copyGmToUb,
                                             CopyOut &copyUbToGm, int32_t rank, int32_t dstEpIdx, int32_t groupIdx,
                                             Params const &params, bool publishFlag = true)
    {
        Detail::CopyDispatchRows<BatchedDispatch ? DISPATCH_BATCH_ROWS : 1>(dst, src, bufT, rows, copyInNum, copyGmToUb,
                                                                            copyUbToGm);

        if (!publishFlag) {
            return;
        }

        // 写远端 dispatch flag 槽（IPC 直写，与 CrossRankSync 同 server 路径一致）：
        //   1) PipeBarrier<PIPE_ALL>：保证上方 MTE3 数据已 commit，远端先看到数据再看到 flag；
        //   2) gm_store：scalar 写 4B magic；
        //   3) gm_dcci：clean 本核 D-Cache，使远端通过 IPC / scalar 都能立即看到。
        // 每槽 64B 独占 cache line（kFlagSlotI32 = 16 个 int32），避免 false sharing。
        __gm__ int32_t *remoteFlag = reinterpret_cast<__gm__ int32_t *>(shmem(0, dstEpIdx) + peermemInfo.offsetFlag) +
                                     (rank * params.expertPerRank + groupIdx) * PeermemInfo::kFlagSlotI32;

        AscendC::PipeBarrier<PIPE_ALL>();
        gm_store(remoteFlag, FLAG_VALUE_MAGIC);
        gm_dcci((__gm__ uint8_t *)remoteFlag);
    }

    // 跨 server 时 flag 的 32B 源数据来自 winOut 的暂存区。每个 (dst, group) 使用
    // 独立槽位：正常路径写 MAGIC、跳过路径写 MAGIC+1，若共用槽位，同组其它 dst 的
    // 并发 post 会在 NIC 读取前覆盖内容，导致对端读到错误标记。暂存区放在 flag 区第
    // EP*expertPerRank 个槽之后；chunk 末尾的 ResetTokenPerExpert 只清零前
    // EP*expertPerRank 个槽，不会覆盖这里。
    CATLASS_DEVICE int64_t FlagStagingSlot(int32_t dstEpIdx, int32_t groupIdx, Params const &params) const
    {
        return static_cast<int64_t>(params.EP * params.expertPerRank) +
               static_cast<int64_t>(dstEpIdx * params.expertPerRank + groupIdx);
    }

    // rows == 0（或 rowStart 超过 maxOutputSize）时给对端写一个跳过标记 MAGIC+1，
    // 避免接收侧按 allgather 计数继续等待一个永远不会发送的 flag。
    CATLASS_DEVICE void PostSkipFlag(int32_t dstEpIdx, int32_t groupIdx, Params const &params)
    {
        const int32_t rank = RuntimeRank(params);
        if (dstEpIdx == rank) {
            return;
        }
        __gm__ int32_t *remoteFlag = reinterpret_cast<__gm__ int32_t *>(shmem(0, dstEpIdx) + peermemInfo.offsetFlag) +
                                     (rank * params.expertPerRank + groupIdx) * PeermemInfo::kFlagSlotI32;
        if ((dstEpIdx / SERVER_RANK_SIZE_A2) == serverId_) {
            AscendC::PipeBarrier<PIPE_ALL>();
            gm_store(remoteFlag, FLAG_VALUE_MAGIC + 1);
            gm_dcci(reinterpret_cast<__gm__ uint8_t *>(remoteFlag));
            return;
        }
        uint32_t copyInNum = params.problemShape.k() + (IS_INT8 ? ALIGN_512 : 0);
        uint64_t ubRdmaOffset = 2ULL * copyInNum * sizeof(uint32_t);
        AscendC::LocalTensor<uint64_t> rdmaUbLocal = resource.ubBuf.template GetBufferByByte<uint64_t>(ubRdmaOffset);
        AscendC::LocalTensor<uint32_t> rdmaUbLocalHead =
            resource.ubBuf.template GetBufferByByte<uint32_t>(ubRdmaOffset + UB_ALIGN);
        AscendC::LocalTensor<int32_t> flagUb =
            resource.ubBuf.template GetBufferByByte<int32_t>(ubRdmaOffset + kFlagUbBlockOffset * UB_ALIGN);
        AscendC::Duplicate<int32_t>(flagUb, 0, PeermemInfo::kFlagPayloadI32);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        flagUb.SetValue(0, FLAG_VALUE_MAGIC + 1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<int32_t> localFlagGm;
        localFlagGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(shmem.windowsOutAddr() + peermemInfo.offsetFlag) +
            FlagStagingSlot(dstEpIdx, groupIdx, params) * PeermemInfo::kFlagSlotI32);
        AscendC::DataCopy(localFlagGm, flagUb, PeermemInfo::kFlagPayloadI32);
        // 保证 32B 暂存写已落到 GM，NIC 读取源地址时才不会拿到旧内容
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
        AIVRDMAPostSend((GM_ADDR)localFlagGm.GetPhyAddr(), (GM_ADDR)remoteFlag, static_cast<uint64_t>(dstEpIdx),
                        PeermemInfo::kFlagPayloadI32 * sizeof(int32_t), qp_info_, rdmaUbLocal, rdmaUbLocalHead);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <typename T>
    CATLASS_DEVICE void SendCrossServerTokens(AscendC::GlobalTensor<T> &dst, AscendC::GlobalTensor<T> &src,
                                              int32_t rows, uint32_t copyInNum, int32_t rank, int32_t dstEpIdx,
                                              int32_t groupIdx, Params const &params,
                                              AscendC::LocalTensor<uint64_t> &rdmaUbLocal,
                                              AscendC::LocalTensor<uint32_t> &rdmaUbLocalHead,
                                              AscendC::LocalTensor<int32_t> &flagUb)
    {
        // 路径 C：跨 server（批量 RDMA 数据 + 32B RDMA flag）
        {
            // 1. 批量 RDMA 数据（rows 个 token 在 src 中连续，一次完成）
            //    src 已指向 windowsOut 中 rowSrc 起始位置，RDMA-registered
            uint64_t totalBytes = rows * copyInNum * sizeof(T);
            AIVRDMAPostSend((GM_ADDR)src.GetPhyAddr(), (GM_ADDR)dst.GetPhyAddr(), static_cast<uint64_t>(dstEpIdx),
                            totalBytes, qp_info_, rdmaUbLocal, rdmaUbLocalHead);
            AscendC::PipeBarrier<PIPE_ALL>();

            // 2. 在 UB 准备 32B flag payload：[0] = magic，其余 7 个 i32 = 0
            //    32B padding 是为了与 CrossRankSync 跨 server 路径一致（RDMA 最小写单元）
            //    并消除 UB 残留写到对端槽的风险
            AscendC::Duplicate<int32_t>(flagUb, 0, PeermemInfo::kFlagPayloadI32);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            flagUb.SetValue(0, FLAG_VALUE_MAGIC);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

            // 3. UB → 本地 winOut dispatch flag 槽（32B 一次写），供 RDMA 源使用
            AscendC::GlobalTensor<int32_t> localFlagGm;
            localFlagGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(shmem.windowsOutAddr() + peermemInfo.offsetFlag) +
                FlagStagingSlot(dstEpIdx, groupIdx, params) * PeermemInfo::kFlagSlotI32);
            AscendC::DataCopy(localFlagGm, flagUb, PeermemInfo::kFlagPayloadI32);
            // 保证 32B 暂存写已落到 GM，NIC 读取源地址时才不会拿到旧内容
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_ALL>();

            // 4. RDMA 32B 到对端同槽（同 QP 顺序保证 flag 在数据之后到达接收侧）
            GM_ADDR remoteFlagAddr = reinterpret_cast<GM_ADDR>(
                reinterpret_cast<uintptr_t>(shmem(0, dstEpIdx)) + static_cast<uintptr_t>(peermemInfo.offsetFlag) +
                static_cast<uintptr_t>(rank * params.expertPerRank + groupIdx) *
                    static_cast<uintptr_t>(PeermemInfo::kFlagSlotI32 * sizeof(int32_t)));
            AIVRDMAPostSend((GM_ADDR)localFlagGm.GetPhyAddr(), remoteFlagAddr, static_cast<uint64_t>(dstEpIdx),
                            PeermemInfo::kFlagPayloadI32 * sizeof(int32_t),  // 32B
                            qp_info_, rdmaUbLocal, rdmaUbLocalHead);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // ============================================================
    // SendTokensV3：发送侧，三路径（self-rank / 同server / 跨server）
    //   - rows == 0 时提前 return（不写 flag，避免对端死等）
    //   - 路径 A（self-rank）：windowsOut→UB→本地 peer mem，inline 做 scale 分离，无需 flag
    //   - 路径 B（同 server）：IPC 直写远端 peer mem，完成后 DataCopyPad 写 epoch flag
    //   - 路径 C（跨 server）：批量 RDMA 数据，再 RDMA epoch flag
    // ============================================================
    template <typename T>
    CATLASS_DEVICE void
    SendTokensV3(AscendC::GlobalTensor<T> dst,  // 目标 rank peer mem（已含 rowStart * copyInNum 偏移）
                 AscendC::GlobalTensor<T> src,  // 本 rank windowsOut（已含 rowSrc * copyInNum 偏移）
                 int32_t rows,                  // 发送 token 数
                 uint32_t hiddenSize, int32_t dstEpIdx,
                 int32_t groupIdx,  // 当前专家组轮次（用于 epoch flag 值）
                 int32_t rowStart,  // dst 起始行号（路径 A 写 scale 时使用）
                 const Params &params, bool publishFlag = true)
    {
        // rows == 0：无 token 可发。给对端写跳过标记，避免接收侧按 allgather 计数继续等待。
        if (rows == 0) {
            PostSkipFlag(dstEpIdx, groupIdx, params);
            return;
        }

        // bf16/fp16 侧缓存本 rank；int8 侧沿用自己的 RuntimeRank 内联形式，此变量对其被 DCE
        const int32_t rank = RuntimeRank(params);
        // INT8 行距由 RoutingPadding 统一选择；BF16/FP16 为密排行。
        uint32_t copyInNum = hiddenSize + (IS_INT8 ? RoutingPadding(params) : 0);

        // UB 布局：
        //   [0, copyInNum*sizeof(T))         : bufT（token 数据 + scale）
        //   [ubRdmaOffset, +UB_ALIGN)        : rdmaUbLocal（RDMA doorbell 用）
        //   [ubRdmaOffset+UB_ALIGN, +UB_ALIGN): rdmaUbLocalHead
        //   [ubFlagOffset, +UB_ALIGN)        : flagUb（epoch flag 值）
        uint64_t ubRdmaOffset = 2 * copyInNum * sizeof(uint32_t);
        if constexpr (BatchedDispatch) {
            const uint64_t scaleBytes =
                IS_INT8 ? (DISPATCH_BATCH_ROWS * sizeof(float) + BYTE_PER_BLK - 1) / BYTE_PER_BLK * BYTE_PER_BLK : 0;
            const uint64_t batchBytes = DISPATCH_BATCH_ROWS * copyInNum * sizeof(T) + scaleBytes;
            ubRdmaOffset = (batchBytes + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN;
        }
        AscendC::LocalTensor<uint64_t> rdmaUbLocal = resource.ubBuf.template GetBufferByByte<uint64_t>(ubRdmaOffset);
        AscendC::LocalTensor<uint32_t> rdmaUbLocalHead =
            resource.ubBuf.template GetBufferByByte<uint32_t>(ubRdmaOffset + UB_ALIGN);
        uint64_t ubFlagOffset = ubRdmaOffset + 2 * UB_ALIGN;
        AscendC::LocalTensor<int32_t> flagUb = resource.ubBuf.template GetBufferByByte<int32_t>(ubFlagOffset);

        AscendC::LocalTensor<T> bufT = resource.ubBuf.template GetBufferByByte<T>(0);
        AscendC::LocalTensor<float> bufScale = bufT[hiddenSize].template ReinterpretCast<float>();

        int32_t dstServerId = dstEpIdx / SERVER_RANK_SIZE_A2;

        using TType = Gemm::GemmType<T, layout::RowMajor>;
        using CopyGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, TType>;
        using CopyUbToGm = Epilogue::Tile::CopyUb2Gm<ArchTag, TType>;
        CopyGmToUb copyGmToUb;
        CopyUbToGm copyUbToGm;

        // 路径 A：self-rank
        // windowsOut → UB → 本地 peer mem（只写 hiddenSize 有效数据）
        // scale inline 分离写入 gmScale，无需 epoch flag
        // 路径 A：self-rank
        // windowsOut → UB → 本地 peer mem（只写 hiddenSize 有效数据），无需 epoch flag
        // int8 额外把行尾的 per-token scale 分离写入独立的 gmScale 区
        if (rank == dstEpIdx) {
            SendSelfTokens(dst, src, rows, copyInNum, bufT, copyGmToUb, copyUbToGm, hiddenSize, rowStart, bufScale);
            // 自身 rank 无需写 flag，RecvTokensV3 中 srcEpIdx == rank 时直接 return
            return;
        }

        // 路径 B：同 server（IPC 直写远端 peer mem + IPC DataCopyPad flag）
        if (dstServerId == serverId_) {
            SendSameServerTokens(dst, src, rows, copyInNum, bufT, copyGmToUb, copyUbToGm, rank, dstEpIdx, groupIdx,
                                 params, publishFlag);
            return;
        }

        SendCrossServerTokens(dst, src, rows, copyInNum, rank, dstEpIdx, groupIdx, params, rdmaUbLocal, rdmaUbLocalHead,
                              flagUb);
    }

    // ============================================================
    // RecvTokensV3：接收侧，等待 epoch flag 后做 scale 分离
    //   - srcEpIdx == rank：路径 A 已处理，直接 return
    //   - rows2 == 0：无 token 可接收，直接 return（避免等待永远不到的 flag）
    //   - 等 flag：gm_signal_wait_until_ne(addr, groupIdx)（等到值 != groupIdx，即 >= groupIdx+1）
    //   - 数据已就绪：逐 token CopyGm2Ub + CopyUb2Gm（只写 hiddenSize）+ DataCopyPad scale
    //   - 使用 catlass Tile copy，与 SendTokensV3 对齐一致性，正确处理非对齐边界
    // ============================================================
    template <class T, class CopyGmToUb>
    CATLASS_DEVICE void ExtractBatchedRecvScales(int32_t rows2, int32_t rowStart2, uint32_t hiddenSize,
                                                 uint32_t copyInNum, AscendC::GlobalTensor<T> &gmDstA,
                                                 AscendC::GlobalTensor<ElementPerTokenScale> &gmScale,
                                                 CopyGmToUb &copyGmToUb)
    {
        auto scaleBlock = resource.ubBuf.template GetBufferByByte<T>(0);
        auto scaleValue = scaleBlock.template ReinterpretCast<float>();
        auto compact = resource.ubBuf.template GetBufferByByte<float>(32 * SCALE_BATCH_ROWS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        for (int32_t first = 0; first < rows2; first += SCALE_BATCH_ROWS) {
            const uint32_t count = min(static_cast<uint32_t>(rows2 - first), SCALE_BATCH_ROWS);
            const int64_t offset = static_cast<int64_t>(rowStart2 + first) * copyInNum + hiddenSize;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            copyGmToUb(scaleBlock, gmDstA[offset], layout::RowMajor{count, 32}, layout::RowMajor{count, 32, copyInNum});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t row = 0; row < count; ++row) {
                compact.SetValue(row, scaleValue.GetValue(row * (32 / sizeof(float))));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(gmScale[rowStart2 + first], compact,
                                 {1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    template <typename T>
    CATLASS_DEVICE void RecvTokensV3(int32_t rows2,      // 期望接收 token 数
                                     int32_t rowStart2,  // 在本 rank peer mem 中的起始行号
                                     uint32_t hiddenSize,
                                     int32_t srcEpIdx,  // 数据来源 rank
                                     int32_t groupIdx,  // 当前专家组轮次（用于 epoch flag 判定）
                                     const Params &params)
    {
        const int32_t rank = RuntimeRank(params);
        // 自身 rank 已在 SendTokensV3 路径 A 中完成搬运（含 scale 分离），跳过
        if (srcEpIdx == rank) return;
        // 无 token 时跳过，避免等待永远不会到达的 flag
        if (rows2 == 0) return;

        // 等待 dispatch flag：精确匹配 FLAG_VALUE_MAGIC，避免上一轮残留误判
        //   slotIdx = srcEpIdx * expertPerRank + groupIdx
        //   每槽 16 个 int32（= 64B = 一个 cache line）
        __gm__ int32_t *flagAddr = reinterpret_cast<__gm__ int32_t *>(shmem() + peermemInfo.offsetFlag) +
                                   (srcEpIdx * params.expertPerRank + groupIdx) * PeermemInfo::kFlagSlotI32;
        if (!Detail::WaitA2DispatchFlag<BatchedDispatch>(resource, flagAddr, PeermemInfo::kFlagPayloadI32)) {
            return;
        }

        if constexpr (IS_INT8) {
            uint32_t copyInNum = hiddenSize + (IS_INT8 ? RoutingPadding(params) : 0);

            AscendC::LocalTensor<T> bufT = resource.ubBuf.template GetBufferByByte<T>(0);
            AscendC::LocalTensor<float> bufScale = bufT[hiddenSize].template ReinterpretCast<float>();

            // 2. flag 到达 ⇒ 全部 rows2 个 token 均已写入本地 peer mem
            //    使用 catlass CopyGm2Ub/CopyUb2Gm，与 SendTokensV3 保持一致：
            //    - 读入完整 copyInNum（有效数据 + scale 占位），layout 语义明确
            //    - 写回仅 hiddenSize 有效数据，catlass 内部处理非对齐 tail padding
            using TType = Gemm::GemmType<T, layout::RowMajor>;
            using CopyGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, TType>;
            using CopyUbToGm = Epilogue::Tile::CopyUb2Gm<ArchTag, TType>;
            CopyGmToUb copyGmToUb;
            CopyUbToGm copyUbToGm;

            AscendC::GlobalTensor<T> gmDstA;
            gmDstA.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(shmem() + peermemInfo.offsetA));
            AscendC::GlobalTensor<ElementPerTokenScale> gmScale;
            gmScale.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementPerTokenScale *>(shmem() + peermemInfo.offsetPeerPerTokenScale));

            if constexpr (BatchedDispatch) {
                // Remote rows already have the GMM1 layout; extract only their scales.
                ExtractBatchedRecvScales(rows2, rowStart2, hiddenSize, copyInNum, gmDstA, gmScale, copyGmToUb);
                return;
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            for (int32_t i = 0; i < rows2; ++i) {
                auto offset = (rowStart2 + i) * copyInNum;
                // GM → UB（读完整 copyInNum：含有效数据 + scale 部分）
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                copyGmToUb(bufT, gmDstA[offset], layout::RowMajor{1, copyInNum}, layout::RowMajor{1, copyInNum});
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                // UB → GM（只写回 hiddenSize 有效数据，tail padding 由 catlass 内部处理）
                copyUbToGm(gmDstA[offset], bufT, layout::RowMajor{1, hiddenSize}, layout::RowMajor{1, hiddenSize});
                // scale 分离写入独立 gmScale 区
                AscendC::DataCopyPad(gmScale[rowStart2 + i], bufScale, {1, 4, 0, 0, 0});
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    CATLASS_DEVICE
    void GetCumsumForMMAIV(AscendC::GlobalTensor<int32_t> &tokenPerExpert, AscendC::GlobalTensor<int32_t> &result,
                           uint32_t expertPerRank, uint32_t EP)
    {
        Detail::GetCumsumForMMAIVShared<ArchTag>(resource, paddedExpertNumAligned, tokenPerExpert, result,
                                                 expertPerRank, EP);
    }

    CATLASS_DEVICE
    void RunGmm1Tile(Params const &params, BlockMmad &blockMmad, GemmCoord const &blockCoord,
                     GemmCoord const &actualBlockShape, uint32_t groupIdx, uint32_t currentM, LayoutA &layoutA,
                     LayoutB &layoutB1, LayoutC &layoutC, LayoutScale &layoutScale,
                     AscendC::GlobalTensor<ElementB> &gmB1, AscendC::GlobalTensor<ElementScale> &gmS,
                     int64_t gmGroupOffsetA, int64_t gmGroupOffsetB, int64_t gmGroupOffsetC)
    {
        MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
        MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
        MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
        int64_t gmOffsetA = layoutA.GetOffset(offsetA);
        int64_t gmOffsetB = layoutB1.GetOffset(offsetB);
        int64_t gmOffsetC = layoutC.GetOffset(offsetC);
        if (currentM > 0) {
            if constexpr (IS_INT8) {
                int64_t gmOffsetS =
                    blockCoord.n() * L1TileShape::N + (params.listLen == 1 ? groupIdx * params.problemShape.n() : 0);
                blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                          gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS[gmOffsetS], layoutScale, actualBlockShape);
            } else {
                // Floating-point matmul does not use scale; avoid evaluating a view of an empty buffer.
                blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                          gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS, layoutScale, actualBlockShape);
            }
        }
    }

    CATLASS_DEVICE
    void RunGmm1Expert(Params const &params, BlockScheduler &blockScheduler, BlockMmad &blockMmad, uint32_t groupIdx,
                       uint32_t currentM, uint32_t startCoreIdx, uint32_t &coreLoops, uint32_t &syncGroupIdx,
                       uint16_t &syncgmmIdx, int64_t gmGroupOffsetA, int64_t gmGroupOffsetB, int64_t gmGroupOffsetC)
    {
        AscendC::GlobalTensor<ElementB> gmB1;
        AscendC::GlobalTensor<ElementScale> gmS;
        int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
        gmB1.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(
            GetTensorAddr<int8_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrB1))));
        gmS.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(
            GetTensorAddr<int64_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrScale1))));
        if constexpr (IS_INT8) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        if (currentM <= L1TileShape::M) {
            gmB1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
        // INT8 的 GMM1 行距与 prologue、分发和 peer window 使用同一 padding。
        LayoutA layoutA = IS_INT8 ? LayoutA{inGroupProblemShape.m(),
                                            static_cast<uint32_t>(params.problemShape.k() + RoutingPadding(params))}
                                  : params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
        LayoutB layoutB1 = params.layoutB1;
        LayoutScale layoutScale = params.layoutScale1;
        LayoutC layoutC(inGroupProblemShape.m(), inGroupProblemShape.n(), params.gmmOutPreRowStride);
        blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        coreLoops = blockScheduler.GetCoreLoops();
        // Determine the starting loopIdx of the current core under the current groupIdx
        uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
        // Loop through the matmul of each groupIdx

        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            for (; syncGroupIdx <= groupIdx; syncGroupIdx++) {
                AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                syncgmmIdx++;
            }

            // Compute block location
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
            // Compute initial location in logical coordinates
            RunGmm1Tile(params, blockMmad, blockCoord, actualBlockShape, groupIdx, currentM, layoutA, layoutB1, layoutC,
                        layoutScale, gmB1, gmS, gmGroupOffsetA, gmGroupOffsetB, gmGroupOffsetC);
        }
    }

    CATLASS_DEVICE
    void RunGmm1Experts(Params const &params, int32_t rank, BlockScheduler &blockScheduler, BlockMmad &blockMmad,
                        uint32_t &syncGroupIdx, uint16_t &syncgmmIdx, int32_t &syncLoopIdx)
    {
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t startCoreIdx = 0;
        int64_t preCurrentmSum = 0;
        bool drainBeforeEmpty = true;
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            if (UseDecodeFastPath<BatchedDispatch>(params) && groupIdx == syncGroupIdx) {
                // One readiness event covers the whole dispatch batch after the AIV drain.
                AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                ++syncgmmIdx;
                syncGroupIdx += params.dispatchExpertBatch;
            }
            uint32_t currentM = cumsumMM(tokenPerExpertLayout(params.EP - 1, rank, groupIdx));
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            uint32_t coreLoops = 0;
            if (!UseDecodeFastPath<BatchedDispatch>(params) || currentM != 0) {
                RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx, currentM, startCoreIdx, coreLoops,
                              syncGroupIdx, syncgmmIdx, gmGroupOffsetA, gmGroupOffsetB, gmGroupOffsetC);
            } else if (drainBeforeEmpty) {
                // Keep the first drain after a nonempty expert or an epilogue handoff.
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            const bool notifyEpilogue =
                (groupIdx + 1) == params.epilogueGranularity && (groupIdx < params.expertPerRank - 1);
            if (notifyEpilogue) {
                syncLoopIdx++;
                if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                    blockMmad.SynchronizeBlock();
                }
                // Synchronization signal: GMM1 notifies SwiGLU [1]
                blockMmad.Finalize(syncLoopIdx, SYNCFLAGC2V);
            }

            drainBeforeEmpty = currentM != 0 || notifyEpilogue;
            preCurrentmSum += currentM;
            gmGroupOffsetA += currentM * (params.problemShape.k() + (IS_INT8 ? RoutingPadding(params) : 0));
            if (params.listLen == 1) {
                gmGroupOffsetB += params.problemShape.k() * params.problemShape.n();
            }
            gmGroupOffsetC += currentM * params.gmmOutPreRowStride;
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
    }

    CATLASS_DEVICE
    void GMM1(Params const &params)
    {
        const int32_t rank = RuntimeRank(params);
        icache_preload(ICACHE_PRELOAD_LINES);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        uint32_t syncGroupIdx = 0;
        int32_t syncLoopIdx = -1;

        uint16_t syncgmmIdx = 0;

        AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx /
                                        CROSS_CORE_FLAG_MAX_SET_COUNT);  // Wait for AIV to finish cumsum for matmul
        syncgmmIdx++;
        if constexpr (IS_INT8) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        RunGmm1Experts(params, rank, blockScheduler, blockMmad, syncGroupIdx, syncgmmIdx, syncLoopIdx);
        for (; syncGroupIdx < params.expertPerRank; syncGroupIdx++) {
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmmIdx++;
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
        // Synchronization signal: GMM1 notifies SwiGLU [2]
        blockMmad.Finalize(syncLoopIdx + 1, SYNCFLAGC2V);
    }

    CATLASS_DEVICE
    void RunGmm2Tile(Params const &params, BlockMmad &blockMmad, GemmCoord const &blockCoord,
                     GemmCoord const &actualBlockShape, uint32_t groupIdx, uint32_t currentM, LayoutA &layoutA,
                     LayoutB &layoutB2, LayoutC &layoutC, LayoutScale &layoutScale,
                     AscendC::GlobalTensor<ElementB> &gmB2, AscendC::GlobalTensor<ElementScale> &gmS2,
                     int64_t gmGroupOffsetA, int64_t gmGroupOffsetB, int64_t gmGroupOffsetC, uint32_t n2,
                     int32_t syncLoopIdx)
    {
        MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
        MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
        MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};

        int64_t gmOffsetA = layoutA.GetOffset(offsetA);
        int64_t gmOffsetB = layoutB2.GetOffset(offsetB);
        int64_t gmOffsetC = layoutC.GetOffset(offsetC);
        if (currentM > 0) {
            if constexpr (IS_INT8) {
                int64_t gmOffsetS = blockCoord.n() * L1TileShape::N + (params.listLen == 1 ? groupIdx * n2 : 0);
                blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA, gmB2[gmGroupOffsetB + gmOffsetB],
                          layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC, gmS2[gmOffsetS], layoutScale,
                          actualBlockShape, syncLoopIdx, 0);
            } else {
                // Keep the original scale tensor without constructing a floating-point scale view.
                blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA, gmB2[gmGroupOffsetB + gmOffsetB],
                          layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC, gmS2, layoutScale, actualBlockShape,
                          syncLoopIdx, 0);
            }
        }
    }

    CATLASS_DEVICE
    uint32_t RunGmm2Expert(Params const &params, BlockScheduler &blockScheduler, BlockMmad &blockMmad,
                           uint32_t groupIdx, uint32_t currentM, uint32_t n2, uint32_t k2, uint32_t startCoreIdx,
                           int32_t &syncLoopIdx, int64_t gmGroupOffsetA, int64_t gmGroupOffsetB, int64_t gmGroupOffsetC)
    {
        AscendC::GlobalTensor<ElementB> gmB2;
        AscendC::GlobalTensor<ElementScale> gmS2;
        int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
        gmB2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(
            GetTensorAddr<int8_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrB2))));
        gmS2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(
            GetTensorAddr<int64_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrScale2))));
        if (currentM <= L1TileShape::M) {
            gmB2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        GemmCoord inGroupProblemShape{currentM, n2, k2};  // M N K
        LayoutA layoutA = params.layoutA2.GetTileLayout(inGroupProblemShape.GetCoordMK());
        LayoutB layoutB2 = params.layoutB2;
        LayoutScale layoutScale = params.layoutScale2;
        LayoutC layoutC = LayoutC(inGroupProblemShape.m(), inGroupProblemShape.n());

        blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        uint32_t coreLoops = blockScheduler.GetCoreLoops();

        // Determine the starting loopIdx of the current core under the current groupIdx
        uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
        // Loop through the matmul of each groupIdx

        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            if (loopIdx + coreNum >= coreLoops) {
                syncLoopIdx = groupIdx;
            }

            // Compute block location
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            RunGmm2Tile(params, blockMmad, blockCoord, actualBlockShape, groupIdx, currentM, layoutA, layoutB2, layoutC,
                        layoutScale, gmB2, gmS2, gmGroupOffsetA, gmGroupOffsetB, gmGroupOffsetC, n2, syncLoopIdx);
        }
        return coreLoops;
    }

    CATLASS_DEVICE
    void RunGmm2Experts(Params const &params, int32_t rank, BlockScheduler &blockScheduler, BlockMmad &blockMmad,
                        uint32_t n2, uint32_t k2, uint32_t lastDequantExpertNum)
    {
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t startCoreIdx = 0;
        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM(tokenPerExpertLayout(params.EP - 1, rank, groupIdx));
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            if (params.expertPerRank > lastDequantExpertNum &&
                groupIdx + (UseDecodeFastPath<BatchedDispatch>(params) ? 0U : 1U) ==
                    params.expertPerRank - lastDequantExpertNum) {
                AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
            }
            if (UseDecodeFastPath<BatchedDispatch>(params) && currentM == 0) {
                // The active (expert, N tile) schedule and all row offsets stay unchanged.
                if (params.listLen == 1) {
                    gmGroupOffsetB += static_cast<int64_t>(k2) * n2;
                }
                continue;
            }
            uint32_t coreLoops =
                RunGmm2Expert(params, blockScheduler, blockMmad, groupIdx, currentM, n2, k2, startCoreIdx, syncLoopIdx,
                              gmGroupOffsetA, gmGroupOffsetB, gmGroupOffsetC);
            GemmCoord inGroupProblemShape{currentM, n2, k2};
            preCurrentmSum += currentM;
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
    }

    CATLASS_DEVICE
    void GMM2(Params const &params)
    {
        const int32_t rank = RuntimeRank(params);
        icache_preload(ICACHE_PRELOAD_LINES);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;

        if constexpr (IS_INT8) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        uint32_t lastDequantExpertNum = params.expertPerRank;

        if (params.epilogueGranularity < params.expertPerRank) {
            lastDequantExpertNum = params.expertPerRank - params.epilogueGranularity;
        }

        if constexpr (IS_INT8) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        RunGmm2Experts(params, rank, blockScheduler, blockMmad, n2, k2, lastDequantExpertNum);
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
    }

    CATLASS_DEVICE
    void CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2(Params const &params,
                                                                        int64_t localTokenPerExpertOffset)
    {
        const int32_t rank = RuntimeRank(params);
        Detail::CrossRankAllGatherShared<ArchTag>(resource, shmem, peermemInfo, tokenPerExpertLayout, tokenPerExpert,
                                                  preSumBeforeRankForDispatch, preSumBeforeRankForCombine, qp_info_,
                                                  localTokenPerExpertOffset, rank, coreIdx, coreNum, serverId_,
                                                  paddedExpertNumAligned, params.EP, params.expertPerRank);
    }

    CATLASS_DEVICE
    void ResetTokenPerExpert(const Params &params, int32_t num)
    {
        Detail::ResetTokenPerExpertShared(resource, shmem, peermemInfo, tokenPerExpert, coreNum, coreIdx, params.EP,
                                          params.expertPerRank, num);
    }

    CATLASS_DEVICE
    void CombineSetFlag()
    {
        if constexpr (IS_INT8) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    // 将 tokenPerExpert / preSumBeforeRank 从 GM 搬入本核 UB 缓存（每 chunk 在
    // allgather + cumsum + SyncAll 之后由全部 AIV 核各刷一份），后续 dispatch /
    // combine / epilogue 的标量读取一律走 UB，不再直接读 GM。
    // winIn TPE / preSum 缓冲跨 chunk 复用，AIV 标量读存在 D-Cache 陈旧风险，由此规避。
    // cumsumMM 由 core 0 用 MTE3 写、其他核用标量读，标量读会命中本核 D-Cache。
    // 该 workspace 地址在不同 layer 复用，cache line 可能仍保留上一层的前缀和，
    // 累计后会把 rowStart 推过 maxOutputSize，发送侧丢弃接收侧仍在等待的 rows。
    // 因此每次标量读前先 dcci，确保读到本轮值。
    CATLASS_DEVICE int32_t ReadCumsum(int64_t idx)
    {
        __gm__ int32_t *p = const_cast<__gm__ int32_t *>(cumsumMM.GetPhyAddr()) + idx;
        gm_dcci(reinterpret_cast<__gm__ uint8_t *>(p));
        return gm_load(p);
    }

    CATLASS_DEVICE
    void FillBatchRouteOffsets(Params const &params, int32_t rank)
    {
        if constexpr (BatchedDispatch) {
            for (uint32_t peer = 0; peer < params.EP; ++peer) {
                uint32_t expertBase = 0;
                for (uint32_t group = 0; group < params.expertPerRank; ++group) {
                    const uint32_t index = peer * params.expertPerRank + group;
                    const uint32_t count = ubBatchSendBase.GetValue(index);
                    const uint32_t sourcePrefix = rank == 0 ? 0 : ubBatchRecvBase.GetValue(index);
                    ubBatchSendBase.SetValue(index, expertBase + sourcePrefix);
                    expertBase += count;
                }
            }
            // Reuse the source-prefix scratch for local receive offsets, in expert-major order.
            uint32_t expertBase = 0;
            for (uint32_t group = 0; group < params.expertPerRank; ++group) {
                for (uint32_t peer = 0; peer < params.EP; ++peer) {
                    const uint32_t index = peer * expertPerRankAligned + group;
                    ubBatchRecvBase.SetValue(index, expertBase);
                    expertBase += ubTpeRecvCache.GetValue(index);
                }
            }
        }
    }

    CATLASS_DEVICE void CacheRouteTablesToUb(Params const &params)
    {
        if (routeCacheNum == 0) {
            return;
        }
        const int32_t rank = RuntimeRank(params);
        if constexpr (BatchedDispatch) {
            // 发送视图：本 rank 的路由表（winIn TPE 的 srcRank=rank 槽，flat [dstEpIdx][g]，连续 EP*epr）
            AscendC::DataCopyPad(ubTpeSendCache, tokenPerExpert[tokenPerExpertLayout(rank, 0, 0)],
                                 {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
        } else {
            // 发送视图：本 rank 的路由表。直接取 windowsOut（allgather 广播的数据源），
            // 不再依赖 winIn 的 self-copy：全模型下观测到 self-copy 与广播值不一致，
            // 发送侧会对 rows==0 的 cell 不发 flag，而接收侧 allgather 仍显示 rows>0。
            AscendC::GlobalTensor<int32_t> tpeSendSrc;
            tpeSendSrc.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(shmem.windowsOutAddr() + peermemInfo.offsetPeerTokenPerExpert));
            AscendC::DataCopyPad(ubTpeSendCache, tpeSendSrc[tokenPerExpertLayout(rank, 0, 0)],
                                 {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
        }
        // 接收视图：[srcEpIdx][g] = 各源 rank 发给本 rank 的计数（跨 srcEpIdx 取 rank 平面，
        // 与 A3 CacheRouteTablesToUb 相同的 2D DataCopyPad）
        AscendC::DataCopyPad(
            ubTpeRecvCache, tokenPerExpert[rank * params.expertPerRank],
            {static_cast<uint16_t>(params.EP), static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)),
             static_cast<uint16_t>((paddedExpertNumAligned - params.expertPerRank) * sizeof(int32_t)), 0},
            {});
        // preSum 两表连续存放，整段搬入
        AscendC::DataCopyPad(ubPreSumDispatchCache, preSumBeforeRankForDispatch,
                             {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
        AscendC::DataCopyPad(ubPreSumCombineCache, preSumBeforeRankForCombine,
                             {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
        if constexpr (BatchedDispatch) {
            // Cache the total count and this source's prefix for every destination expert.
            AscendC::DataCopyPad(ubBatchSendBase, cumsumMM[tokenPerExpertLayout(params.EP - 1, 0, 0)],
                                 {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
            if (rank != 0) {
                AscendC::DataCopyPad(ubBatchRecvBase, cumsumMM[tokenPerExpertLayout(rank - 1, 0, 0)],
                                     {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
            }
        }
        // 标量读取前确保 MTE2 搬入完成（与 A3 CacheRouteTablesToUb 一致）
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        FillBatchRouteOffsets(params, rank);
    }

    CATLASS_DEVICE
    void ResetExpertTokenNums(Params const &params)
    {
        // ExpertTokenNums 输出清零（进入 chunk 循环前一次，后续按 chunk 累加）
        {
            AscendC::GlobalTensor<int32_t> gmExpertTokenNums;
            gmExpertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrExpertTokenNums));
            if (coreIdx == 0) {
                AscendC::LocalTensor<int32_t> zeroBuf = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                AscendC::Duplicate(zeroBuf, 0, params.expertPerRank);
                if constexpr (IS_INT8) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::DataCopyPad(gmExpertTokenNums[0], zeroBuf,
                                         {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                } else {
                    // V 流水写完 zeroBuf 后，MTE3 才能发起 DataCopyPad，否则存在跨流水竞态
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopyPad(gmExpertTokenNums[0], zeroBuf,
                                         {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
                    // 等待清零落盘，保证后续 chunk 累加读改写读到正确初值
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
        }
    }

    CATLASS_DEVICE
    void AccumulateExpertTokenNums(Params const &params, int32_t rank)
    {
        // ExpertTokenNums 按 chunk 累加（core0，UB 读改写）
        {
            AscendC::GlobalTensor<int32_t> gmExpertTokenNums;
            gmExpertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrExpertTokenNums));
            if (coreIdx == 0) {
                AscendC::LocalTensor<int32_t> ubSum = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                AscendC::LocalTensor<int32_t> ubOut = resource.ubBuf.template GetBufferByByte<int32_t>(
                    AlignUp(params.expertPerRank * sizeof(int32_t), UB_ALIGN));
                AscendC::DataCopyPad(ubSum, cumsumMM[tokenPerExpertLayout(params.EP - 1, rank, 0)],
                                     {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0}, {});
                AscendC::DataCopyPad(ubOut, gmExpertTokenNums[0],
                                     {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0}, {});
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Add(ubOut, ubOut, ubSum, params.expertPerRank);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(gmExpertTokenNums[0], ubOut,
                                     {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
        }
    }

    CATLASS_DEVICE
    void RunChunkPrologue(Params const &params, int64_t chunkTokens, int64_t hidden, int64_t topK, int64_t tokenBase,
                          GM_ADDR localTokenPerExpert)
    {
        if (PermuteChunk(params) > PERMUTE_CHUNK) {
            RunChunkPrologueCapacity<LARGE_PERMUTE_CHUNK, COMPACT_DISPATCH_ROWS ? BYTE_PER_BLK : ALIGN_512>(
                params, chunkTokens, hidden, topK, tokenBase, localTokenPerExpert);
        } else {
            RunChunkPrologueCapacity<PERMUTE_CHUNK>(params, chunkTokens, hidden, topK, tokenBase, localTokenPerExpert);
        }
    }

    template <uint32_t MaxTokens, uint32_t RowPadding = ALIGN_512>
    CATLASS_DEVICE void RunChunkPrologueCapacity(Params const &params, int64_t chunkTokens, int64_t hidden,
                                                 int64_t topK, int64_t tokenBase, GM_ADDR localTokenPerExpert)
    {
        // 输入 X 始终为 bf16；量化路径输出 int8（per-token），非量化输出 bf16 透传。
        using PrologueSrc = bfloat16_t;
        using PrologueDst = std::conditional_t<kRoutingIsQuant, int8_t, bfloat16_t>;
        using ProloguePolicy = std::conditional_t<kRoutingIsQuant, MoePermute::MoePermuteProloguePolicy,
                                                  MoePermute::MoePermutePrologueNonQuantPolicy>;

        // 发送侧 Permute Prologue（chunk 范围，x_active_mask 融合于 prologue，
        // 不改写输入 topk_ids）
        // 完成 sort + histogram + gather(quant) + 跨 rank 归约。prologue 的 UB 按单
        // chunk 容量 MaxTokens 分配，numTokens 不得超过所选容量。
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::MOE_INIT_ROUTING);
        {
            // prologue 模板首参为 UB 流水级数，后续为 Policy/Src/Dst
            typename MoePermute::MoePermutePrologue<PROLOGUE_UB_STAGES, ProloguePolicy, PrologueSrc, PrologueDst, false,
                                                    MaxTokens, RowPadding>::Params prologueParams(chunkTokens, hidden,
                                                                                                  topK,
                                                                                                  params.expertPerRank *
                                                                                                      params.EP);
            MoePermute::MoePermutePrologue<PROLOGUE_UB_STAGES, ProloguePolicy, PrologueSrc, PrologueDst, false,
                                           MaxTokens, RowPadding>
                prologue(resource, prologueParams);
            AscendC::GlobalTensor<PrologueSrc> gmPermX;
            gmPermX.SetGlobalBuffer(reinterpret_cast<__gm__ PrologueSrc *>(reinterpret_cast<GM_ADDR>(params.ptrA) +
                                                                           tokenBase * hidden * sizeof(PrologueSrc)));
            AscendC::GlobalTensor<int32_t> gmPermTopkIds;
            gmPermTopkIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                reinterpret_cast<GM_ADDR>(params.expertIdx) + tokenBase * topK * sizeof(int32_t)));
            // winOut A 按单 chunk 分配（host 侧收缩），逐 chunk 复用，源基址不变
            AscendC::GlobalTensor<PrologueDst> gmPermExpandX;
            gmPermExpandX.SetGlobalBuffer(
                reinterpret_cast<__gm__ PrologueDst *>(shmem.windowsOutAddr() + peermemInfo.offsetWinOutA));
            AscendC::GlobalTensor<int32_t> gmTokenPerExpert;
            gmTokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(localTokenPerExpert));
            // expandedRowIdx 按单 chunk 尺寸分配，逐 chunk 复用（值为 chunk 局部 permute 行号）
            AscendC::GlobalTensor<int32_t> gmPermExpandRowIdx;
            gmPermExpandRowIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.expandedRowIdx));
            prologue(gmPermX, gmPermTopkIds, gmPermExpandX, gmPermExpandRowIdx, gmTokenPerExpert, params.ptrWorkspace,
                     params.ptrXActiveMask != nullptr ? params.ptrXActiveMask + tokenBase : nullptr);
        }
    }

    CATLASS_DEVICE
    void SendExpertRows(Params const &params, int32_t dstEpIdx, int32_t groupIdx, uint32_t rowStart)
    {
        // chunk 模式：路由表读走本核 UB 缓存（CacheRouteTablesToUb 每 chunk 刷新）
        uint32_t rows = static_cast<uint32_t>(ubTpeSendCache.GetValue(dstEpIdx * params.expertPerRank + groupIdx));
        if (rowStart + rows > params.maxOutputSize) {
            rows = params.maxOutputSize - rowStart;
        }
        uint32_t rowSrc =
            static_cast<uint32_t>(ubPreSumDispatchCache.GetValue(dstEpIdx * params.expertPerRank + groupIdx));
        AscendC::GlobalTensor<ElementA> gmSrcA;
        gmSrcA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(shmem.windowsOutAddr() + peermemInfo.offsetWinOutA));
        // 与 SendTokensV3 使用相同的 INT8 padding；BF16/FP16 保留密排行距。
        const uint32_t sendRowStride =
            static_cast<uint32_t>(params.problemShape.k()) + (IS_INT8 ? RoutingPadding(params) : 0);
        int64_t gmSrcOffset = static_cast<int64_t>(rowSrc) * sendRowStride;

        AscendC::GlobalTensor<ElementA> gmRemoteDstA;
        gmRemoteDstA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(shmem(0, dstEpIdx) + peermemInfo.offsetA));
        int64_t gmDstOffset = static_cast<int64_t>(rowStart) * sendRowStride;

        SendTokensV3<ElementA>(gmRemoteDstA[gmDstOffset], gmSrcA[gmSrcOffset], static_cast<int32_t>(rows),
                               params.problemShape.k(), dstEpIdx, groupIdx, static_cast<int32_t>(rowStart), params);
    }

    CATLASS_DEVICE void SendExpertBatch(Params const &params, uint32_t firstGroup, uint32_t groups)
    {
        const uint32_t tasks = groups * params.EP;
        const uint32_t workers =
            Detail::DispatchWorkerCount(params.decodeFastPath, coreNum, tasks, DISPATCH_PEER_WORKERS);
        const uint32_t worker = coreIdx % workers;
        const uint32_t stride = params.problemShape.k() + (IS_INT8 ? RoutingPadding(params) : 0);
        AscendC::GlobalTensor<ElementA> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(shmem.windowsOutAddr() + peermemInfo.offsetWinOutA));
        for (uint32_t task = coreIdx / workers; task < tasks; task += coreNum / workers) {
            const uint32_t peer = task % params.EP;
            const uint32_t group = firstGroup + task / params.EP;
            const uint32_t index = peer * params.expertPerRank + group;
            const uint32_t base = ubBatchSendBase.GetValue(index);
            if (base >= params.maxOutputSize) {
                continue;
            }
            const uint32_t rows = min(static_cast<uint32_t>(ubTpeSendCache.GetValue(index)),
                                      static_cast<uint32_t>(params.maxOutputSize - base));
            uint32_t first;
            const uint32_t workerRows = Detail::PartitionDispatchRows(rows, workers, worker, first);
            if (first >= rows) {
                continue;
            }
            const uint32_t source = ubPreSumDispatchCache.GetValue(index) + first;
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(shmem(0, peer) + peermemInfo.offsetA));
            SendTokensV3<ElementA>(dst[static_cast<int64_t>(base + first) * stride],
                                   src[static_cast<int64_t>(source) * stride], workerRows, params.problemShape.k(),
                                   peer, group, base + first, params, false);
        }
    }

    CATLASS_DEVICE void PublishExpertBatch(Params const &params, int32_t rank, uint32_t firstGroup, uint32_t groups)
    {
        for (uint32_t peer = coreIdx; peer < params.EP; peer += coreNum) {
            if (peer == static_cast<uint32_t>(rank)) {
                continue;
            }
            for (uint32_t group = firstGroup; group < firstGroup + groups; ++group) {
                const uint32_t index = peer * params.expertPerRank + group;
                if (ubBatchSendBase.GetValue(index) >= params.maxOutputSize || ubTpeSendCache.GetValue(index) == 0) {
                    continue;
                }
                auto *flag = reinterpret_cast<__gm__ int32_t *>(shmem(0, peer) + peermemInfo.offsetFlag) +
                             (rank * params.expertPerRank + group) * PeermemInfo::kFlagSlotI32;
                AscendC::PipeBarrier<PIPE_ALL>();
                gm_store(flag, FLAG_VALUE_MAGIC);
                gm_dcci(reinterpret_cast<__gm__ uint8_t *>(flag));
            }
        }
    }

    CATLASS_DEVICE void RecvExpertBatch(Params const &params, uint32_t firstGroup, uint32_t groups)
    {
        const uint32_t tasks = groups * params.EP;
        const uint32_t workers = Detail::DispatchWorkerCount(params.decodeFastPath, coreNum, tasks, RECV_PEER_WORKERS);
        const uint32_t worker = coreIdx % workers;
        for (uint32_t task = coreIdx / workers; task < tasks; task += coreNum / workers) {
            const uint32_t peer = task % params.EP;
            const uint32_t group = firstGroup + task / params.EP;
            const uint32_t index = peer * expertPerRankAligned + group;
            const uint32_t base = ubBatchRecvBase.GetValue(index);
            if (base >= params.maxOutputSize) {
                continue;
            }
            const uint32_t rows = min(static_cast<uint32_t>(ubTpeRecvCache.GetValue(index)),
                                      static_cast<uint32_t>(params.maxOutputSize - base));
            uint32_t first;
            const uint32_t workerRows = Detail::PartitionDispatchRows(rows, workers, worker, first);
            if (first < rows) {
                RecvTokensV3<ElementA>(workerRows, base + first, params.problemShape.k(), peer, group, params);
            }
        }
    }

    CATLASS_DEVICE
    void SendExpertTokens(Params const &params, int32_t rank, int32_t groupIdx,
                          uint32_t (&prevGroupSum1Arr)[MAX_RANK_PER_CORE])
    {
        // SEND 阶段：各 core 并行发送到对应 dstEpIdx
        // currentMSend: 本 core 处理的 dstEpIdx 接收到的 token 总数
        // （用于更新 prevGroupSum1；EP ≤ coreNum 时每 core 恰好处理 1 个 dstEpIdx）
        uint32_t currentMSend = 0;

        for (int32_t dstEpIdx = static_cast<int32_t>(coreIdx); dstEpIdx < params.EP;
             dstEpIdx += static_cast<int32_t>(coreNum)) {
            uint32_t arrIdx = static_cast<uint32_t>(dstEpIdx) / coreNum;
            uint32_t rowStart =
                prevGroupSum1Arr[arrIdx] +
                (rank == 0 ? 0u
                           : static_cast<uint32_t>(ReadCumsum(tokenPerExpertLayout(rank - 1, dstEpIdx, groupIdx))));
            currentMSend = static_cast<uint32_t>(ReadCumsum(tokenPerExpertLayout(params.EP - 1, dstEpIdx, groupIdx)));
            if (rowStart >= params.maxOutputSize) {
                // 该 cell 已被 maxOutputSize 截断，给对端写跳过标记
                PostSkipFlag(dstEpIdx, groupIdx, params);
            }
            if (rowStart < params.maxOutputSize) {
                SendExpertRows(params, dstEpIdx, groupIdx, rowStart);
            }
            prevGroupSum1Arr[arrIdx] += currentMSend;
        }
    }

    CATLASS_DEVICE
    void RecvExpertTokens(Params const &params, int32_t rank, int32_t groupIdx, uint32_t prevGroupSum2)
    {
        // RECV 阶段：各 core 并行等 epoch flag 后做 scale 分离
        for (int32_t srcEpIdx = static_cast<int32_t>(coreIdx); srcEpIdx < params.EP;
             srcEpIdx += static_cast<int32_t>(coreNum)) {
            // rowStart2：srcEpIdx 的 token 在本 rank peer mem 中的起始行号
            uint32_t rowStart2 =
                prevGroupSum2 +
                (srcEpIdx == 0 ? 0u
                               : static_cast<uint32_t>(ReadCumsum(tokenPerExpertLayout(srcEpIdx - 1, rank, groupIdx))));
            if (rowStart2 < params.maxOutputSize) {
                uint32_t rows2 =
                    static_cast<uint32_t>(ubTpeRecvCache.GetValue(srcEpIdx * expertPerRankAligned + groupIdx));
                if (rows2 + rowStart2 > params.maxOutputSize) {
                    rows2 = params.maxOutputSize - rowStart2;
                }
                RecvTokensV3<ElementA>(static_cast<int32_t>(rows2), static_cast<int32_t>(rowStart2),
                                       params.problemShape.k(), srcEpIdx, groupIdx, params);
            }
        }
    }

    CATLASS_DEVICE
    void RunChunkUnpermute(Params const &params, int64_t chunkTokens, int64_t topK, uint32_t n2, int64_t tokenBase,
                           int64_t hidden)
    {
        const bool useAllVectorCore = BatchedDispatch;
        // Match the unpermute tiling to its logical core mapping. The optimized path uses
        // both AIV subblocks; the fallback retains one subblock per AIC.
        // 按 chunk 执行：D 区按 chunk 局部复用（CrossRankSync 已保证对端 combine 写到达），
        // expandedRowIdx 为 chunk 局部 permute 行号，probs / 输出按 tokenBase 偏移。
        if (useAllVectorCore || get_subblockid() == 1) {
            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::UNPERMUTE);
            MoeTokenUnpermuteTilingData tilingData;
            MoeTokenUnpermuteTiling(chunkTokens * topK, n2, topK, tilingData,
                                    useAllVectorCore ? coreNum : coreNum / AIV_PER_AIC);
            KernelMoeTokenUnpermute<ElementD2, int32_t, ElementTopkWeights, true> kernelMoeTokenUnpermuteOp;
            kernelMoeTokenUnpermuteOp.Init(
                shmem() + peermemInfo.offsetD, workspaceInfo.expandedRowIdx,
                reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ ElementTopkWeights *>(params.probs) +
                                          tokenBase * topK),
                reinterpret_cast<GM_ADDR>(params.ptrOutput + tokenBase * hidden), &tilingData, useAllVectorCore);
            kernelMoeTokenUnpermuteOp.Process();
        }
    }

    template <bool EnableBatched>
    CATLASS_DEVICE void RunActivation(Params const &params, uint32_t dequantSum1, uint32_t dequantSum2)
    {
        using ActivationEpilogue = typename Epilogue::Block::SelectPostprocess<BlockEpilogue1, EnableBatched>::Type;
        const uint32_t n = params.problemShape.n();
        ActivationEpilogue blockEpilogue1(resource, n);
        if constexpr (EnableBatched && !IS_W4A8) {
            blockEpilogue1.EnableRowBatch(BatchedDispatch, resource);
        }

        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::SWIGLU);
        // Synchronous wait: SwiGLU waits for GMM1 [1]
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
        AscendC::SyncAll<true>();
        RunSwiGluPart1(params, blockEpilogue1, dequantSum1);
        AscendC::SyncAll<true>();
        // Synchronization signal: SwiGLU notifies GMM2 [1]
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);

        if ((params.epilogueGranularity < params.expertPerRank && params.epilogueGranularity > 0)) {
            // Synchronous wait: SwiGLU waits for GMM1 [2]
            AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
            AscendC::SyncAll<true>();
            RunSwiGluPart2(params, blockEpilogue1, dequantSum1, dequantSum2);
            AscendC::SyncAll<true>();
            // Synchronization signal: SwiGLU notifies GMM2 [2]
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);
        }

        blockEpilogue1.Finalize();
    }

    template <class ActivationEpilogue>
    CATLASS_DEVICE void RunSwiGluPart1(Params const &params, ActivationEpilogue &blockEpilogue1, uint32_t dequantSum1)
    {
        if (dequantSum1 > 0) {
            uint32_t rowStartThisCore = 0;
            MatrixCoord offsetC{0U, 0};
            MatrixCoord shapeC{dequantSum1, params.problemShape.n()};
            LayoutC layoutC{dequantSum1, params.gmmOutPreRowStride};
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
            if constexpr (IS_INT8) {
                // int8 走 dequant 重载，需要两个 per-token scale
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore], gmPermutedToken[gmOffsetD],
                               gmPerTokenScale2[rowStartThisCore], params.epilogueCoreNum, params.swigluLimit,
                               params.activationCode, params.activationParams1, params.activationParams2,
                               params.gmmOutPreRowStride);
            } else {
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPermutedToken[gmOffsetD], params.epilogueCoreNum,
                               params.swigluLimit, params.activationCode, params.activationParams1,
                               params.activationParams2, params.gmmOutPreRowStride);
            }
        }
    }

    template <class ActivationEpilogue>
    CATLASS_DEVICE void RunSwiGluPart2(Params const &params, ActivationEpilogue &blockEpilogue1, uint32_t dequantSum1,
                                       uint32_t dequantSum2)
    {
        if (dequantSum2 > 0) {
            uint32_t rowStartThisCore = dequantSum1;
            MatrixCoord offsetC{rowStartThisCore, 0};
            uint32_t dequantLen = dequantSum2;
            MatrixCoord shapeC{dequantLen, params.problemShape.n()};
            LayoutC layoutC{dequantLen, params.gmmOutPreRowStride};
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
            if constexpr (IS_INT8) {
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore], gmPermutedToken[gmOffsetD],
                               gmPerTokenScale2[rowStartThisCore], coreNum, params.swigluLimit, params.activationCode,
                               params.activationParams1, params.activationParams2, params.gmmOutPreRowStride);
            } else {
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPermutedToken[gmOffsetD], coreNum, params.swigluLimit,
                               params.activationCode, params.activationParams1, params.activationParams2,
                               params.gmmOutPreRowStride);
            }
        }
    }

    CATLASS_DEVICE
    void PrepareChunkRoutes(Params const &params, int64_t chunkIdx, int64_t chunkTokens, int64_t hidden, int64_t topK,
                            int64_t tokenBase, GM_ADDR localTokenPerExpert, int64_t localTokenPerExpertOffset,
                            int32_t rank)
    {
        cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            workspaceInfo.ptrcumsumMM +
            chunkIdx * static_cast<int64_t>(paddedExpertNumAligned) * params.EP * sizeof(int32_t)));

        RunChunkPrologue(params, chunkTokens, hidden, topK, tokenBase, localTokenPerExpert);

        AscendC::SyncAll<true>();
        // counts all-gather + cumsum（chunk 局部，覆盖重算）
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::ALLGATHER_TOKEN_PER_EXPERT);
        CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2(params, localTokenPerExpertOffset);

        if (coreIdx == 0) {
            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::CUMSUM_TOKEN_PER_EXPERT);
            GetCumsumForMMAIV(tokenPerExpert, cumsumMM, params.expertPerRank, params.EP);
        }

        AscendC::SyncAll<true>();
        // 路由表刷新到本核 UB：此后 dispatch/combine/epilogue 的标量读取不再直接读 GM
        CacheRouteTablesToUb(params);

        AccumulateExpertTokenNums(params, rank);
        AscendC::SyncAll<true>();
    }

    CATLASS_DEVICE
    void DispatchAndCombineExpertGroups(Params const &params, int32_t rank, uint32_t n2)
    {
        uint16_t syncgmm1Idx = 0;
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
        syncgmm1Idx++;

        // prevGroupSum1:   本 core 所处理的 dstEpIdx 在 peer mem 中已接收的 token 基准偏移
        // prevGroupSum2:   rank 的 peer mem 中已接收 token 的基准偏移（所有 core 共享）
        // 计数器按 chunk 归零：winIn A / gmC / gmPermutedToken / gmC2 均 chunk 局部（逐 chunk 复用），
        // rowStart/rowSrc/epilogue 行区间全部基于单 chunk cumsum 的局部寻址。
        uint32_t dequantSum1 = 0;
        uint32_t dequantSum2 = 0;

        icache_preload(ICACHE_PRELOAD_LINES);
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::DISPATCH);
        DispatchExpertGroups(params, rank, syncgmm1Idx, dequantSum1, dequantSum2);

        typename BlockEpilogue2::Params epilogueParams{
            static_cast<int32_t>(params.EP),
            static_cast<int32_t>(params.expertPerRank),
            static_cast<int32_t>(rank),
            reinterpret_cast<__gm__ int32_t *>(shmem() + peermemInfo.offsetPeerTokenPerExpert),
            params.layoutD2,
            static_cast<int32_t>(n2),
            static_cast<int32_t>(L1TileShape::N),
            shmem,
            peermemInfo.offsetD,
            peermemInfo.offsetWinOutD,
            static_cast<int32_t>(serverId_),
            tokenPerExpertLayout};
        // epilogue 内 tokenPerExpert / preSumBeforeRank 标量读取走本核 UB 缓存
        // （每 chunk 已由 CacheRouteTablesToUb 刷新，规避跨 chunk GM 标量读 D-Cache 陈旧）
        epilogueParams.useUbRouteCache = true;
        epilogueParams.ubRouteStride = expertPerRankAligned;
        epilogueParams.ubTokenPerExpert = ubTpeRecvCache;
        epilogueParams.ubPreSumBeforeRank = ubPreSumCombineCache;

        uint32_t n = params.problemShape.n();
        BlockEpilogue2 blockEpilogue2(resource, epilogueParams);
        if constexpr (BatchedDispatch) {
            RunActivation<true>(params, dequantSum1, dequantSum2);
        } else {
            RunActivation<false>(params, dequantSum1, dequantSum2);
        }
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::COMBINE);
        CombineSetFlag();

        CombineV2(params, blockEpilogue2);
    }

    CATLASS_DEVICE
    void FinishChunkCombine(Params const &params, int64_t chunkTokens, int64_t topK, uint32_t n2, int64_t tokenBase,
                            int64_t hidden)
    {
        AscendC::SyncAll<true>();
        if constexpr (BatchedDispatch) {
            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::RESET_TOKEN_PER_EXPERT);
            ResetTokenPerExpert(params, params.EP * paddedExpertNumAligned);
            AscendC::SyncAll<true>();
        }
        // 先屏障再清零：屏障写与 dispatch flag 走同一个 QP、且排在其后，
        // 屏障通过即表示本 chunk 对端的所有 flag（含跳过标记）都已执行完，
        // 之后的清零不会和迟到的旧标记竞争。
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::CROSS_RANK_SYNC);
        {
            // 3 * UB_ALIGN scratch: payload + rdma doorbell + rdma head.
            // UB at offset 0 is unused at this point in the kernel.
            AscendC::LocalTensor<int32_t> ctrBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
            shmem.CrossRankSync(ctrBuffer);
        }
        RunChunkUnpermute(params, chunkTokens, topK, n2, tokenBase, hidden);

        // chunk 边界：unpermute 读完 D/expandedRowIdx 后才允许下一 chunk 覆盖
        AscendC::SyncAll<true>();
        if constexpr (!BatchedDispatch) {
            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::RESET_TOKEN_PER_EXPERT);
            ResetTokenPerExpert(params, params.EP * paddedExpertNumAligned);
            AscendC::SyncAll<true>();
            // 第二次屏障：所有 rank 都清零完成后才允许进入下一 chunk 的发送，
            // 避免下一 chunk 的 flag 在别人清零前写入、又被那次清零抹掉。
            {
                AscendC::LocalTensor<int32_t> ctrBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                shmem.CrossRankSync(ctrBuffer);
            }
        }
    }

    CATLASS_DEVICE
    void DispatchAndCombine(Params const &params)
    {
        const int32_t rank = RuntimeRank(params);
        icache_preload(ICACHE_PRELOAD_LINES);
        exceptionDump_.Dump(shmem() + peermemInfo.offsetPeerTokenPerExpert,
                            static_cast<size_t>(AlignUp(params.EP * params.expertPerRank, ALIGN_128)) *
                                params.expertPerRank * static_cast<uint32_t>(shmem.RankSize()) * sizeof(int32_t));
        shmem.DumpSyncRegions(exceptionDump_);
        int64_t localTokenPerExpertOffset =
            peermemInfo.offsetPeerTokenPerExpert + tokenPerExpertLayout(rank, 0, 0) * sizeof(int32_t);
        GM_ADDR localTokenPerExpert = shmem.windowsOutAddr() + localTokenPerExpertOffset;

        const int64_t bs = params.problemShape.m();
        const int64_t hidden = params.problemShape.k();
        const int64_t topK = params.topK;
        const int64_t permuteChunk = PermuteChunk(params);
        const int64_t numChunks = (bs + permuteChunk - 1) / permuteChunk;
        const uint32_t n2 = params.problemShape.k();  // unpermute 的隐藏维（GMM2 输出列数）

        ResetExpertTokenNums(params);

        for (int64_t chunkIdx = 0; chunkIdx < numChunks; ++chunkIdx) {
            const int64_t tokenBase = chunkIdx * permuteChunk;
            const int64_t chunkTokens = (bs - tokenBase) < permuteChunk ? (bs - tokenBase) : permuteChunk;
            // cumsumMM 每 chunk 指向独立缓冲区（不复用，规避跨 chunk cache 陈旧读）
            PrepareChunkRoutes(params, chunkIdx, chunkTokens, hidden, topK, tokenBase, localTokenPerExpert,
                               localTokenPerExpertOffset, rank);
            DispatchAndCombineExpertGroups(params, rank, n2);

            FinishChunkCombine(params, chunkTokens, topK, n2, tokenBase, hidden);
        }  // for chunkIdx
    }

    CATLASS_DEVICE
    void WriteCombineV2Tile(BlockEpilogue2 &blockEpilogue, GemmCoord const &blockCoord,
                            GemmCoord const &actualBlockShape, uint32_t aivSubCoreIdx, uint32_t groupIdx,
                            uint32_t preSrcExpertSum, int32_t &syncLoopIdx)
    {
        // 每 block 的行数，int8 与 bf16 取值不同（既有行为，按 dtype 保留）
        int32_t m0 = IS_INT8 ? 16 : 32;
        int32_t m_rows = (actualBlockShape.m() + m0 - 1) / m0;
        int32_t aiv_m_rows = m_rows / SUBBLOCK_NUM_PER_AIC;
        if (aivSubCoreIdx == 1 && aiv_m_rows * SUBBLOCK_NUM_PER_AIC < m_rows) {
            aiv_m_rows += 1;
        }
        uint32_t m_offset = blockCoord.m() * L1TileShape::M;  // blockOffset
        if (aivSubCoreIdx == 1) {
            m_offset += (m_rows / SUBBLOCK_NUM_PER_AIC) * m0;
        }

        for (; syncLoopIdx <= groupIdx; syncLoopIdx++) {
            int32_t flag_id = syncLoopIdx / CROSS_CORE_FLAG_MAX_SET_COUNT;
            AscendC::CrossCoreWaitFlag<0x2>(flag_id);
        }

        for (int32_t cur_row = 0; cur_row < aiv_m_rows; cur_row++) {
            GemmCoord realTileCoord{m_offset, blockCoord.n() * L1TileShape::N, 1};
            uint32_t actualm = m0;
            if (aivSubCoreIdx == 1 && cur_row == aiv_m_rows - 1) {
                actualm = actualBlockShape.m() - (m_rows / SUBBLOCK_NUM_PER_AIC) * m0 - cur_row * m0;
            }
            GemmCoord realTileShape{actualm, actualBlockShape.n(), 1};
            if constexpr (IS_INT8) {
                blockEpilogue(gmC2, gmPerTokenScale2, realTileCoord, realTileShape, groupIdx, preSrcExpertSum,
                              preSumBeforeRankForCombine);
            } else {
                blockEpilogue(gmC2, realTileCoord, realTileShape, groupIdx, preSrcExpertSum,
                              preSumBeforeRankForCombine);
            }
            m_offset += m0;
        }
    }

    CATLASS_DEVICE
    void SendCombineV2Remote(Params const &params, uint32_t groupIdx, uint32_t currentExpertM, uint32_t preSrcExpertSum,
                             uint32_t n2, AscendC::GlobalTensor<ElementD2> &gmLocalWindowsOut,
                             AscendC::LocalTensor<uint64_t> &rdmaUbLocal,
                             AscendC::LocalTensor<uint32_t> &rdmaUbLocalHead)
    {
        int32_t preSumRankInExpert = 0;
        for (int32_t dstEpIdx = 0; dstEpIdx < params.EP; ++dstEpIdx) {
            // chunk 模式：路由表读走本核 UB 缓存（CacheRouteTablesToUb 每 chunk 刷新）
            int32_t lenRankInExpert = ubTpeRecvCache.GetValue(dstEpIdx * expertPerRankAligned + groupIdx);
            int32_t stRankInExpert = preSumRankInExpert;
            int32_t edRankInExpert = stRankInExpert + lenRankInExpert;
            preSumRankInExpert += lenRankInExpert;
            if (stRankInExpert >= static_cast<int32_t>(currentExpertM)) {
                break;
            }
            if ((dstEpIdx % coreNum) != static_cast<int32_t>(coreIdx)) {
                continue;
            }
            if ((dstEpIdx / SERVER_RANK_SIZE_A2) == static_cast<int32_t>(serverId_)) {
                continue;
            }

            int32_t edData = min(edRankInExpert, static_cast<int32_t>(currentExpertM));
            uint32_t lenData = edData - stRankInExpert;
            if (lenData == 0) {
                continue;
            }

            AscendC::GlobalTensor<ElementD2> gmRemotePeer;
            __gm__ void *dstPeermemPtr = shmem(peermemInfo.offsetD, dstEpIdx);
            gmRemotePeer.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD2 *>(dstPeermemPtr));

            int32_t dstExpertOffset = ubPreSumCombineCache.GetValue(dstEpIdx * params.expertPerRank + groupIdx);
            MatrixCoord srcOffset{preSrcExpertSum + static_cast<uint32_t>(stRankInExpert), 0};
            MatrixCoord dstOffset{static_cast<uint32_t>(dstExpertOffset), 0};
            int64_t gmSrcOffset = params.layoutD2.GetOffset(srcOffset);
            int64_t gmDstOffset = params.layoutD2.GetOffset(dstOffset);
            uint64_t messageLen = static_cast<uint64_t>(lenData) * static_cast<uint64_t>(n2) * sizeof(ElementD2);
            AIVRDMAPostSend((GM_ADDR)gmLocalWindowsOut[gmSrcOffset].GetPhyAddr(),
                            (GM_ADDR)gmRemotePeer[gmDstOffset].GetPhyAddr(), static_cast<uint64_t>(dstEpIdx),
                            messageLen, qp_info_, rdmaUbLocal, rdmaUbLocalHead);
        }
    }

    CATLASS_DEVICE
    uint32_t GetCombineExpertRows(Params const &params, int32_t rank, uint32_t groupIdx, uint32_t preSrcExpertSum)
    {
        uint32_t currentExpertM = cumsumMM(tokenPerExpertLayout(params.EP - 1, rank, groupIdx));
        if (preSrcExpertSum >= params.maxOutputSize) {
            currentExpertM = 0;
        } else if (preSrcExpertSum + currentExpertM > params.maxOutputSize) {
            currentExpertM = params.maxOutputSize - preSrcExpertSum;
        }
        return currentExpertM;
    }

    CATLASS_DEVICE
    void CombineV2(Params const &params, BlockEpilogue2 &blockEpilogue)
    {
        const int32_t rank = RuntimeRank(params);
        BlockScheduler blockScheduler;
        int32_t syncLoopIdx = 0;
        uint32_t startCoreIdx = 0;
        uint32_t aicCoreNum = coreNum / AIV_PER_AIC;
        uint32_t aicCoreIdx = get_block_idx();
        uint32_t aivSubCoreIdx = get_subblockid();
        uint32_t preSrcExpertSum = 0;
        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;
        AscendC::LocalTensor<uint64_t> rdmaUbLocal =
            resource.ubBuf.template GetBufferByByte<uint64_t>(RDMA_UB_OFFSET_BYTES);
        AscendC::LocalTensor<uint32_t> rdmaUbLocalHead =
            resource.ubBuf.template GetBufferByByte<uint32_t>(RDMA_UB_OFFSET_BYTES + UB_ALIGN);
        AscendC::GlobalTensor<ElementD2> gmLocalWindowsOut;
        gmLocalWindowsOut.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementD2 *>(shmem.windowsOutAddr() + peermemInfo.offsetWinOutD));
        icache_preload(ICACHE_PRELOAD_LINES);
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentExpertM = GetCombineExpertRows(params, rank, groupIdx, preSrcExpertSum);
            GemmCoord inGroupProblemShape{currentExpertM, n2, k2};  // M N K
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx =
                ((aicCoreIdx < startCoreIdx) ? (aicCoreIdx + aicCoreNum) : aicCoreIdx) - startCoreIdx;

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicCoreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                WriteCombineV2Tile(blockEpilogue, blockCoord, actualBlockShape, aivSubCoreIdx, groupIdx,
                                   preSrcExpertSum, syncLoopIdx);
            }

            if (Detail::CanSkipCombineExpertSync<BatchedDispatch>(params.EP, coreNum, DISPATCH_PEER_WORKERS)) {
                // Single-server tiles write their disjoint destinations directly. Only RDMA posting
                // needs all producers to finish an expert; Finalize and the caller's final barrier remain.
                preSrcExpertSum += currentExpertM;
                startCoreIdx = (startCoreIdx + coreLoops) % aicCoreNum;
                continue;
            }
            AscendC::SyncAll<true>();
            SendCombineV2Remote(params, groupIdx, currentExpertM, preSrcExpertSum, n2, gmLocalWindowsOut, rdmaUbLocal,
                                rdmaUbLocalHead);
            preSrcExpertSum += currentExpertM;
            startCoreIdx = (startCoreIdx + coreLoops) % aicCoreNum;
        }
        blockEpilogue.Finalize();
    }

private:
    struct WorkspaceInfo {
        GM_ADDR ptrPermuteCounts;
        GM_ADDR ptrA;
        GM_ADDR ptrPerTokenScale = nullptr;
        GM_ADDR ptrcumsumMM;
        GM_ADDR ptrC;
        GM_ADDR ptrC2;
        GM_ADDR ptrPermutedToken;
        GM_ADDR ptrPerTokenScale2 = nullptr;
        GM_ADDR expandedRowIdx;
        GM_ADDR ptrSumBeforeRankForDispatch;
        GM_ADDR ptrSumBeforeRankForCombine;
        __gm__ float *ptrSoftFlagBase;

        CATLASS_DEVICE
        WorkspaceInfo() {}

        CATLASS_DEVICE
        WorkspaceInfo(const Params &params)
        {
            uint32_t k2 = params.problemShape.n() / 2;
            uint64_t workspaceOffset = 0;
            // prologue 每核计数区（每核槽位 coreIdx*alignedE，全部核 allgather 读取；
            // 尺寸与 host 侧 128 * alignedE * 4 一致，PERMUTE_MAX_CORES = 128）
            ptrPermuteCounts = params.ptrWorkspace;
            const int64_t alignedE = AlignUp(static_cast<int64_t>(params.expertPerRank) * params.EP, 8);
            workspaceOffset +=
                static_cast<uint64_t>(PERMUTE_MAX_CORES) * static_cast<uint64_t>(alignedE) * sizeof(int32_t);

            // expandedRowIdx 按单 chunk 尺寸分配（逐 chunk 复用）
            expandedRowIdx = params.ptrWorkspace + workspaceOffset;
            const int64_t permuteChunk = PermuteChunk(params);
            const int64_t chunkTokens = params.problemShape.m() < permuteChunk ? params.problemShape.m() : permuteChunk;
            workspaceOffset += AlignUp(chunkTokens, 256) * params.topK * sizeof(int32_t);

            // cumsum 按 chunk 数分配多份（不复用），规避 AIC/AIV 跨 chunk 读取旧 cumsumMM 的
            // cache 陈旧问题。
            // 每份尺寸 = paddedExpertNumAligned * EP int32；host 侧 workspace 分配必须同步放大。
            ptrcumsumMM = params.ptrWorkspace + workspaceOffset;
            const int64_t numChunks = (params.problemShape.m() + permuteChunk - 1) / permuteChunk;
            uint64_t paddedExpertNumAligned = AlignUp(params.EP * params.expertPerRank + 1, ALIGN_128);
            workspaceOffset += static_cast<uint64_t>(numChunks) * paddedExpertNumAligned * params.EP * sizeof(int32_t);

            if constexpr (IS_INT8) {
                ptrPerTokenScale = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += params.maxOutputSize * sizeof(ElementPerTokenScale);
                ptrPerTokenScale2 = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += params.maxOutputSize * sizeof(ElementPerTokenScale);
            }

            ptrC = params.ptrWorkspace + workspaceOffset;
            ptrC2 = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += params.maxOutputSize * params.gmmOutPreRowStride * sizeof(ElementC);

            ptrA = params.ptrWorkspace + workspaceOffset;
            ptrPermutedToken = params.ptrWorkspace + workspaceOffset;
            if constexpr (BatchedDispatch) {
                workspaceOffset += params.maxOutputSize * k2 * sizeof(ElementA);
            } else {
                workspaceOffset += params.maxOutputSize *
                                   (params.problemShape.k() > k2 ? params.problemShape.k() : k2) * sizeof(ElementA);
            }

            ptrSumBeforeRankForDispatch = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += paddedExpertNumAligned * sizeof(int32_t);

            ptrSumBeforeRankForCombine = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += params.EP * sizeof(int32_t) * params.expertPerRank;

            ptrSoftFlagBase = reinterpret_cast<__gm__ float *>(params.ptrWorkspace + workspaceOffset);
        }
    };

    struct PeermemInfoInt8 {
        int64_t offsetA;
        int64_t offsetPeerPerTokenScale;
        int64_t offsetPeerTokenPerExpert;
        int64_t offsetD;
        int64_t offsetFlag;

        // 每个 flag 槽占 16 个 int32（= 64B = 1 个 cache line），与 CrossRankSync 一致
        static constexpr int64_t kFlagSlotI32 = 16;
        // 跨 server RDMA 时一次写入的 payload 大小：8 个 int32 = 32B，首 4B 为 magic，其余为 padding
        static constexpr int64_t kFlagPayloadI32 = 8;
        int64_t offsetWinOutA;  // A tensor in winOut (dispatch, outgoing tokens)
        int64_t offsetWinOutD;  // D tensor in winOut (combine, outgoing FFN results)
        int64_t offsetAllgatherFlag;
        int64_t offsetWinOutPeerPerTokenScale;  // per-token scale in winOut

        CATLASS_DEVICE
        PeermemInfoInt8() {}

        CATLASS_DEVICE
        PeermemInfoInt8(const Params &params, const HcclShmem<true> &shmem)
        {
            const int64_t EP = params.EP;
            const int64_t E = params.expertPerRank;
            const int64_t M = params.maxOutputSize;
            const int64_t h = params.problemShape.k();
            const int64_t bs = params.problemShape.m();
            const int64_t topK = params.topK;

            // Dispatch Flag: EP×MAX_EXPERTS_PER_RANK(128)×64B，每 slot 占 64B cache line
            // E 取最大值 128，使 flag 区域位置固定，与实际 expertPerRank 无关
            int64_t flagSize = EP * MAX_EXPERTS_PER_RANK * 64;
            // Allgather Flag: EP×64B（与 BF16 统一布局，预留）
            int64_t allgatherFlagSize = EP * 64;
            // PerTokenScaleSize: M × sizeof(float)
            int64_t offsetPerTokenScaleSize = M * sizeof(float);
            // INT8 接收区按实际 padding 布局；host/API 保守预留旧的 H+512 上界。
            int64_t AAfterDispatchSize = M * (h + RoutingPadding(params));

            int64_t usableEnd =
                static_cast<int64_t>(shmem.SegmentSize()) - static_cast<int64_t>(shmem.TailReservedSize());
            // TPE size: EP × paddedExpertNumAligned × sizeof(int32_t)
            // （与 ResetTokenPerExpert 中 num 一致）
            int64_t tpeSize =
                EP * AlignUp(EP * MAX_EXPERTS_PER_RANK + 1, ALIGN_128) * static_cast<int64_t>(sizeof(int32_t));

            // WinIn: A/scale/D 从前向后；flag 紧贴 usableEnd，allgatherFlag/TPE 从后往前
            offsetA = RESERVED_SPACE_SIZE;
            offsetPeerPerTokenScale = offsetA + AAfterDispatchSize;
            offsetD = offsetPeerPerTokenScale + offsetPerTokenScaleSize;
            offsetFlag = usableEnd - flagSize;
            offsetAllgatherFlag = offsetFlag - allgatherFlagSize;
            // winIn 与 winOut 共享同一 TPE 区域
            offsetPeerTokenPerExpert = offsetAllgatherFlag - tpeSize;

            // WinOut: A/scale/D 从前向后布局
            // INT8 发送区：单 chunk × topK × (h + RoutingPadding(params))，
            // 逐 chunk 复用，与 host winOut A 区下限公式一致
            const int64_t permuteChunk = PermuteChunk(params);
            int64_t ABeforeDispatchSize = (bs < permuteChunk ? bs : permuteChunk) * topK * (h + RoutingPadding(params));
            offsetWinOutA = RESERVED_SPACE_SIZE;
            offsetWinOutPeerPerTokenScale = offsetWinOutA + ABeforeDispatchSize;
            offsetWinOutD = offsetWinOutPeerPerTokenScale + offsetPerTokenScaleSize;
        }
    };
    struct PeermemInfoBf16 {
        int64_t offsetA;
        int64_t offsetPeerTokenPerExpert;
        int64_t offsetD;
        // Dispatch Flag 区（SendTokensV3 / RecvTokensV3 用）：固定 1 MB
        //   slotIdx = sender_rank * expertPerRank + groupIdx
        //   每槽独占 64B cache line（kFlagSlotI32 = 16 个 int32），避免 false sharing 与 gm_dcci 误清
        int64_t offsetFlag;
        // Allgather Flag 区（V2 allgather 用）：固定 1 MB
        //   slotIdx = srcRank
        //   每槽独占 64B cache line
        int64_t offsetAllgatherFlag;
        int64_t offsetWinOutA;  // A tensor in winOut (dispatch, outgoing tokens)
        int64_t offsetWinOutD;  // D tensor in winOut (combine, outgoing FFN results)

        // 每个 flag 槽占 16 个 int32（= 64B = 1 个 cache line），与 CrossRankSync 一致
        static constexpr int64_t kFlagSlotI32 = 16;
        // 跨 server RDMA 时一次写入的 payload 大小：8 个 int32 = 32B，首 4B 为 magic，其余为 padding
        static constexpr int64_t kFlagPayloadI32 = 8;

        CATLASS_DEVICE
        PeermemInfoBf16() {}

        CATLASS_DEVICE
        PeermemInfoBf16(const Params &params, const HcclShmem<true> &shmem)
        {
            const int64_t EP = params.EP;
            const int64_t E = params.expertPerRank;
            const int64_t M = params.maxOutputSize;
            const int64_t h = params.problemShape.k();
            const int64_t bs = params.problemShape.m();
            const int64_t topK = params.topK;

            // Dispatch Flag: EP×MAX_EXPERTS_PER_RANK(128)×64B
            // E 取最大值 128，使 flag 区域位置固定，与实际 expertPerRank 无关
            int64_t flagSize = EP * MAX_EXPERTS_PER_RANK * 64;
            // Allgather Flag: EP×64B
            int64_t allgatherFlagSize = EP * 64;

            // AAfterDispatchSize: dispatch 接收数据区（BF16，无 perTokenScale），原始token
            int64_t AAfterDispatchSize = M * h * sizeof(int16_t);

            // 布局：RESERVED → A → D → (空闲) → TPE → allgatherFlag → flag → [CrossRankSync tail]
            int64_t usableEnd =
                static_cast<int64_t>(shmem.SegmentSize()) - static_cast<int64_t>(shmem.TailReservedSize());
            // TPE size: EP × paddedExpertNumAligned × sizeof(int32_t)
            // （与 ResetTokenPerExpert 中 num 一致）
            int64_t tpeSize =
                EP * AlignUp(EP * MAX_EXPERTS_PER_RANK + 1, ALIGN_128) * static_cast<int64_t>(sizeof(int32_t));

            // winIn == winOut：A/D 从前向后；flag/allgatherFlag/TPE 从后往前
            offsetA = RESERVED_SPACE_SIZE;
            offsetD = offsetA + AAfterDispatchSize;
            offsetFlag = usableEnd - flagSize;
            offsetAllgatherFlag = offsetFlag - allgatherFlagSize;
            offsetPeerTokenPerExpert = offsetAllgatherFlag - tpeSize;

            // WinOut: A/D 从前向后布局（winIn == winOut，flag/TPE offset 复用 winIn）
            // ABeforeDispatchSize: dispatch 发送数据区（BF16，无 perTokenScale），原始token
            // 按单 chunk（不超过 bs）分配，逐 chunk 复用，与 host winOut A 区下限公式一致
            int64_t ABeforeDispatchSize = (bs < PERMUTE_CHUNK ? bs : PERMUTE_CHUNK) * topK * h * sizeof(int16_t);
            offsetWinOutA = RESERVED_SPACE_SIZE;
            offsetWinOutD = offsetWinOutA + ABeforeDispatchSize;
        }
    };

    // A2 int8 与 bf16/fp16 的 peermem/workspace 布局不同（int8 多出 per-token scale 区，
    // 偏移算术也不同），故两侧各自保留原始定义，按 dtype 选择，不做合并。
    using PeermemInfo = std::conditional_t<IS_INT8, PeermemInfoInt8, PeermemInfoBf16>;

    Arch::Resource<ArchTag> resource;

    uint32_t coreIdx;
    uint32_t coreNum;

    uint32_t serverId_ = 0;

    WorkspaceInfo workspaceInfo;
    PeermemInfo peermemInfo;

    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementC> gmC;

    AscendC::GlobalTensor<ElementD1> gmPermutedToken;
    AscendC::GlobalTensor<ElementC> gmC2;

    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale1;
    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale2;

    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    AscendC::GlobalTensor<int32_t> cumsumMM;
    AscendC::GlobalTensor<int32_t> preSumBeforeRankForDispatch;
    AscendC::GlobalTensor<int32_t> preSumBeforeRankForCombine;
    Layout3D tokenPerExpertLayout;
    int32_t paddedExpertNumAligned;
    HcclShmem<true> shmem;

    // 路由表 UB 缓存（dispatch / combine / epilogue 标量读经此，规避跨 chunk GM 读 D-Cache 陈旧）
    static constexpr int32_t kRouteCacheBufCnt = 4;  // 路由表 4 份独立 UB 缓存：send/recv 的 tokenPerExpert 与 preSum
    int32_t routeCacheNum = 0;
    int32_t expertPerRankAligned = 0;
    AscendC::LocalTensor<int32_t> ubTpeSendCache;
    AscendC::LocalTensor<int32_t> ubTpeRecvCache;
    AscendC::LocalTensor<int32_t> ubPreSumDispatchCache;
    AscendC::LocalTensor<int32_t> ubPreSumCombineCache;
    AscendC::LocalTensor<int32_t> ubBatchSendBase;
    AscendC::LocalTensor<int32_t> ubBatchRecvBase;

    __gm__ HcclAiRMAInfo *qp_info_ = nullptr;

    // ExceptionDump引擎：记录执行阶段时间戳，并提供Dump接口由host侧dump指定GM地址内容。
    static constexpr bool kRoutingIsQuant = IS_INT8 || IS_W4A8;
    MC2MegaMoeAdump::ExceptionDumpEngine<kRoutingIsQuant, ArchTag> exceptionDump_;
};
}  // namespace Catlass::Gemm::Kernel

#endif  // MEGA_MOE_KERNEL_A2_HPP
