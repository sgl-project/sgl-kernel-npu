/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MC2_MOE_COMPACT_INDEX_ROUTING_HPP
#define MC2_MOE_COMPACT_INDEX_ROUTING_HPP

#include "kernel_operator.h"
#include "../mega_moe_tiling_a2a3.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"

namespace MoePermute {

struct CompactIndexUbLayout {
    static constexpr uint32_t COMBINE_INDICES_OFFSET =
        144 * 1024;  // 144 KiB：Dispatch 暂存 Combine 返回索引的 UB 起址。
    static constexpr uint32_t COMBINE_INDICES_BYTES = 128 * sizeof(int32_t);  // 128：每批最多生成 128 个返回索引。
    static constexpr uint32_t ROUTE_CACHE_FLOOR = 174 * 1024;  // 174 KiB：为 UB 高地址的路由表缓存保留的起始边界。
};

template <class ArchTag>
class MoeCompactIndexRouting
{
public:
    CATLASS_DEVICE
    MoeCompactIndexRouting(Catlass::Arch::Resource<ArchTag> &resource, uint32_t tokens, uint32_t topK, uint32_t core,
                           uint32_t cores)
        : resource_(resource), tokens_(tokens), topK_(topK), core_(core), cores_(cores)
    {}

    template <class Index, class PeerMemory>
    CATLASS_DEVICE void GenerateCompactIndex(AscendC::GlobalTensor<int32_t> const &inputIds,
                                             AscendC::GlobalTensor<int32_t> const &outputCounts, PeerMemory &peers,
                                             int64_t indexOffset, uint32_t indexStride, uint32_t slotBase, uint32_t ep,
                                             uint32_t expertsPerRank, AscendC::LocalTensor<int32_t> const &rankMask,
                                             bool hasRankMask, GM_ADDR activeMask)
    {
        constexpr bool isInt16 = sizeof(Index) == sizeof(int16_t);
        constexpr uint32_t scanSlots =
            isInt16 ? 8192 : 6144;  // 8192/6144：16/32 位索引各批的扫描槽上限，按 UB 预算选取。
        constexpr uint32_t sendBuffers = isInt16 ? 4 : 3;  // 4/3：16/32 位路径的发送缓冲数，轮转复用以重叠筛选和写回。
        constexpr uint32_t rawBytes = scanSlots * sizeof(int32_t);
        constexpr uint32_t indexBytes = scanSlots * sizeof(Index);
        constexpr uint32_t indexUbOffset = 2 * rawBytes;  // 2: TopK ID ping-pong buffers.
        constexpr uint32_t selectedOffset = indexUbOffset + indexBytes;
        constexpr uint32_t maskOffset = selectedOffset + sendBuffers * indexBytes;
        constexpr uint32_t activeOffset = maskOffset + scanSlots / 8;            // 8: route slots per mask byte.
        constexpr uint32_t countUbOffset = activeOffset + 2 * MAX_BATCH_TOKENS;  // 2: active-mask ping-pong buffers.
        static_assert(countUbOffset + Mc2Tiling::MegaMoeCompactIndex::COMPACT_MAX_EXPERTS * sizeof(int32_t) <=
                      CompactIndexUbLayout::ROUTE_CACHE_FLOOR);
        using Pattern = std::conditional_t<sizeof(Index) == sizeof(int16_t), uint16_t, uint32_t>;

        const uint32_t experts = ep * expertsPerRank;
        const uint32_t expertsPerCore = experts / cores_;
        const uint32_t remainder = experts % cores_;
        const uint32_t firstExpert = core_ * expertsPerCore + min(core_, remainder);
        const uint32_t curExpertNums = expertsPerCore + (core_ < remainder ? 1U : 0U);
        if (curExpertNums == 0) {
            return;
        }
        const uint32_t endExpert = firstExpert + curExpertNums;
        const uint32_t batchTokens = min(scanSlots / topK_, MAX_BATCH_TOKENS);
        const uint32_t rank = peers.Rank();
        auto indices = resource_.ubBuf.template GetBufferByByte<Index>(indexUbOffset);
        auto compareMask = resource_.ubBuf.template GetBufferByByte<uint8_t>(maskOffset);
        auto counts = resource_.ubBuf.template GetBufferByByte<int32_t>(countUbOffset);
        AscendC::GlobalTensor<uint8_t> inputActive;
        if (activeMask != nullptr) {
            inputActive.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(activeMask));
        }
        AscendC::Duplicate(counts, 0, RoundUp<EXPERT_ALIGN>(curExpertNums));
        Sync<AscendC::HardEvent::V_S>();
        for (uint32_t slot = 0; slot < sendBuffers; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(static_cast<AscendC::TEventID>(slot));
        }
        uint32_t sendSlot = 0;
        uint32_t loadSlot = 0;
        LoadCompactIds<rawBytes>(inputIds, inputActive, activeMask != nullptr, activeOffset, 0,  // 0：从块首开始读。
                                 min(tokens_, batchTokens), loadSlot);
        for (uint32_t first = 0; first < tokens_; first += batchTokens) {
            const uint32_t length = min(tokens_ - first, batchTokens);
            const uint32_t valid = length * topK_;
            const uint32_t lanes = RoundUp<VEC_ALIGN>(valid);
            auto ids = resource_.ubBuf.template GetBufferByByte<int32_t>(loadSlot * rawBytes);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(EVENT_ID4 + loadSlot));
            if (activeMask != nullptr) {
                Sync<AscendC::HardEvent::MTE2_S>();
                auto active =
                    resource_.ubBuf.template GetBufferByByte<uint8_t>(activeOffset + loadSlot * MAX_BATCH_TOKENS);
                for (uint32_t token = 0; token < length; ++token) {
                    if (active.GetValue(token) == 0) {  // 0：该 token 已被 active mask 屏蔽。
                        for (uint32_t k = 0; k < topK_; ++k) {
                            ids.SetValue(token * topK_ + k, -1);  // -1：无效专家 ID，筛选时不会命中。
                        }
                    }
                }
                Sync<AscendC::HardEvent::S_V>();
            }
            loadSlot ^= 1U;  // 1：在两个装载缓冲槽 0 和 1 之间切换。
            if (first + length < tokens_) {
                Sync<AscendC::HardEvent::V_MTE2>();
                LoadCompactIds<rawBytes>(inputIds, inputActive, activeMask != nullptr, activeOffset, first + length,
                                         min(tokens_ - first - length, batchTokens), loadSlot);
            }
            AscendC::CreateVecIndex(indices, static_cast<Index>(slotBase + first * topK_), lanes);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t expert = firstExpert; expert < endExpert; ++expert) {
                const uint32_t dst = expert / expertsPerRank;
                if (hasRankMask && rankMask.GetValue(dst) != 0) {  // 非 0：该目标 rank 已被屏蔽。
                    continue;
                }
                const auto event = static_cast<AscendC::TEventID>(sendSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event);
                auto selected = resource_.ubBuf.template GetBufferByByte<Index>(selectedOffset + sendSlot * indexBytes);
                AscendC::CompareScalar(compareMask, ids, static_cast<int32_t>(expert), AscendC::CMPMODE::EQ, lanes);
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t selectedCount = 0;
                AscendC::GatherMask(selected, indices, compareMask.template ReinterpretCast<Pattern>(), true, valid,
                                    {1, 1, 0, 0},
                                    selectedCount);  // 1、1、0、0：源块步长、repeat 次数、两路 repeat 步长。
                Sync<AscendC::HardEvent::V_S>();
                if (selectedCount != 0) {
                    const uint32_t expertIdx = expert - firstExpert;
                    const uint32_t previous = counts.GetValue(expertIdx);
                    counts.SetValue(expertIdx, previous + static_cast<uint32_t>(selectedCount));
                    const uint64_t slot = static_cast<uint64_t>(expert % expertsPerRank) * ep + rank;
                    AscendC::GlobalTensor<Index> remote;
                    remote.SetGlobalBuffer(reinterpret_cast<__gm__ Index *>(peers(indexOffset, dst)));
                    Sync<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopyPad(
                        remote[slot * indexStride + previous], selected,
                        {1, static_cast<uint32_t>(selectedCount * sizeof(Index)), 0, 0, 0});  // 1：单段
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event);
                sendSlot = (sendSlot + 1) % sendBuffers;
            }
        }
        for (uint32_t slot = 0; slot < sendBuffers; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(static_cast<AscendC::TEventID>(slot));
        }
        // Write counts for the experts assigned to this core because adjacent cores may share a GM block.
        Sync<AscendC::HardEvent::S_MTE3>();
        const uint32_t countBytes = curExpertNums * sizeof(int32_t);
        AscendC::DataCopyPad(outputCounts[firstExpert], counts,
                             {1, countBytes, 0, 0, 0});  // 1：按连续区间写回本核负责的专家计数。
        Sync<AscendC::HardEvent::MTE3_S>();
        ResetVectorMask();
    }

private:
    static constexpr uint32_t MAX_BATCH_TOKENS = 1024;  // 1024：每批 token 上限，两个 active-mask 缓冲各按此分配字节。
    static constexpr uint32_t VEC_ALIGN = 256;  // 256：ID 比较和槽号生成共用的槽数对齐粒度。
    static constexpr uint32_t EXPERT_ALIGN = Catlass::BYTE_PER_BLK / sizeof(int32_t);

    template <uint32_t RawBytes>
    CATLASS_DEVICE void LoadCompactIds(AscendC::GlobalTensor<int32_t> const &inputIds,
                                       AscendC::GlobalTensor<uint8_t> const &inputActive, bool hasActive,
                                       uint32_t activeOffset, uint32_t first, uint32_t length, uint32_t slot)
    {
        auto ids = resource_.ubBuf.template GetBufferByByte<int32_t>(slot * RawBytes);
        const uint32_t bytes = length * topK_ * sizeof(int32_t);
        AscendC::DataCopyPad(ids, inputIds[first * topK_], {1, bytes, 0, 0, 0},
                             {});  // 1：连续读取本批 token 的 TopK ID。
        if (hasActive) {
            auto active = resource_.ubBuf.template GetBufferByByte<uint8_t>(activeOffset + slot * MAX_BATCH_TOKENS);
            AscendC::DataCopyPad(active, inputActive[first], {1, length, 0, 0, 0},
                                 {});  // 1：连续读掩码，每 token 1 B。
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(EVENT_ID4 + slot));
    }

    CATLASS_DEVICE static void ResetVectorMask()
    {
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
    }

    template <AscendC::HardEvent EVENT>
    CATLASS_DEVICE static void Sync()
    {
        AscendC::SetFlag<EVENT>(EVENT_ID0);
        AscendC::WaitFlag<EVENT>(EVENT_ID0);
    }

    Catlass::Arch::Resource<ArchTag> &resource_;
    uint32_t tokens_, topK_, core_, cores_;
};

}  // namespace MoePermute

#endif
