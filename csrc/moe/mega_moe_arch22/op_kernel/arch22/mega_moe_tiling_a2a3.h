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
 * \file mega_moe_tiling_a2a3.h
 * \brief
 */

#ifndef ASCENDC_MEGA_MOE_TILING_H
#define ASCENDC_MEGA_MOE_TILING_H

#include "moe_permute_prologue/moe_permute_prologue_tiling.h"
#include <cstdint>
#ifndef __CCE__
#include <cstdlib>
#endif

#ifdef __CCE__
#define MEGA_MOE_POLICY_HOST_DEVICE __forceinline__[host, aicore]
#else
#define MEGA_MOE_POLICY_HOST_DEVICE
#endif

namespace MegaMoeConfig {
constexpr int64_t DEFAULT_PERMUTE_CHUNK_TOKENS = 1024;
// Middle sender-side chunk (tokens) that the Atlas A2 W4A8 batched dispatch may select.
constexpr int64_t MID_PERMUTE_CHUNK_TOKENS = 4096;
constexpr int64_t BATCHED_PERMUTE_CHUNK_TOKENS = 8192;

// 接收预算较小时，BF16/W4A8 逐批复用一份专家计数表，减少 workspace 开销。
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool UseSingleA3Histogram(uint64_t recvRoundBudget, bool isW8A8)
{
    return !isW8A8 && recvRoundBudget <= 4096;
}

constexpr int64_t A3_COMM_CHUNK = 2048;

// GMM2 复用 H 列的输入区，GMM1 输出和激活结果另占 3I 列。
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool CompactBf16Rows(uint64_t hidden, uint64_t intermediate)
{
    return intermediate > 0 && hidden > 3 * intermediate;
}

// 完整通信批按单批最大轮数预留，尾批按实际 token 数对应的最坏接收行数计算。
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint64_t A3RoundTableSlots(uint64_t bs, uint64_t maxRecvRowsPerToken,
                                                                 uint64_t recvRoundBudget, uint64_t maxRoundsPerBatch,
                                                                 uint64_t commChunk = A3_COMM_CHUNK)
{
    const uint64_t fullBatches = bs / commChunk;
    const uint64_t tailTokens = bs % commChunk;
    return fullBatches * maxRoundsPerBatch + (tailTokens * maxRecvRowsPerToken + recvRoundBudget - 1) / recvRoundBudget;
}

enum class Platform : uint32_t { A2, A3 };

// The operator input checker validates BF16 input before either host or kernel uses this policy.
// firstProjectionWidth is the gate/up output width (2 * intermediate size).
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool MatchesBatchedDispatchShape(Platform platform, int64_t hiddenSize,
                                                                       int64_t firstProjectionWidth,
                                                                       int64_t expertCount, int64_t topK,
                                                                       int64_t epSize)
{
    const bool small = hiddenSize == 2048 && firstProjectionWidth == 1024 && expertCount == 256 && topK == 8 &&
                       (epSize == 2 || epSize == 4 || epSize == 8);
    const bool large = hiddenSize == 2560 && firstProjectionWidth == 1280 && expertCount == 512 && topK == 10 &&
                           (epSize == 8 || (platform == Platform::A3 && epSize == 16)) ||
                       (platform == Platform::A3 && hiddenSize == 4096 && firstProjectionWidth == 2048 &&
                        expertCount == 512 && topK == 10 && epSize == 8);
    // DeepSeek-V4.1-Flash W4A8 @ Atlas A2, single server: hidden 5120, gate/up 2 * 2304 = 4608,
    // 384 routed experts, topK 6, EP8. The sender-side MSD preprocess sizes its UB by hidden, so
    // this shape additionally relies on SelectMsdBatchRows (a2_a3_copy_helpers.hpp) to fit 192 KB UB.
    const bool ds41W4A8A2 = platform == Platform::A2 && hiddenSize == 5120 && firstProjectionWidth == 4608 &&
                            expertCount == 384 && topK == 6 && epSize == 8;
    // GLM-5.3-Flash W8A8 @ Atlas A3, single server: hidden 4096, gate/up 2 * 2048 = 4096,
    // 288 routed experts (plus 0..64 EPLB redundant experts, aligned to epSize), topK 8, EP16.
    const bool glm53FlashA3 = platform == Platform::A3 && hiddenSize == 4096 && firstProjectionWidth == 4096 &&
                              expertCount >= 288 && expertCount <= 352 && (expertCount % epSize == 0) && topK == 8 &&
                              epSize == 16;
    return small || large || ds41W4A8A2 || glm53FlashA3;
}

// Host-only switches of the Atlas A2 W4A8 batched dispatch path. Both are read on every tiling call and
// only matter for A2 + W4A8 + batched dispatch:
//   MEGA_MOE_DISABLE_BATCHED_DISPATCH=1 : fall back to the legacy (non-batched) dispatch on the same build.
//   MEGA_MOE_PERMUTE_CHUNK=1024|4096|8192 : pin the sender-side permute chunk (tokens) of the batched path.
#ifndef __CCE__
inline bool BatchedDispatchDisabledByEnv()
{
    const char *env = std::getenv("MEGA_MOE_DISABLE_BATCHED_DISPATCH");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

// Sender-side chunk pinned by MEGA_MOE_PERMUTE_CHUNK; 0 when it is unset, empty, 0 or not one of the
// three selectable chunks.
inline int64_t PinnedA2W4A8PermuteChunk()
{
    const char *env = std::getenv("MEGA_MOE_PERMUTE_CHUNK");
    if (env == nullptr) {
        return 0;
    }
    const int64_t chunk = std::atoll(env);
    const bool selectable = chunk == DEFAULT_PERMUTE_CHUNK_TOKENS || chunk == MID_PERMUTE_CHUNK_TOKENS ||
                            chunk == BATCHED_PERMUTE_CHUNK_TOKENS;
    return selectable ? chunk : 0;
}

// Sender-side permute chunk (tokens) of the Atlas A2 W4A8 batched path.
// Every chunk holds min(tokensPerRank, chunk) * topK rows of the send window at once, so all chunks
// >= tokensPerRank cost the same window memory and differ only in the chunk count. The default is
// therefore the smallest chunk that covers the batch in one chunk. Measured on Atlas A2 (EP8,
// DeepSeek-V4.1-Flash W4A8, uniform routing, time of one MoE layer call with all 8 ranks aligned):
// 1024 and 4096 are within run-to-run noise at 1024 tokens per rank (3.59~3.77 ms vs 3.69~3.98 ms),
// 4096 matches 8192 up to 4096 tokens per rank, and 8192 is about 3% faster at 8192 tokens per
// rank (14.86 ms vs 15.31 ms). The batched path takes 2.9 / 4.5 / 8.1 / 14.7 ms at 1024 / 2048 /
// 4096 / 8192 tokens per rank; the legacy dispatch, which always chunks by 1024 tokens, takes
// 4.1 / 7.5 / 14.4 / 28.0 ms.
// MEGA_MOE_PERMUTE_CHUNK overrides the choice (experiments / memory-constrained window sizes).
inline int64_t ResolveA2W4A8PermuteChunk(int64_t tokensPerRank)
{
    const int64_t pinned = PinnedA2W4A8PermuteChunk();
    if (pinned > 0) {
        return pinned;
    }
    if (tokensPerRank <= DEFAULT_PERMUTE_CHUNK_TOKENS) {
        return DEFAULT_PERMUTE_CHUNK_TOKENS;
    }
    if (tokensPerRank <= MID_PERMUTE_CHUNK_TOKENS) {
        return MID_PERMUTE_CHUNK_TOKENS;
    }
    return BATCHED_PERMUTE_CHUNK_TOKENS;
}
#endif

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool SupportsBatchedDispatch(Platform platform, int64_t hiddenSize,
                                                                   int64_t firstProjectionWidth, int64_t expertCount,
                                                                   int64_t topK, int64_t epSize, bool bf16Output)
{
    return bf16Output &&
           MatchesBatchedDispatchShape(platform, hiddenSize, firstProjectionWidth, expertCount, topK, epSize);
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetPermuteChunk(bool useBatchedDispatch)
{
    return useBatchedDispatch ? BATCHED_PERMUTE_CHUNK_TOKENS : DEFAULT_PERMUTE_CHUNK_TOKENS;
}
MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetA3CompactIndexMaxTokens(bool batched, int64_t topK)
{
    using namespace Mc2Tiling::MegaMoeCompactIndex;
    return batched ? BATCHED_MAX_TOKENS : MAX_ROUTE_ROWS / topK;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool SupportsA3CompactIndexShape(bool batched, int64_t tokens, int64_t experts,
                                                                       int64_t topK, int64_t ep)
{
    using namespace Mc2Tiling::MegaMoeCompactIndex;
    return ep > 0 && ep <= MAX_EP_WORLD_SIZE && experts > 0 &&
           experts <= (batched ? BATCHED_MAX_EXPERTS : COMPACT_MAX_EXPERTS) && topK > 0 &&
           topK <= (batched ? BATCHED_MAX_TOPK : MAX_TOPK) && tokens > 0 &&
           tokens <= GetA3CompactIndexMaxTokens(batched, topK);
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool A3CompactUsesInt16(int64_t maxTokens, int64_t topK)
{
    return maxTokens * topK <= 32768;  // 32768：int16_t 可保存从 0 到 32767 的槽号。
}

struct A3CompactIndexWindowLayout {
    int64_t indexOffset;  // Byte offset from A to the CompactIndex slots.
    int64_t aBytes;       // Token payload, CompactIndex slots and split-window local row indices.
    uint32_t chunkTokens;
    uint32_t indexStride;  // Elements per (local expert, source rank).
    uint32_t indexBytes;   // Bytes per index element.
};

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t CompactIndexExpandedRowBytes(int64_t tokens, int64_t topK)
{
    constexpr int64_t alignment = 512;
    const int64_t bytes = tokens * topK * sizeof(int32_t);
    return (bytes + alignment - 1) / alignment * alignment;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr A3CompactIndexWindowLayout GetA3CompactIndexWindowLayout(
    bool batched, int64_t maxTokens, int64_t experts, int64_t topK, int64_t hidden, int64_t commChunk = 0)
{
    constexpr int64_t windowAlign = 512;  // 512：通信窗口内各数据区的对齐粒度，单位为字节。
    constexpr int64_t indexAlign = 32;    // 32：索引槽按 UB 数据块的字节数向上对齐。
    const int64_t permuteChunk = commChunk > 0 ? commChunk : GetPermuteChunk(batched);
    const int64_t chunkTokens = maxTokens < permuteChunk ? maxTokens : permuteChunk;
    const int64_t indexBytes = A3CompactUsesInt16(maxTokens, topK) ? sizeof(int16_t) : sizeof(int32_t);
    // At most one slot per token for a source/expert pair in a communication batch.
    // The encoded slot remains absolute, so index width still uses maxTokens.
    const int64_t indexRows = commChunk > 0 ? chunkTokens : maxTokens;
    const int64_t indexStrideBytes = (indexRows * indexBytes + indexAlign - 1) / indexAlign * indexAlign;
    const int64_t tokenBytes =
        chunkTokens * (hidden + windowAlign);  // 每行 int8 token 附带 512 B 行尾保留区，包含量化 scale。
    const int64_t indexOffset = (tokenBytes + windowAlign - 1) / windowAlign * windowAlign;
    const int64_t indexEnd = indexOffset + indexStrideBytes * experts;
    const int64_t aBytes = (indexEnd + windowAlign - 1) / windowAlign * windowAlign +
                           (commChunk > 0 ? CompactIndexExpandedRowBytes(chunkTokens, topK) : 0);
    return {indexOffset, aBytes, static_cast<uint32_t>(chunkTokens),
            static_cast<uint32_t>(indexStrideBytes / indexBytes), static_cast<uint32_t>(indexBytes)};
}

constexpr uint32_t SMALL_DISPATCH_EXPERTS = 16;
constexpr uint32_t DEFAULT_DISPATCH_EXPERTS = 8;
constexpr uint32_t FAST_PATH_MAX_BS = 64;
constexpr uint32_t SMALL_DISPATCH_MAX_BS = 1024;
constexpr uint32_t A2_DISPATCH_PEER_WORKERS = 4;

// Reserve a private, cache-line-isolated GM slot for each dispatch producer.
constexpr uint32_t DISPATCH_PROGRESS_STRIDE_BYTES = 512;

// For a small receive budget, reuse only the histogram rows beyond the active producers.
// The returned offset and the reserved region both preserve the progress cache-line stride.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint64_t A3W8ProgressHistogramOffset(uint64_t alignedExperts, uint32_t producers,
                                                                           uint32_t histogramRows, uint64_t recvRows)
{
    constexpr uint64_t smallReceiveBudgetRows = 128;
    if (producers == 0 || producers > histogramRows || recvRows > smallReceiveBudgetRows) {
        return 0;
    }
    constexpr uint64_t stride = DISPATCH_PROGRESS_STRIDE_BYTES;
    const uint64_t rowBytes = alignedExperts * sizeof(int32_t);
    const auto begin = (producers * rowBytes + stride - 1) / stride * stride;
    return begin + producers * stride <= histogramRows * rowBytes ? begin : 0;
}
}  // namespace MegaMoeConfig

#undef MEGA_MOE_POLICY_HOST_DEVICE

#define MEGA_MOE_QUANT_MODE_NO_QUANT 0
#define MEGA_MOE_QUANT_MODE_PER_TOKEN 1

#define MEGA_MOE_QUANT_OUT_TYPE_UNDEFINED 0
#define MEGA_MOE_QUANT_OUT_TYPE_INT8 1
#define MEGA_MOE_QUANT_OUT_TYPE_INT4 2

#define SOC_ASCEND910B 0
#define SOC_ASCEND910_93 1

constexpr uint32_t MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM = 2U;

struct MegaMoeA2A3TilingData {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t expertPerRank;
    uint32_t aivNum;
    uint32_t totalUbSize;
    uint32_t topK;
    uint32_t worldSize;
    uint32_t listLen;

    uint32_t moeExpertNum;
    uint32_t epWorldSize;
    uint32_t dispatchQuantMode;
    int64_t cclBufferSize;
    uint64_t maxRecvTokenNum;

    int32_t dispatchQuantOutDtype;
    uint32_t combineQuantMode;
    uint32_t commAlgCode;
    uint32_t numMaxTokensPerRank;
    uint32_t activationCode;
    float activationClamp;
    float activationParams1;
    float activationParams2;
    uint32_t isTransposeW1;
    uint32_t isTransposeW2;

    uint32_t hasBias1;
    uint32_t hasBias2;
    uint32_t hasXActiveMask;
    uint32_t hasScales;

    uint32_t isQuantRouting;
    uint32_t isW4A8;
    uint32_t sharedExpertNum;
    uint32_t sharedGmm2Bf16;
    uint32_t sharedIsQuant;
    uint32_t sharedIsW4A8;
    uint64_t sharedWorkspaceOffset;

    int32_t activationOutDtype;
    uint32_t weight1Interleave;

    // A3 接收侧 chunk（轮次切分）：
    // recvRoundBudget = 单轮接收预算 B（route 行，= min(maxRecvTokenNum, PERMUTE_CHUNK*EP*min(topK,epr))）
    // recvRoundsMax   = 轮表份数上限 = ceil(PERMUTE_CHUNK*EP*min(topK,epr) / B)，≥1
    // A2（发送侧 chunk）：recvRoundsMax = 1，B = maxRecvTokenNum（无接收侧轮次切分；
    //   单 chunk 接收行数 <= 总接收行数 <= maxRecvTokenNum，kernel 的 maxOutputSize 取 B）。
    uint64_t recvRoundBudget;
    uint64_t recvRoundsMax;

    // ===== 通信零冗余（Dedup）=====
    // host tiling 按算子属性 combine_comm_mode（=1 且单轮可行）置位。
    // dedupOn=0 时下列字段全 0、kernel 布局与基线逐位一致；=1 时偏移由
    // host mega_moe_dedup_layout 单一口径计算并经此透传（kernel 侧重算禁止）。
    uint32_t dedupOn;
    int64_t offsetExpandedDstToSrcRow;  // peermem 打包区基址（rank 段 [slots|probs]）
    int64_t dedupOffsetD;               // Dedup D 区基址
    int64_t distTokenFirstPosSize;      // workspace FP 表段字节数
    int64_t distTokenLastPosSize;       // workspace LP 表段字节数
    int64_t dedupRowMetaSize;           // workspace rowMeta 段字节数
    // Independent shared intermediate width (2 * I_s).
    uint32_t sharedN;
    uint32_t useBatchedDispatch;  // Final host-selected execution policy.
    // Sender-side permute chunk in tokens, selected by the host for the A2 W4A8 batched path
    // (1024 / 4096 / 8192). 0 keeps the compile-time default GetPermuteChunk(useBatchedDispatch);
    // every other platform / quant path ignores this field and keeps its compile-time chunk.
    uint32_t permuteChunkTokens;
    MegaMoeConfig::A3CompactIndexWindowLayout compactIndexLayout;
};

struct MegaMoeTilingDataQuant {
    MegaMoeA2A3TilingData common;
};

struct MegaMoeTilingDataNonQuant {
    MegaMoeA2A3TilingData common;
};
#endif
