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
 * \file mega_moe_tiling_a2a3.cpp
 * \brief
 */

#include <vector>
#include <map>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <optional>

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"
#include "mc2_log.h"
#include "mc2_hcom_topo_info.h"
#include "mc2_tiling_utils.h"
#include "mc2_exception_dump.h"
#include "../../../op_kernel/arch22/mega_moe_tiling_a2a3.h"
#include "../../../op_kernel/arch22/mega_moe_tiling_key.h"
#include "../../../op_kernel/arch22/moe_permute_prologue/moe_permute_prologue_tiling.h"
#include "mega_moe_dedup_layout.h"

using namespace AscendC;
using namespace ge;
using namespace mc2tiling;
// GET_TPL_TILING_KEY 宏展开引用不带限定的 g_tilingDeclareParams（定义于 mega_moe_tiling_key.h 的 Mc2Tiling 命名空间）
using Mc2Tiling::g_tilingDeclareParams;
#if defined(ASCENDC_DEBUG)
// ASCENDC_DEBUG 模式下 GET_TPL_TILING_KEY 宏还会引用同命名空间下的 g_tilingSelectParams
using Mc2Tiling::g_tilingSelectParams;
#endif

namespace MegaMoeA2A3Tiling {
namespace CompactIndexLayout = Mc2Tiling::MegaMoeCompactIndex;

const char *K_INNER_DEBUG = "MegaMoeA2A3 Tiling Debug";
const char *K_OP_NAME = "MegaMoe";

// 算子属性索引
constexpr uint32_t ATTR_MOE_EXPERT_NUM_INDEX = 0;           // moe 专家数
constexpr uint32_t ATTR_EP_WORLD_SIZE_INDEX = 1;            // EP 并行 world size
constexpr uint32_t ATTR_CCL_BUFFER_SIZE_INDEX = 2;          // HCCL 通信缓冲区大小
constexpr uint32_t ATTR_MAX_RECV_TOKEN_NUM_INDEX = 3;       // 最大接收 token 数（用于预分配 workspace）
constexpr uint32_t ATTR_DISPATCH_QUANT_MODE_INDEX = 4;      // 分发阶段量化模式
constexpr uint32_t ATTR_DISPATCH_QUANT_OUT_TYPE_INDEX = 5;  // 分发阶段量化输出数据类型
constexpr uint32_t ATTR_SHARED_EXPERT_QUANT_OUT_TYPE_INDEX = 6;  // 共享专家量化输出类型（arch22 不使用）
constexpr uint32_t ATTR_COMBINE_QUANT_MODE_INDEX = 7;            // 合并阶段量化模式
constexpr uint32_t ATTR_COMM_ALG_INDEX = 8;                      // 通信算法配置
constexpr uint32_t ATTR_NUM_MAX_TOKENS_PER_RANK_INDEX = 9;       // 每个 rank 的最大 token 数(bs数量)
constexpr uint32_t ATTR_ACTIVATION_INDEX = 10;                   // 激活函数类型（如 "swiglu"）
constexpr uint32_t ATTR_ACTIVATION_PARAMS_INDEX = 11;            // 激活函数参数列表
constexpr uint32_t ATTR_ACTIVATION_OUT_DTYPE_INDEX = 12;         // 激活函数输出数据类型
constexpr uint32_t ATTR_TRANSPOSE_WEIGHT1_INDEX = 13;            // weight1 是否转置
constexpr uint32_t ATTR_TRANSPOSE_WEIGHT2_INDEX = 14;            // weight2 是否转置
constexpr uint32_t ATTR_WEIGHT1_INTERLEAVE_INDEX = 15;           // weight1 交错模式
// 属性位 16~18（topo_type/rank_num_per_server/topk_weights_type）arch22 不消费
// 位序同 mega_moe_def.cpp 注册序
constexpr uint32_t ATTR_COMBINE_COMM_MODE_INDEX = 19;  // combine 通信去重开关（arch22 复用为 Dedup 总开关）

constexpr uint32_t ACTIVATION_CODE_SWIGLU = 0;
constexpr uint32_t ACTIVATION_CODE_SITU = 2;
constexpr uint32_t ACTIVATION_CODE_SWIGLU_STEP = 3;
constexpr uint32_t ACTIVATION_CODE_SWIGLU_OAI = 4;
constexpr float DEFAULT_ACTIVATION_CLAMP = std::numeric_limits<float>::max();
constexpr float DEFAULT_ACTIVATION_PARAMS1 = 1.702f;
constexpr float DEFAULT_ACTIVATION_PARAMS2 = 1.0f;
constexpr float SITU_LINEAR_BETA_DISABLED = 0.0f;

// 输入 tensor 索引
constexpr uint32_t CONTEXT_INDEX = 0;         // context，shape = [?]
constexpr uint32_t X_INDEX = 1;               // 输入 token x，shape = [M, K]
constexpr uint32_t TOPK_IDS_INDEX = 2;        // topk 专家索引，shape = [bs, topK]
constexpr uint32_t TOPK_WEIGHTS_INDEX = 3;    // topk 权重，shape = [bs, topK]
constexpr uint32_t WEIGHT1_INDEX = 4;         // FFN 第一层权重（动态输入，每个专家一组）
constexpr uint32_t WEIGHT2_INDEX = 5;         // FFN 第二层权重（动态输入，每个专家一组）
constexpr uint32_t WEIGHT_SCALES1_INDEX = 6;  // FFN 第一层权重量化 scale
constexpr uint32_t WEIGHT_SCALES2_INDEX = 7;  // FFN 第二层权重量化 scale
constexpr uint32_t BIAS1_INDEX = 8;           // GMM1 的 bias（OPTIONAL）
constexpr uint32_t BIAS2_INDEX = 9;           // GMM2 的 bias（OPTIONAL）
constexpr uint32_t X_ACTIVE_MASK_INDEX = 10;  // token 活跃掩码（OPTIONAL）
constexpr uint32_t SCALES_INDEX = 11;         // 额外 scale（OPTIONAL）
constexpr uint32_t MASK_BUFFER_INDEX = 18;    // rank 通信掩码（OPTIONAL）
constexpr uint32_t SHARED_WEIGHT1_INDEX = 12;
constexpr uint32_t SHARED_WEIGHT2_INDEX = 13;
constexpr uint32_t SHARED_WEIGHT_SCALES1_INDEX = 14;
constexpr uint32_t SHARED_WEIGHT_SCALES2_INDEX = 15;
constexpr uint32_t SHARED_BIAS1_INDEX = 16;
constexpr uint32_t SHARED_BIAS2_INDEX = 17;

// 输出 tensor 索引
constexpr uint32_t OUTPUT_Y_INDEX = 0;                  // 输出 y，shape = [M, K]
constexpr uint32_t OUTPUT_EXPERT_TOKEN_NUMS_INDEX = 1;  // 专家 token 数量，shape = [expert_num]

constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16 * 1024 * 1024;
constexpr uint64_t MB_SIZE = 1024UL * 1024UL;
constexpr uint64_t RESERVED_SPACE_SIZE = 10 * 1024 * 1024;

// CCL Buffer 相关常量
constexpr int64_t PEERMEM_DATA_OFFSET = 1024 * 60LL;  // （预留）60KB 固定偏移
constexpr int64_t ALIGN_128 = 128LL;
constexpr int64_t ALIGN_512 = 512LL;
// 与 kernel 侧 SYNC_STATE_RESERVED_SIZE 保持一致：
// 前 256KB 内放 per-rank 状态，后 256KB 放 per-block self state。
constexpr int64_t SYNC_STATE_RESERVED_SIZE = 512 * 1024LL;
// SumBeforeRank / sync 区的 int32 对齐粒度
constexpr int64_t SUM_BEFORE_RANK_ALIGN_INT32 = 16;
// expandedRowIdx 行对齐粒度（与 kernel 侧 const_args.hpp kExpandedRowIdxAlign 保持一致）
constexpr int64_t EXPANDED_ROW_IDX_ALIGN = 256;
// 接收侧轮表区每 (chunk, round) 段数：[cumsumMM_r | tokenPerExpert_r | preSumBeforeRank_r]
constexpr uint64_t ROUND_TABLE_SEGMENT_COUNT = 3UL;
constexpr uint64_t A3_BF16_RECV_METADATA_RESERVE_DIVISOR = 16UL;
constexpr uint64_t A3_QUANT_RECV_ROW_GROWTH_LIMIT_DIVISOR = 16UL;
// A2 SumBeforeRank 双视图数：ForDispatch / ForCombine
constexpr uint64_t SUM_BEFORE_RANK_VIEW_COUNT = 2UL;

// 维度范围限制
constexpr int64_t MIN_BS = 1;
constexpr int64_t MIN_HIDDEN_SIZE = 1024;
constexpr int64_t MAX_HIDDEN_SIZE = 8192;
constexpr int64_t MIN_INTERMEDIATE_HIDDEN = 256;
constexpr int64_t MAX_INTERMEDIATE_HIDDEN = 4096;
constexpr int64_t MIN_TOPK = 1;
constexpr int64_t MAX_TOPK = 16;
constexpr int64_t MIN_EXPERT_PER_RANK = 1;
constexpr int64_t MAX_EXPERT_PER_RANK = 128;
constexpr int64_t HIDDEN_SIZE_ALIGN = 512;
constexpr int64_t INTERMEDIATE_HIDDEN_ALIGN = 128;

// 属性范围限制
constexpr int64_t MIN_MOE_EXPERT_NUM = 1;
constexpr int64_t MAX_MOE_EXPERT_NUM = 1024;
constexpr int64_t VALID_EP_WORLD_SIZE[] = {2, 4, 8, 16, 32, 48, 64, 96, 128};

constexpr uint32_t TWO_DIMS = 2U;
constexpr uint32_t ONE_DIM = 1U;
constexpr uint32_t THREE_DIMS = 3U;

//
constexpr int64_t DISPATCH_QUANT_MODE_PASSTHROUGH = 0;
constexpr int64_t DISPATCH_QUANT_MODE_PER_TENSOR = 2;

constexpr int64_t MOE_PERMUTE_CHUNK = Mc2Tiling::MEGA_MOE_PERMUTE_CHUNK;

// Convert host descriptors to the scalar policy shared with the device kernels.
static bool CanUseBatchedDispatch(const gert::TilingContext *context, const MegaMoeA2A3TilingData &info,
                                  uint32_t archCode)
{
    if (archCode != SOC_ASCEND910B && archCode != SOC_ASCEND910_93) {
        return false;
    }
    const auto *xDesc = context->GetInputDesc(X_INDEX);
    const auto *yDesc = context->GetOutputDesc(OUTPUT_Y_INDEX);
    if (archCode == SOC_ASCEND910B && (xDesc == nullptr || xDesc->GetDataType() != ge::DT_BF16)) {
        return false;
    }
    return MegaMoeConfig::SupportsBatchedDispatch(
        archCode == SOC_ASCEND910B ? MegaMoeConfig::Platform::A2 : MegaMoeConfig::Platform::A3, info.K, info.N,
        info.epWorldSize * info.expertPerRank, info.topK, info.epWorldSize,
        yDesc != nullptr && yDesc->GetDataType() == ge::DT_BF16);
}

// Sender-side permute chunk in tokens. Only the Atlas A2 W4A8 batched path takes a host-selected
// chunk (1024 / 4096 / 8192, see MegaMoeConfig::ResolveA2W4A8PermuteChunk: the smallest chunk that
// covers the batch, or MEGA_MOE_PERMUTE_CHUNK); every other platform or quant path keeps the
// compile-time default of GetPermuteChunk().
static int64_t SelectPermuteChunkTokens(bool useBatchedDispatch, bool isA3, bool isW4A8, int64_t tokensPerRank)
{
    if (!isA3 && isW4A8 && useBatchedDispatch) {
        return MegaMoeConfig::ResolveA2W4A8PermuteChunk(tokensPerRank);
    }
    return MegaMoeConfig::GetPermuteChunk(useBatchedDispatch);
}

// Fallback for callers that build the workspace before the buffer check has stored the chunk.
static int64_t GetStoredPermuteChunk(const MegaMoeA2A3TilingData &info)
{
    if (info.permuteChunkTokens > 0U) {
        return static_cast<int64_t>(info.permuteChunkTokens);
    }
    return MegaMoeConfig::GetPermuteChunk(info.useBatchedDispatch != 0U);
}

// prologue 每核计数区的核数上限（与 kernel 侧 const_args.hpp PERMUTE_MAX_CORES=128 一致）
constexpr int64_t PERMUTE_MAX_CORES = 128;

// Workspace 增量用于对齐和保存 Combine 返回索引。
static uint64_t CalcCompactIndexWorkspaceAddon(uint64_t recvBudget)
{
    return 2 * ALIGN_512 + recvBudget * sizeof(int32_t);  // 2：GMM 输出和 Combine 返回索引各预留一块对齐余量。
}

static int64_t CalcLeastCclBufferSize(int64_t maxRecvTokenNum, int64_t h, int64_t epWorldSize, int64_t expertPerRank,
                                      bool isQuantRouting, bool isW4A8, bool isA3, int64_t bs, int64_t topK,
                                      int64_t permuteChunk, bool useA3SplitWindows, int64_t compactIndexABytes = 0)
{
    // ccl buff的承载的数据块 1（winIn）：
    // TPE = epWorldSize × CeilAlign(epWorldSize × MAX_EXPERT_PER_RANK + 1, 128) × 4B
    int64_t offsetTokenPerExpert = epWorldSize * ops::CeilAlign(epWorldSize * MAX_EXPERT_PER_RANK + 1, ALIGN_128) *
                                   static_cast<int64_t>(sizeof(int32_t));

    // ccl buff的承载的数据块 2：
    // ============================== winIn ==============================
    // FFN的左矩阵：量化行步长 = h + 512（行尾含 per-token scale），非量化行步长 = h（密排）
    // 量化 ElementABefore = int8 (sizeof=1)，非量化 ElementABefore = bf16/fp16 (sizeof=2)
    // 发送侧逐 chunk 处理，A3/A2 的窗口 A/D 区均按单 chunk（不超过 bs）行数分配
    const int64_t chunkTokens = std::min(bs, permuteChunk);
    int64_t offsetAAfterDispatch = 0;
    int64_t offsetD = 0;
    if (isA3) {  // A3打包发送：窗口布局与 kernel PeermemInfo 一致
        offsetAAfterDispatch =
            compactIndexABytes > 0
                ? compactIndexABytes
                : chunkTokens * topK * (isQuantRouting ? (h + ALIGN_512) * sizeof(int8_t) : h * sizeof(int16_t));
        // FFN的输出在分发后，接收的空间大小（D 区为 GMM2 输出，与 colsAlign 无关，保持密排）
        offsetD = chunkTokens * topK * h * sizeof(int16_t);
    } else {  // A2分开发送
        offsetAAfterDispatch =
            maxRecvTokenNum * (isQuantRouting ? (h + ALIGN_512) * sizeof(int8_t) : h * sizeof(int16_t));
        // FFN的输出在分发后，接收的空间大小（D 区为 GMM2 输出，与 colsAlign 无关，保持密排）
        offsetD = bs * topK * h * sizeof(int16_t);
    }
    int64_t winInTensorSize = offsetAAfterDispatch + offsetD;
    // ============================== winOut（仅A2） ==============================
    int64_t winOutTensorSize = 0;
    if (!isA3) {
        // A2 发送侧 chunk：winOut A 区按单 chunk 的 permute 输出分配，
        // 逐 chunk 复用；不再随 BS 线性增长。
        int64_t offsetA =
            chunkTokens * topK * (!isQuantRouting ? h * sizeof(int16_t) : (h + ALIGN_512) * sizeof(int8_t));
        int64_t offsetC = maxRecvTokenNum * h * sizeof(int16_t);
        winOutTensorSize = offsetA + offsetC;
    }
    int64_t offsetTensor = std::max(winInTensorSize, winOutTensorSize);
    // CompactIndex 的 scale 随 A 区的 token 行。
    if (isQuantRouting && compactIndexABytes == 0) {
        offsetTensor += (isA3 ? chunkTokens * topK : maxRecvTokenNum) * sizeof(float);  // pertokenScale
    }

    if (useA3SplitWindows) {
        offsetTensor =
            std::max(offsetD, offsetAAfterDispatch + (isQuantRouting && compactIndexABytes == 0
                                                          ? chunkTokens * topK * static_cast<int64_t>(sizeof(float))
                                                          : 0));
    }

    // ccl buff的承载的数据块 3（winIn）：
    // 同步flag
    int64_t offsetFlag = epWorldSize * ALIGN_512;  // CrossRankSync所用空间
    if (!isA3) {
        // A2: dispatch flag(EP×E×64B) + allgather flag(EP×64B)
        int64_t dispatchFlag = epWorldSize * MAX_EXPERT_PER_RANK * 64;
        int64_t allgatherFlag = epWorldSize * 64;
        offsetFlag += dispatchFlag + allgatherFlag;
    } else {
        // A3 need self state
        offsetFlag = std::max(epWorldSize * ALIGN_512, SYNC_STATE_RESERVED_SIZE);
        if (compactIndexABytes > 0) {
            offsetFlag += epWorldSize * ALIGN_512;  // CompactIndex data-ready flags.
        }
    }
    return offsetTokenPerExpert + offsetTensor + offsetFlag + RESERVED_SPACE_SIZE;
}

static int64_t ConfigureA3CompactIndexWindow(MegaMoeA2A3TilingData &info, int64_t availableWindowBytes)
{
    const bool batched = info.useBatchedDispatch != 0U;
    const int64_t maxTokens = info.numMaxTokensPerRank;
    if (!info.isQuantRouting || info.isW4A8 ||
        !MegaMoeConfig::SupportsA3CompactIndexShape(batched, maxTokens, info.moeExpertNum, info.topK,
                                                    info.epWorldSize)) {
        return 0;
    }
    // The protocol and all peer offsets use the same token bound on every rank.
    const int64_t permuteChunk = batched ? MegaMoeConfig::A3_COMM_CHUNK : MOE_PERMUTE_CHUNK;
    const auto layout = MegaMoeConfig::GetA3CompactIndexWindowLayout(batched, maxTokens, info.moeExpertNum, info.topK,
                                                                     info.K, batched ? permuteChunk : 0);
    const int64_t required =
        CalcLeastCclBufferSize(info.maxRecvTokenNum, info.K, info.epWorldSize, info.expertPerRank, info.isQuantRouting,
                               info.isW4A8, true, maxTokens, info.topK, permuteChunk, batched, layout.aBytes);
    const bool fits = availableWindowBytes >= required;
    if (fits) {
        info.compactIndexLayout = layout;
    }
    OP_LOGD(K_INNER_DEBUG, "[COMPACT_INDEX] enabled=%d, availableWindowBytes=%ld, requiredWindowBytes=%ld",
            static_cast<int>(fits), availableWindowBytes, required);
    return required;
}

// =========================== Attr 校验分函数 ===========================

static ge::graphStatus CheckMoeExpertNumAttr(const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "moe_expert_num"), return GRAPH_FAILED);
    OP_TILING_CHECK(*ptr < MIN_MOE_EXPERT_NUM || *ptr > MAX_MOE_EXPERT_NUM,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "moe_expert_num", std::to_string(*ptr).c_str(),
                                                          "in [1, 1024]"),
                    return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckEpWorldSizeAttr(const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "ep_world_size"), return GRAPH_FAILED);
    bool isValidEpWorldSize = std::find(std::begin(VALID_EP_WORLD_SIZE), std::end(VALID_EP_WORLD_SIZE), *ptr) !=
                              std::end(VALID_EP_WORLD_SIZE);
    OP_TILING_CHECK(!isValidEpWorldSize,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "ep_world_size", std::to_string(*ptr).c_str(),
                                                          "one of {2, 4, 8, 16, 32, 48, 64, 96, 128}"),
                    return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckMaxRecvTokenNumAttr(const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "max_recv_token_num"), return GRAPH_FAILED);
    OP_TILING_CHECK(
        *ptr < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "max_recv_token_num", std::to_string(*ptr).c_str(), ">= 0"),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 校验 dispatch_quant_mode 和 dispatch_quant_out_dtype，两者都依赖 weight1 的 dataType
static ge::graphStatus CheckDispatchQuantAttrs(gert::TilingContext *context, const int64_t *dispatchQuantModePtr,
                                               const int64_t *dispatchQuantOutDtypePtr)
{
    OP_TILING_CHECK(dispatchQuantModePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "dispatch_quant_mode"),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(dispatchQuantOutDtypePtr == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "dispatch_quant_out_dtype"), return GRAPH_FAILED);

    auto w1Desc = context->GetDynamicInputDesc(WEIGHT1_INDEX, 0);
    OP_TILING_CHECK(w1Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight1"), return GRAPH_FAILED);
    ge::DataType w1DataType = w1Desc->GetDataType();

    // dispatch_quant_mode 校验：与 weight 数据类型对应
    int64_t expectedDispatchQuantMode = 0;
    if (w1DataType == ge::DT_INT4 || w1DataType == ge::DT_INT8) {
        expectedDispatchQuantMode = DISPATCH_QUANT_MODE_PER_TENSOR;
    } else if (w1DataType == ge::DT_BF16 || w1DataType == ge::DT_FLOAT16) {
        expectedDispatchQuantMode = DISPATCH_QUANT_MODE_PASSTHROUGH;
    }
    OP_TILING_CHECK(
        *dispatchQuantModePtr != expectedDispatchQuantMode,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            K_OP_NAME, "dispatch_quant_mode", std::to_string(*dispatchQuantModePtr).c_str(),
            (std::to_string(expectedDispatchQuantMode) + " for weight1 dtype " + Ops::Base::ToString(w1DataType))
                .c_str()),
        return GRAPH_FAILED);

    // dispatch_quant_out_dtype 校验：与 weight 数据类型对应
    if (*dispatchQuantOutDtypePtr != static_cast<int64_t>(ge::DT_UNDEFINED)) {
        int64_t expectedQuantOutType = 0;
        if (w1DataType == ge::DT_BF16) {
            expectedQuantOutType = static_cast<int64_t>(ge::DT_BF16);
        } else if (w1DataType == ge::DT_FLOAT16) {
            expectedQuantOutType = static_cast<int64_t>(ge::DT_FLOAT16);
        } else if (w1DataType == ge::DT_INT4 || w1DataType == ge::DT_INT8) {
            expectedQuantOutType = static_cast<int64_t>(ge::DT_INT8);
        }
        OP_TILING_CHECK(
            *dispatchQuantOutDtypePtr != expectedQuantOutType,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                K_OP_NAME, "dispatch_quant_out_dtype", std::to_string(*dispatchQuantOutDtypePtr).c_str(),
                (std::to_string(expectedQuantOutType) + " for weight1 dtype " + Ops::Base::ToString(w1DataType))
                    .c_str()),
            return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckCombineQuantModeAttr(const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "combine_quant_mode"), return GRAPH_FAILED);
    OP_TILING_CHECK(
        *ptr != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "combine_quant_mode", std::to_string(*ptr).c_str(), "0"),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 校验 num_max_tokens_per_rank，需要从 x shape 获取 bs
static ge::graphStatus CheckNumMaxTokensPerRankAttr(gert::TilingContext *context, const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "num_max_tokens_per_rank"),
                    return GRAPH_FAILED);
    const gert::StorageShape *xStorageShape = context->GetInputShape(X_INDEX);
    OP_TILING_CHECK(xStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "x"), return GRAPH_FAILED);
    int64_t bs = xStorageShape->GetStorageShape().GetDim(0);
    if (*ptr > 0) {
        OP_TILING_CHECK(
            *ptr < bs,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "num_max_tokens_per_rank", std::to_string(*ptr).c_str(),
                                                  (">= bs (" + std::to_string(bs) + ")").c_str()),
            return GRAPH_FAILED);
        OP_TILING_CHECK(*ptr < MIN_BS,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "num_max_tokens_per_rank",
                                                              std::to_string(*ptr).c_str(), ">= 1"),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckActivationAttr(const char *ptr, uint32_t &activationCode)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "activation"), return GRAPH_FAILED);
    std::string activationStr(ptr);
    if (activationStr == "swiglu") {
        activationCode = ACTIVATION_CODE_SWIGLU;
    } else if (activationStr == "situglu") {
        activationCode = ACTIVATION_CODE_SITU;
    } else if (activationStr == "swiglustep") {
        activationCode = ACTIVATION_CODE_SWIGLU_STEP;
    } else if (activationStr == "swigluoai") {
        activationCode = ACTIVATION_CODE_SWIGLU_OAI;
    } else {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation", ptr,
                                              "one of {swiglu, swiglustep, swigluoai, situglu}");
        return GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static bool IsValidActivationClamp(float value)
{
    return value >= 0.0f && !std::isnan(value);
}

static bool IsFiniteActivationParam(float value)
{
    return std::isfinite(value);
}

static bool IsValidSituScale(float value)
{
    return std::isfinite(value) && value > 0.0f;
}

// Keep the registered Arglist: the upstream list-size convenience macro uses
// paramName, while EZ0038 is registered with param_name.
static void ReportActivationParamCount(const char *opName, const char *paramName, const char *actualCount,
                                       const char *reason)
{
    OP_LOGE_WITHOUT_REPORT(opName, "%s has invalid element count %s: %s", paramName, actualCount, reason);
    const std::vector<const char *> keys = {"param_name", "op_name", "incorrect_size", "reason"};
    const std::vector<const char *> values = {paramName, opName, actualCount, reason};
    REPORT_PREDEFINED_ERR_MSG("EZ0038", keys, values);
}

static ge::graphStatus CheckActivationParamCount(uint32_t activationCode, size_t actualCount, size_t minCount,
                                                 size_t maxCount)
{
    OP_TILING_CHECK(actualCount < minCount || actualCount > maxCount,
                    ReportActivationParamCount(K_OP_NAME, "activation_params", std::to_string(actualCount).c_str(),
                                               ("in [" + std::to_string(minCount) + ", " + std::to_string(maxCount) +
                                                "] for activation code " + std::to_string(activationCode))
                                                   .c_str()),
                    return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetActivationParams(const float *data, size_t paramCount, MegaMoeA2A3TilingData &info)
{
    if (info.activationCode == ACTIVATION_CODE_SWIGLU || info.activationCode == ACTIVATION_CODE_SWIGLU_STEP) {
        OP_TILING_CHECK(CheckActivationParamCount(info.activationCode, paramCount, 1U, 1U) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckActivationParamCount failed."),
                        return GRAPH_FAILED);
        info.activationClamp = data[0];
    } else if (info.activationCode == ACTIVATION_CODE_SWIGLU_OAI) {
        OP_TILING_CHECK(CheckActivationParamCount(info.activationCode, paramCount, 3U, 3U) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckActivationParamCount failed."),
                        return GRAPH_FAILED);
        info.activationClamp = data[0];
        info.activationParams1 = data[1];
        info.activationParams2 = data[2];
    } else {
        OP_TILING_CHECK(CheckActivationParamCount(info.activationCode, paramCount, 1U, 2U) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckActivationParamCount failed."),
                        return GRAPH_FAILED);
        info.activationParams1 = data[0];
        info.activationParams2 = paramCount == 2U ? data[1] : SITU_LINEAR_BETA_DISABLED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateActivationParams(size_t paramCount, const MegaMoeA2A3TilingData &info)
{
    if (info.activationCode != ACTIVATION_CODE_SITU) {
        OP_TILING_CHECK(
            !IsValidActivationClamp(info.activationClamp),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation_params[0]",
                                                  std::to_string(info.activationClamp).c_str(), ">= 0 and not NaN"),
            return GRAPH_FAILED);
    }
    if (info.activationCode == ACTIVATION_CODE_SWIGLU_OAI) {
        OP_TILING_CHECK(!IsFiniteActivationParam(info.activationParams1),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation_params[1]",
                                                              std::to_string(info.activationParams1).c_str(), "finite"),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(!IsFiniteActivationParam(info.activationParams2),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation_params[2]",
                                                              std::to_string(info.activationParams2).c_str(), "finite"),
                        return GRAPH_FAILED);
    }
    if (info.activationCode == ACTIVATION_CODE_SITU) {
        OP_TILING_CHECK(!IsValidSituScale(info.activationParams1),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation_params[0]",
                                                              std::to_string(info.activationParams1).c_str(),
                                                              "finite and greater than 0"),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(paramCount == 2U && !IsValidSituScale(info.activationParams2),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation_params[1]",
                                                              std::to_string(info.activationParams2).c_str(),
                                                              "finite and greater than 0"),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckActivationParamsAttr(const gert::TypedContinuousVector<float> *params,
                                                 MegaMoeA2A3TilingData &info)
{
    OP_TILING_CHECK(params == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "activation_params"), return GRAPH_FAILED);
    size_t paramCount = params->GetSize();
    info.activationClamp = DEFAULT_ACTIVATION_CLAMP;
    info.activationParams1 = DEFAULT_ACTIVATION_PARAMS1;
    info.activationParams2 = DEFAULT_ACTIVATION_PARAMS2;
    if (info.activationCode == ACTIVATION_CODE_SITU) {
        info.activationParams1 = DEFAULT_ACTIVATION_PARAMS2;
        info.activationParams2 = SITU_LINEAR_BETA_DISABLED;
    }
    if (paramCount == 0U) {
        return ge::GRAPH_SUCCESS;
    }

    const float *data = params->GetData();
    OP_TILING_CHECK(data == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get activation_params data."),
                    return GRAPH_FAILED);

    auto status = SetActivationParams(data, paramCount, info);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    return ValidateActivationParams(paramCount, info);
}

static ge::graphStatus CheckActivationOutDtypeAttr(const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "activation_out_dtype"), return GRAPH_FAILED);
    OP_TILING_CHECK(
        *ptr != static_cast<int64_t>(ge::DT_UNDEFINED),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "activation_out_dtype", std::to_string(*ptr).c_str(),
                                              std::to_string(static_cast<int64_t>(ge::DT_UNDEFINED)).c_str()),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTransposeWeightAttr(const bool *w1, const bool *w2)
{
    OP_TILING_CHECK(w1 == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "transpose_weight1"), return GRAPH_FAILED);
    OP_TILING_CHECK(w2 == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "transpose_weight2"), return GRAPH_FAILED);
    OP_TILING_CHECK(*w1 != *w2,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(K_OP_NAME, "transpose_weight1, transpose_weight2",
                                                           (std::to_string(*w1) + ", " + std::to_string(*w2)).c_str(),
                                                           "the same value"),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        *w1 == true,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "transpose_weight1", "true",
                                              "false because transpose weight is unsupported on the current SoC"),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 校验 weight1_interleave，需要从 weight1 tensor 获取 N
static ge::graphStatus CheckWeight1InterleaveAttr(gert::TilingContext *context, const int64_t *ptr)
{
    OP_TILING_CHECK(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight1_interleave"), return GRAPH_FAILED);
    OP_TILING_CHECK(
        *ptr < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "weight1_interleave", std::to_string(*ptr).c_str(), ">= 0"),
        return GRAPH_FAILED);
    auto w1Tensor = context->GetDynamicInputTensor(WEIGHT1_INDEX, 0);
    OP_TILING_CHECK(w1Tensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight1"), return GRAPH_FAILED);
    uint32_t w1TensorDims = w1Tensor->GetOriginShape().GetDimNum();
    uint32_t N = w1Tensor->GetStorageShape().GetDim(w1TensorDims - 1);
    uint32_t maxInterleave = N / 2;
    OP_TILING_CHECK(static_cast<uint32_t>(*ptr) > maxInterleave,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "weight1_interleave", std::to_string(*ptr).c_str(),
                                                          ("in [0, " + std::to_string(maxInterleave) + "]").c_str()),
                    return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckExpertAndBufferAttrs(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                                 const int64_t *moeExpertNumPtr, const int64_t *epWorldSizePtr,
                                                 const int64_t *cclBufferSizePtr, const int64_t *maxRecvTokenNumPtr)
{
    // 1. moe_expert_num
    OP_TILING_CHECK(CheckMoeExpertNumAttr(moeExpertNumPtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckMoeExpertNumAttr failed."), return GRAPH_FAILED);
    info.moeExpertNum = static_cast<uint32_t>(*moeExpertNumPtr);

    // 2. ep_world_size
    OP_TILING_CHECK(CheckEpWorldSizeAttr(epWorldSizePtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckEpWorldSizeAttr failed."), return GRAPH_FAILED);
    info.epWorldSize = static_cast<uint32_t>(*epWorldSizePtr);

    // 3. ccl_buffer_size
    OP_TILING_CHECK(cclBufferSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "ccl_buffer_size"),
                    return GRAPH_FAILED);
    info.cclBufferSize = static_cast<int64_t>(*cclBufferSizePtr);

    // 4. max_recv_token_num
    OP_TILING_CHECK(CheckMaxRecvTokenNumAttr(maxRecvTokenNumPtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckMaxRecvTokenNumAttr failed."), return GRAPH_FAILED);
    info.maxRecvTokenNum = static_cast<uint64_t>(*maxRecvTokenNumPtr);
    // max_recv_token_num 为 0 时赋值为最大值；
    if (info.maxRecvTokenNum == 0U) {
        info.maxRecvTokenNum =
            static_cast<uint64_t>(info.M) * info.epWorldSize * std::min(info.topK, info.expertPerRank);
        OP_LOGD(K_INNER_DEBUG, "maxRecvTokenNum auto-calculated to %u (bs=%u * ep=%u * min(topK=%u, expertPerRank=%u))",
                info.maxRecvTokenNum, info.M, info.epWorldSize, info.topK, info.expertPerRank);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRoutingQuantAttrs(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                              const int64_t *dispatchQuantModePtr,
                                              const int64_t *dispatchQuantOutDtypePtr,
                                              const int64_t *combineQuantModePtr, const int64_t *numMaxTokensPerRankPtr)
{
    // 5-6. dispatch_quant_mode && dispatch_quant_out_dtype
    OP_TILING_CHECK(
        CheckDispatchQuantAttrs(context, dispatchQuantModePtr, dispatchQuantOutDtypePtr) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckDispatchQuantAttrs failed."), return GRAPH_FAILED);
    info.dispatchQuantMode = static_cast<uint32_t>(*dispatchQuantModePtr);
    info.dispatchQuantOutDtype = static_cast<uint32_t>(*dispatchQuantOutDtypePtr);

    // 7. combine_quant_mode
    OP_TILING_CHECK(CheckCombineQuantModeAttr(combineQuantModePtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckCombineQuantModeAttr failed."), return GRAPH_FAILED);
    info.combineQuantMode = static_cast<uint32_t>(*combineQuantModePtr);

    // 8. num_max_token_per_rank
    OP_TILING_CHECK(CheckNumMaxTokensPerRankAttr(context, numMaxTokensPerRankPtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckNumMaxTokensPerRankAttr failed."), return GRAPH_FAILED);
    // 未指定上限时使用 shape 校验已写入的本次输入 token 数。
    info.numMaxTokensPerRank = *numMaxTokensPerRankPtr > 0
                                   ? static_cast<uint32_t>(std::min<int64_t>(*numMaxTokensPerRankPtr, UINT32_MAX))
                                   : info.M;
    return ge::GRAPH_SUCCESS;
}

static void ReportUnsupportedMaskBuffer(const std::string &socVersion)
{
    const std::string reason = "mask_buffer requires Ascend910_93; actual SoC=" + socVersion;
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(K_OP_NAME, "mask_buffer", reason.c_str());
}

static ge::graphStatus CheckRankMaskAttr(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                         const std::string &socVersion)
{
    auto maskBuffer = context->GetOptionalInputTensor(MASK_BUFFER_INDEX);
    OP_TILING_CHECK(socVersion != "Ascend910_93" && maskBuffer != nullptr, ReportUnsupportedMaskBuffer(socVersion),
                    return GRAPH_FAILED);
    if (maskBuffer != nullptr) {
        auto maskShape = context->GetOptionalInputShape(MASK_BUFFER_INDEX);
        auto maskDesc = context->GetOptionalInputDesc(MASK_BUFFER_INDEX);
        OP_TILING_CHECK(maskShape == nullptr || maskDesc == nullptr,
                        OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "mask_buffer"), return GRAPH_FAILED);
        OP_TILING_CHECK(maskShape->GetStorageShape().GetDimNum() != ONE_DIM ||
                            maskShape->GetStorageShape().GetDim(0) != static_cast<int64_t>(info.epWorldSize),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            K_OP_NAME, "mask_buffer", Ops::Base::ToString(maskShape->GetStorageShape()).c_str(),
                            ("shape must be [ep_world_size=" + std::to_string(info.epWorldSize) + "]").c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(maskDesc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE(K_OP_NAME, "mask_buffer",
                                                  Ops::Base::ToString(maskDesc->GetDataType()).c_str(), "DT_INT32"),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckActivationAndWeightAttrs(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                                     const char *activationPtr,
                                                     const gert::TypedContinuousVector<float> *activationParamsPtr,
                                                     const int64_t *activationOutDtypePtr,
                                                     const bool *transposeWeight1Ptr, const bool *transposeWeight2Ptr,
                                                     const int64_t *weight1InterleavePtr)
{
    // 9. activation
    OP_TILING_CHECK(CheckActivationAttr(activationPtr, info.activationCode) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckActivationAttr failed."), return GRAPH_FAILED);

    // 10. activation_params
    OP_TILING_CHECK(CheckActivationParamsAttr(activationParamsPtr, info) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckActivationParamsAttr failed."), return GRAPH_FAILED);

    // 11. activation_out_dtype
    OP_TILING_CHECK(CheckActivationOutDtypeAttr(activationOutDtypePtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckActivationOutDtypeAttr failed."), return GRAPH_FAILED);
    info.activationOutDtype = activationOutDtypePtr != nullptr ? static_cast<uint32_t>(*activationOutDtypePtr)
                                                               : static_cast<uint32_t>(ge::DT_UNDEFINED);

    // 12-13. transpose_weight1/2
    OP_TILING_CHECK(CheckTransposeWeightAttr(transposeWeight1Ptr, transposeWeight2Ptr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckTransposeWeightAttr failed."), return GRAPH_FAILED);
    info.isTransposeW1 = *transposeWeight1Ptr ? 1U : 0U;
    info.isTransposeW2 = *transposeWeight2Ptr ? 1U : 0U;

    // 14. weight1_interleave
    OP_TILING_CHECK(CheckWeight1InterleaveAttr(context, weight1InterleavePtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckWeight1InterleaveAttr failed."), return GRAPH_FAILED);
    info.weight1Interleave = static_cast<uint32_t>(*weight1InterleavePtr);
    return ge::GRAPH_SUCCESS;
}

static void SetRecvRoundBudget(MegaMoeA2A3TilingData &info, const std::string &socVersion, int64_t permuteChunk)
{
    // 接收侧轮次预算（route 行粒度）：
    // A3: B = min(chunk_recv_max, max_recv_token_num)，
    //     chunk_recv_max = PERMUTE_CHUNK * EP * min(topK, expertPerRank)；
    //     recvRoundsMax = ceil(chunk_recv_max / B)，host 用于按 (chunk, round) 分配轮表。
    //     B 生效后 workspace 接收侧各区由 B 驱动（见 workspace 公式），kernel 侧 maxOutputSize
    //     语义同步变为"单轮接收预算"，超出部分由接收端轮次切分串行处理。
    // A2: 发送侧逐 chunk 执行完整 dispatch/GMM/combine 流水。
    //     B = max_recv_token_num，覆盖任意单 chunk 的路由倾斜；窗口和 workspace 逐 chunk 复用。
    //     recvRoundsMax = 1（A2 push 模型无接收侧轮次切分）。
    if (socVersion == "Ascend910_93") {
        uint64_t chunkRecvMax = static_cast<uint64_t>(permuteChunk) * info.epWorldSize *
                                static_cast<uint64_t>(std::min(info.topK, info.expertPerRank));
        info.recvRoundBudget = std::min(chunkRecvMax, info.maxRecvTokenNum);
        if (info.recvRoundBudget == 0U) {
            info.recvRoundBudget = 1U;
        }
        info.recvRoundsMax = (chunkRecvMax + info.recvRoundBudget - 1) / info.recvRoundBudget;
        OP_LOGD(K_INNER_DEBUG, "chunkRecvMax=%llu recvRoundBudget=%llu recvRoundsMax=%llu",
                static_cast<uint64_t>(chunkRecvMax), static_cast<uint64_t>(info.recvRoundBudget),
                static_cast<uint64_t>(info.recvRoundsMax));
    } else {
        // A2 发送侧 chunk：无接收侧轮次切分（push 模型逐 chunk 串行收发），单 chunk 接收行数
        // R_c <= 总接收行数 <= max_recv_token_num，故 B = max_recv_token_num（不得按 numChunks
        // 缩小，否则路由不均衡时 R_c > B 会触发 maxOutputSize 截断丢 token）。
        info.recvRoundBudget = info.maxRecvTokenNum;
        if (info.recvRoundBudget == 0U) {
            info.recvRoundBudget = 1U;
        }
        info.recvRoundsMax = 1U;
        OP_LOGD(K_INNER_DEBUG, "A2 maxRecvTokenNum=%llu recvRoundBudget=%llu",
                static_cast<uint64_t>(info.maxRecvTokenNum), static_cast<uint64_t>(info.recvRoundBudget));
    }
}

static void SetA3SplitWindowRecvBudget(MegaMoeA2A3TilingData &info, const std::string &socVersion, int64_t commChunk)
{
    SetRecvRoundBudget(info, socVersion, MOE_PERMUTE_CHUNK);
    if (info.isQuantRouting == 0U) {
        // 为按批准备的专家计数和接收轮表留出空间。
        info.recvRoundBudget -= info.recvRoundBudget / A3_BF16_RECV_METADATA_RESERVE_DIVISOR;
        const uint64_t h = info.K;
        const uint64_t i = info.N / 2;
        if (MegaMoeConfig::CompactBf16Rows(h, i)) {
            // 按原先两块 H 列接收缓冲的字节预算换算可容纳的行数。
            info.recvRoundBudget =
                std::min<uint64_t>(info.maxRecvTokenNum, info.recvRoundBudget * (2 * h) / (h + 3 * i));
        }
    } else {
        // 量化输入的行宽缩小后，用节省的空间容纳更多行，减少小尾轮。
        // 调整后的单轮接收行数仍受显式或自动接收上限约束。
        const uint64_t inputWidth = std::max<uint64_t>(info.K, info.N / 2);
        const uint64_t outputWidth = std::max<uint64_t>(info.N, info.K);
        const uint64_t liveRowBytes = inputWidth + 2 * outputWidth + 2 * sizeof(float);
        const uint64_t extra = std::min(info.recvRoundBudget / A3_QUANT_RECV_ROW_GROWTH_LIMIT_DIVISOR,
                                        info.recvRoundBudget * inputWidth / liveRowBytes);
        info.recvRoundBudget = std::min<uint64_t>(info.maxRecvTokenNum, info.recvRoundBudget + extra);
    }
    const int64_t expertPerRank = info.moeExpertNum / info.epWorldSize;
    const uint64_t routes = static_cast<uint64_t>(info.epWorldSize) * std::min<int64_t>(info.topK, expertPerRank);
    info.recvRoundsMax = (commChunk * routes + info.recvRoundBudget - 1) / info.recvRoundBudget;
}

static void LogAttrTiling(const MegaMoeA2A3TilingData &info)
{
    OP_LOGD(K_INNER_DEBUG, "moeExpertNum=%u", info.moeExpertNum);
    OP_LOGD(K_INNER_DEBUG, "epWorldSize=%u", info.epWorldSize);
    OP_LOGD(K_INNER_DEBUG, "cclBufferSize=%u", info.cclBufferSize);
    OP_LOGD(K_INNER_DEBUG, "maxRecvTokenNum=%u", info.maxRecvTokenNum);
    OP_LOGD(K_INNER_DEBUG, "dispatchQuantMode=%u", info.dispatchQuantMode);
    OP_LOGD(K_INNER_DEBUG, "dispatchQuantOutDtype=%u", info.dispatchQuantOutDtype);
    OP_LOGD(K_INNER_DEBUG, "combineQuantMode=%u", info.combineQuantMode);
    OP_LOGD(K_INNER_DEBUG, "numMaxTokensPerRank=%u", info.numMaxTokensPerRank);
    OP_LOGD(K_INNER_DEBUG, "activationCode=%u", info.activationCode);
    OP_LOGD(K_INNER_DEBUG, "activationClamp=%f", info.activationClamp);
    OP_LOGD(K_INNER_DEBUG, "activationParams1=%f", info.activationParams1);
    OP_LOGD(K_INNER_DEBUG, "activationParams2=%f", info.activationParams2);
    OP_LOGD(K_INNER_DEBUG, "activationOutDtype=%u", info.activationOutDtype);
    OP_LOGD(K_INNER_DEBUG, "transposeWeight1=%u", info.isTransposeW1);
    OP_LOGD(K_INNER_DEBUG, "transposeWeight2=%u", info.isTransposeW2);
    OP_LOGD(K_INNER_DEBUG, "weight1Interleave=%u", info.weight1Interleave);
    OP_LOGD(K_INNER_DEBUG, "worldSize=%u", info.worldSize);
}

static ge::graphStatus MegaMoeA2A3CheckAttrAndSetTiling(gert::TilingContext *context, MegaMoeA2A3TilingData &info)
{
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get operator attributes."),
                    return ge::GRAPH_FAILED);

    auto moeExpertNumPtr = attrs->GetAttrPointer<int64_t>(ATTR_MOE_EXPERT_NUM_INDEX);
    auto epWorldSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_EP_WORLD_SIZE_INDEX);
    auto cclBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_CCL_BUFFER_SIZE_INDEX);
    auto maxRecvTokenNumPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_RECV_TOKEN_NUM_INDEX);
    auto dispatchQuantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_DISPATCH_QUANT_MODE_INDEX);
    auto dispatchQuantOutDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_DISPATCH_QUANT_OUT_TYPE_INDEX);
    auto combineQuantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMBINE_QUANT_MODE_INDEX);
    auto commAlgPtr = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_COMM_ALG_INDEX));
    auto numMaxTokensPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_MAX_TOKENS_PER_RANK_INDEX);
    auto activationPtr = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_ACTIVATION_INDEX));
    auto activationParamsPtr = attrs->GetListFloat(ATTR_ACTIVATION_PARAMS_INDEX);
    auto activationOutDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_ACTIVATION_OUT_DTYPE_INDEX);
    auto transposeWeight1Ptr = attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_WEIGHT1_INDEX);
    auto transposeWeight2Ptr = attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_WEIGHT2_INDEX);
    auto weight1InterleavePtr = attrs->GetAttrPointer<int64_t>(ATTR_WEIGHT1_INTERLEAVE_INDEX);

    if (CheckExpertAndBufferAttrs(context, info, moeExpertNumPtr, epWorldSizePtr, cclBufferSizePtr,
                                  maxRecvTokenNumPtr) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckRoutingQuantAttrs(context, info, dispatchQuantModePtr, dispatchQuantOutDtypePtr, combineQuantModePtr,
                               numMaxTokensPerRankPtr) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Rank mask is an A3-only capability.
    std::string socVersion = mc2tiling::GetSocVersion(context);
    if (CheckRankMaskAttr(context, info, socVersion) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckActivationAndWeightAttrs(context, info, activationPtr, activationParamsPtr, activationOutDtypePtr,
                                      transposeWeight1Ptr, transposeWeight2Ptr,
                                      weight1InterleavePtr) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    info.worldSize = info.epWorldSize;

    LogAttrTiling(info);

    return ge::GRAPH_SUCCESS;
}

// 获取指定 DynamicInput 的 TensorList 长度
static uint32_t GetDynamicInputTensorListLen(gert::TilingContext *context, uint32_t inputIndex)
{
    uint32_t listLen = 0U;
    while (context->GetDynamicInputTensor(inputIndex, listLen) != nullptr) {
        ++listLen;
    }
    return listLen;
}

// 获取指定 DynamicInput 的有效 TensorList 长度。aclnn 会将未提供的 DynamicInput 转换为
// 单个 shape={0} 的 placeholder；tiling 需要将该 placeholder 还原为逻辑空列表。
static uint32_t GetEffectiveDynamicInputTensorListLen(gert::TilingContext *context, uint32_t inputIndex)
{
    const uint32_t listLen = GetDynamicInputTensorListLen(context, inputIndex);
    if (listLen != 1U) {
        return listLen;
    }

    const gert::StorageShape *firstTensorShape = context->GetDynamicInputShape(inputIndex, 0U);
    if (firstTensorShape != nullptr && firstTensorShape->GetStorageShape().GetDimNum() == ONE_DIM &&
        firstTensorShape->GetStorageShape().GetDim(0) == 0) {
        return 0U;
    }
    return listLen;
}

// 校验 context 输入
static ge::graphStatus CheckContextInput(gert::TilingContext *context, const gert::StorageShape *contextStorageShape)
{
    auto contextDesc = context->GetInputDesc(CONTEXT_INDEX);
    OP_TILING_CHECK(contextDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "context"), return GRAPH_FAILED);
    OP_TILING_CHECK(contextDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "context",
                                                          Ops::Base::ToString(contextDesc->GetDataType()).c_str(),
                                                          "The dtype of context must be DT_INT32."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(contextDesc->GetStorageFormat())) != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "context", Ops::Base::ToString(contextDesc->GetStorageFormat()).c_str(),
                                   "FORMAT_ND"),
        return GRAPH_FAILED);
    OP_TILING_CHECK(
        contextStorageShape->GetStorageShape().GetDimNum() != ONE_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, "context",
                                     std::to_string(contextStorageShape->GetStorageShape().GetDimNum()).c_str(), "1D"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 校验 x 输入，返回 bs 和 hiddenSize
static ge::graphStatus CheckXInput(gert::TilingContext *context, const gert::StorageShape *xStorageShape,
                                   int64_t &outBs, int64_t &outHiddenSize)
{
    OP_TILING_CHECK(xStorageShape->GetStorageShape().GetDimNum() != TWO_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        K_OP_NAME, "x", std::to_string(xStorageShape->GetStorageShape().GetDimNum()).c_str(), "2D"),
                    return GRAPH_FAILED);

    int64_t bs = xStorageShape->GetStorageShape().GetDim(0);
    int64_t hiddenSize = xStorageShape->GetStorageShape().GetDim(1);

    OP_TILING_CHECK(
        bs < MIN_BS,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            K_OP_NAME, "x", Ops::Base::ToString(xStorageShape->GetStorageShape()).c_str(), "dim0 (bs) must be >= 1"),
        return GRAPH_FAILED);
    OP_TILING_CHECK(hiddenSize < MIN_HIDDEN_SIZE || hiddenSize > MAX_HIDDEN_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_OP_NAME, "x",
                                                          Ops::Base::ToString(xStorageShape->GetStorageShape()).c_str(),
                                                          "dim1 (hidden_size) must be in [1024, 8192]"),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(hiddenSize % HIDDEN_SIZE_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_OP_NAME, "x",
                                                          Ops::Base::ToString(xStorageShape->GetStorageShape()).c_str(),
                                                          "dim1 (hidden_size) must be aligned to 512"),
                    return GRAPH_FAILED);

    auto xDesc = context->GetInputDesc(X_INDEX);
    OP_TILING_CHECK(xDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "x"), return GRAPH_FAILED);
    ge::DataType xDataType = xDesc->GetDataType();
    OP_TILING_CHECK(xDataType != ge::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "x", Ops::Base::ToString(xDataType).c_str(),
                                                          "The dtype of x must be DT_BF16."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetStorageFormat())) != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "x", Ops::Base::ToString(xDesc->GetStorageFormat()).c_str(), "FORMAT_ND"),
        return GRAPH_FAILED);

    outBs = bs;
    outHiddenSize = hiddenSize;
    return ge::GRAPH_SUCCESS;
}

// 校验 topk_ids 输入，返回 topK
static ge::graphStatus CheckTopkIdsInput(gert::TilingContext *context, const gert::StorageShape *topkIdsStorageShape,
                                         int64_t bs, int64_t &outTopK)
{
    OP_TILING_CHECK(
        topkIdsStorageShape->GetStorageShape().GetDimNum() != TWO_DIMS,
        OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, "topk_ids",
                                     std::to_string(topkIdsStorageShape->GetStorageShape().GetDimNum()).c_str(), "2D"),
        return GRAPH_FAILED);

    int64_t topkIdsDim0 = topkIdsStorageShape->GetStorageShape().GetDim(0);
    int64_t topK = topkIdsStorageShape->GetStorageShape().GetDim(1);

    OP_TILING_CHECK(
        topkIdsDim0 != bs,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            K_OP_NAME, "topk_ids, x",
            (Ops::Base::ToString(topkIdsStorageShape->GetStorageShape()) + ", x.dim0=" + std::to_string(bs)).c_str(),
            "dim0 of topk_ids must equal dim0 of x"),
        return GRAPH_FAILED);
    OP_TILING_CHECK(topK < MIN_TOPK || topK > MAX_TOPK,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        K_OP_NAME, "topk_ids", Ops::Base::ToString(topkIdsStorageShape->GetStorageShape()).c_str(),
                        "dim1 (topK) must be in [1, 16]"),
                    return GRAPH_FAILED);

    auto topkIdsDesc = context->GetInputDesc(TOPK_IDS_INDEX);
    OP_TILING_CHECK(topkIdsDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "topk_ids"), return GRAPH_FAILED);
    OP_TILING_CHECK(topkIdsDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "topk_ids",
                                                          Ops::Base::ToString(topkIdsDesc->GetDataType()).c_str(),
                                                          "The dtype of topkIds must be DT_INT32."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(topkIdsDesc->GetStorageFormat())) != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "topk_ids", Ops::Base::ToString(topkIdsDesc->GetStorageFormat()).c_str(),
                                   "FORMAT_ND"),
        return GRAPH_FAILED);

    outTopK = topK;
    return ge::GRAPH_SUCCESS;
}

// 校验 topk_weights 输入
static ge::graphStatus CheckTopkWeightsInput(gert::TilingContext *context,
                                             const gert::StorageShape *topkWeightsStorageShape, int64_t bs,
                                             int64_t topK)
{
    OP_TILING_CHECK(topkWeightsStorageShape->GetStorageShape().GetDimNum() != TWO_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        K_OP_NAME, "topk_weights",
                        std::to_string(topkWeightsStorageShape->GetStorageShape().GetDimNum()).c_str(), "2D"),
                    return GRAPH_FAILED);

    int64_t topkWeightsDim0 = topkWeightsStorageShape->GetStorageShape().GetDim(0);
    int64_t topkWeightsDim1 = topkWeightsStorageShape->GetStorageShape().GetDim(1);

    OP_TILING_CHECK(
        topkWeightsDim0 != bs,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            K_OP_NAME, "topk_weights, x",
            (Ops::Base::ToString(topkWeightsStorageShape->GetStorageShape()) + ", x.dim0=" + std::to_string(bs))
                .c_str(),
            "dim0 of topk_weights must equal dim0 of x"),
        return GRAPH_FAILED);
    OP_TILING_CHECK(
        topkWeightsDim1 != topK,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(K_OP_NAME, "topk_weights, topk_ids",
                                               (Ops::Base::ToString(topkWeightsStorageShape->GetStorageShape()) +
                                                ", topk_ids.dim1=" + std::to_string(topK))
                                                   .c_str(),
                                               "dim1 of topk_weights must equal dim1 of topk_ids"),
        return GRAPH_FAILED);

    auto topkWeightsDesc = context->GetInputDesc(TOPK_WEIGHTS_INDEX);
    OP_TILING_CHECK(topkWeightsDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "topk_weights"),
                    return GRAPH_FAILED);
    ge::DataType topkWeightsDataType = topkWeightsDesc->GetDataType();
    OP_TILING_CHECK(topkWeightsDataType != ge::DT_FLOAT && topkWeightsDataType != ge::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "topk_weights",
                                                          Ops::Base::ToString(topkWeightsDataType).c_str(),
                                                          "The dtype of topkWeights must be DT_FLOAT or DT_BF16."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(topkWeightsDesc->GetStorageFormat())) != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "topk_weights",
                                   Ops::Base::ToString(topkWeightsDesc->GetStorageFormat()).c_str(), "FORMAT_ND"),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 校验 x_active_mask 输入（可选），返回 isActiveMask
static ge::graphStatus CheckXActiveMaskInput(gert::TilingContext *context, int64_t bs, bool &outIsActiveMask)
{
    const gert::StorageShape *xActiveMaskStorageShape = context->GetOptionalInputShape(X_ACTIVE_MASK_INDEX);
    bool isActiveMask = (xActiveMaskStorageShape != nullptr);
    if (isActiveMask) {
        int64_t xActiveMaskDimNums = xActiveMaskStorageShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(xActiveMaskDimNums != ONE_DIM,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(K_OP_NAME, "x_active_mask",
                                                                 std::to_string(xActiveMaskDimNums).c_str(),
                                                                 "x_active_mask must be 1D; 2D is not supported"),
                        return GRAPH_FAILED);
        int64_t xActiveMaskDim0 = xActiveMaskStorageShape->GetStorageShape().GetDim(0);
        OP_TILING_CHECK(
            xActiveMaskDim0 != bs,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                K_OP_NAME, "x_active_mask, x",
                (Ops::Base::ToString(xActiveMaskStorageShape->GetStorageShape()) + ", x.dim0=" + std::to_string(bs))
                    .c_str(),
                "dim0 of x_active_mask must equal dim0 of x"),
            return GRAPH_FAILED);
        auto xActiveMaskDesc = context->GetOptionalInputDesc(X_ACTIVE_MASK_INDEX);
        OP_TILING_CHECK(xActiveMaskDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "x_active_mask"),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(xActiveMaskDesc->GetDataType() != ge::DT_INT8,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            K_OP_NAME, "x_active_mask", Ops::Base::ToString(xActiveMaskDesc->GetDataType()).c_str(),
                            "The dtype of xActiveMask must be DT_INT8."),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            static_cast<ge::Format>(ge::GetPrimaryFormat(xActiveMaskDesc->GetStorageFormat())) != ge::FORMAT_ND,
            OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "x_active_mask",
                                       Ops::Base::ToString(xActiveMaskDesc->GetStorageFormat()).c_str(), "FORMAT_ND"),
            return GRAPH_FAILED);
    }
    outIsActiveMask = isActiveMask;
    return ge::GRAPH_SUCCESS;
}

// 校验 weight1 动态输入，返回 N / expertPerRank / w1DataType / w1Format
static ge::graphStatus CheckWeight1Input(gert::TilingContext *context, int64_t hiddenSize, uint32_t &outN,
                                         uint32_t &outExpertPerRank, ge::DataType &outW1DataType,
                                         ge::Format &outW1Format)
{
    auto w1Tensor = context->GetDynamicInputTensor(WEIGHT1_INDEX, 0);
    OP_TILING_CHECK(w1Tensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight1"), return GRAPH_FAILED);

    auto w1Desc = context->GetDynamicInputDesc(WEIGHT1_INDEX, 0);
    OP_TILING_CHECK(w1Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight1"), return GRAPH_FAILED);
    ge::DataType w1DataType = w1Desc->GetDataType();
    OP_TILING_CHECK(w1DataType != ge::DT_BF16 && w1DataType != ge::DT_INT8 && w1DataType != ge::DT_INT4,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "weight1", Ops::Base::ToString(w1DataType).c_str(),
                                                          "The dtype of weight1 must be DT_BF16, DT_INT8 or DT_INT4."),
                    return GRAPH_FAILED);
    ge::Format w1Format = static_cast<ge::Format>(ge::GetPrimaryFormat(w1Desc->GetStorageFormat()));
    OP_TILING_CHECK(((w1Format != ge::FORMAT_ND && w1DataType == ge::DT_BF16) ||
                     (w1Format != ge::FORMAT_FRACTAL_NZ && (w1DataType == ge::DT_INT8 || w1DataType == ge::DT_INT4))),
                    OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "weight1", Ops::Base::ToString(w1Format).c_str(),
                                               "FORMAT_ND for BF16 or FORMAT_FRACTAL_NZ for INT8/INT4"),
                    return GRAPH_FAILED);

    uint32_t w1TensorDims = w1Tensor->GetOriginShape().GetDimNum();
    uint32_t N = w1Tensor->GetStorageShape().GetDim(w1TensorDims - 1);

    uint32_t expertPerRank = GetDynamicInputTensorListLen(context, WEIGHT1_INDEX);
    for (uint32_t i = 0; i < expertPerRank; i++) {
        std::string tensorName = "weight1[" + std::to_string(i) + "]";
        auto wTensorI = context->GetDynamicInputTensor(WEIGHT1_INDEX, i);
        OP_TILING_CHECK(wTensorI == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, tensorName.c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            wTensorI->GetOriginShape().GetDimNum() != TWO_DIMS,
            OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, tensorName.c_str(),
                                         std::to_string(wTensorI->GetOriginShape().GetDimNum()).c_str(), "2D"),
            return GRAPH_FAILED);
        int64_t w1IDim0 = wTensorI->GetStorageShape().GetDim(0);
        OP_TILING_CHECK(w1IDim0 != hiddenSize,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(wTensorI->GetStorageShape()).c_str(),
                            ("dim0 must equal hidden_size (" + std::to_string(hiddenSize) + ")").c_str()),
                        return GRAPH_FAILED);
    }

    outN = N;
    outExpertPerRank = expertPerRank;
    outW1DataType = w1DataType;
    outW1Format = w1Format;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckWeight2TensorShapes(gert::TilingContext *context, int64_t hiddenSize, uint32_t n2,
                                                uint32_t expertPerRank)
{
    for (uint32_t i = 0; i < expertPerRank; i++) {
        std::string tensorName = "weight2[" + std::to_string(i) + "]";
        auto wTensorI = context->GetDynamicInputTensor(WEIGHT2_INDEX, i);
        OP_TILING_CHECK(wTensorI == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, tensorName.c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            wTensorI->GetOriginShape().GetDimNum() != TWO_DIMS,
            OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, tensorName.c_str(),
                                         std::to_string(wTensorI->GetOriginShape().GetDimNum()).c_str(), "2D"),
            return GRAPH_FAILED);
        int64_t w2IDim0 = wTensorI->GetStorageShape().GetDim(0);
        int64_t w2IDim1 = wTensorI->GetStorageShape().GetDim(1);
        OP_TILING_CHECK(w2IDim0 != n2,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(wTensorI->GetStorageShape()).c_str(),
                            ("dim0 must equal intermediate_hidden (" + std::to_string(n2) + ")").c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(w2IDim1 != hiddenSize,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(wTensorI->GetStorageShape()).c_str(),
                            ("dim1 must equal hidden_size (" + std::to_string(hiddenSize) + ")").c_str()),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// 校验 weight2 动态输入，与 weight1 做交叉校验
static ge::graphStatus CheckWeight2Desc(gert::TilingContext *context, ge::DataType w1DataType, ge::Format w1Format,
                                        ge::DataType &w2DataType)
{
    auto w2Desc = context->GetDynamicInputDesc(WEIGHT2_INDEX, 0);
    OP_TILING_CHECK(w2Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight2"), return GRAPH_FAILED);
    w2DataType = w2Desc->GetDataType();
    OP_TILING_CHECK(w2DataType != ge::DT_BF16 && w2DataType != ge::DT_INT8 && w2DataType != ge::DT_INT4,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "weight2", Ops::Base::ToString(w2DataType).c_str(),
                                                          "The dtype of weight2 must be DT_BF16, DT_INT8 or DT_INT4."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        w1DataType != w2DataType,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            K_OP_NAME, "weight1, weight2",
            (std::string("[") + Ops::Base::ToString(w1DataType) + ", " + Ops::Base::ToString(w2DataType) + "]").c_str(),
            "The dtypes of weight1 and weight2 must be the same."),
        return GRAPH_FAILED);
    ge::Format w2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(w2Desc->GetStorageFormat()));
    OP_TILING_CHECK(w2Format != ge::FORMAT_ND && w2Format != ge::FORMAT_FRACTAL_NZ,
                    OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, "weight2", Ops::Base::ToString(w2Format).c_str(),
                                               "FORMAT_ND or FORMAT_FRACTAL_NZ"),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(
        w1Format != w2Format,
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            K_OP_NAME, "weight1, weight2",
            (std::string("[") + Ops::Base::ToString(w1Format) + ", " + Ops::Base::ToString(w2Format) + "]").c_str(),
            "The formats of weight1 and weight2 must be the same."),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckWeight2Input(gert::TilingContext *context, int64_t hiddenSize, uint32_t N,
                                         uint32_t expertPerRank, ge::DataType w1DataType, ge::Format w1Format,
                                         ge::DataType &outW2DataType)
{
    auto w2Tensor = context->GetDynamicInputTensor(WEIGHT2_INDEX, 0);
    OP_TILING_CHECK(w2Tensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "weight2"), return GRAPH_FAILED);

    ge::DataType w2DataType = ge::DT_UNDEFINED;
    auto status = CheckWeight2Desc(context, w1DataType, w1Format, w2DataType);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    uint32_t w2ExpertPerRank = GetDynamicInputTensorListLen(context, WEIGHT2_INDEX);
    OP_TILING_CHECK(w2ExpertPerRank != expertPerRank,
                    OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                        K_OP_NAME, "weight2, weight1",
                        (std::to_string(w2ExpertPerRank) + ", " + std::to_string(expertPerRank)).c_str(),
                        "The tensor list lengths of weight1 and weight2 must be the same."),
                    return GRAPH_FAILED);

    uint32_t n2 = N / 2;
    OP_TILING_CHECK(n2 % INTERMEDIATE_HIDDEN_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_OP_NAME, "weight2",
                                                          Ops::Base::ToString(w2Tensor->GetStorageShape()).c_str(),
                                                          "dim0 (intermediate_hidden) must be aligned to 128"),
                    return GRAPH_FAILED);

    OP_TILING_CHECK(n2 < MIN_INTERMEDIATE_HIDDEN || n2 > MAX_INTERMEDIATE_HIDDEN,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_OP_NAME, "weight2",
                                                          Ops::Base::ToString(w2Tensor->GetStorageShape()).c_str(),
                                                          "dim0 (intermediate_hidden) must be in [256, 4096]"),
                    return GRAPH_FAILED);

    status = CheckWeight2TensorShapes(context, hiddenSize, n2, expertPerRank);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    outW2DataType = w2DataType;
    return ge::GRAPH_SUCCESS;
}

// 校验 weight_scales1/weight_scales2 输入（可选），quant 权重时必选
static ge::graphStatus CheckWeightScaleInput(gert::TilingContext *context, uint32_t inputIndex, const char *inputName,
                                             uint32_t expertPerRank, int64_t dim1Expected, const char *dim1Name)
{
    auto wScaleTensor = context->GetDynamicInputTensor(inputIndex, 0);
    OP_TILING_CHECK(wScaleTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, inputName), return GRAPH_FAILED);

    auto wScaleDesc = context->GetDynamicInputDesc(inputIndex, 0);
    OP_TILING_CHECK(wScaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, inputName), return GRAPH_FAILED);
    OP_TILING_CHECK(wScaleDesc->GetDataType() != ge::DT_UINT64,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, inputName,
                                                          Ops::Base::ToString(wScaleDesc->GetDataType()).c_str(),
                                                          "The dtype must be DT_UINT64."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(static_cast<ge::Format>(ge::GetPrimaryFormat(wScaleDesc->GetStorageFormat())) != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(
                        K_OP_NAME, inputName, Ops::Base::ToString(wScaleDesc->GetStorageFormat()).c_str(), "FORMAT_ND"),
                    return GRAPH_FAILED);

    uint32_t scaleListLen = GetDynamicInputTensorListLen(context, inputIndex);

    OP_TILING_CHECK(scaleListLen != expertPerRank,
                    OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                        K_OP_NAME, (std::string(inputName) + ", weight1").c_str(),
                        (std::to_string(scaleListLen) + ", " + std::to_string(expertPerRank)).c_str(),
                        "The scale tensor list length must equal the weight1 tensor list length."),
                    return GRAPH_FAILED);
    // 多个scale tensor，逐个检查
    for (uint32_t i = 0; i < scaleListLen; i++) {
        std::string tensorName = std::string(inputName) + "[" + std::to_string(i) + "]";
        auto sTensorI = context->GetDynamicInputTensor(inputIndex, i);
        OP_TILING_CHECK(sTensorI == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, tensorName.c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            sTensorI->GetOriginShape().GetDimNum() != ONE_DIM,
            OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, tensorName.c_str(),
                                         std::to_string(sTensorI->GetOriginShape().GetDimNum()).c_str(), "1D"),
            return GRAPH_FAILED);
        const int64_t scaleDim0 = sTensorI->GetStorageShape().GetDim(0);
        OP_TILING_CHECK(
            scaleDim0 != dim1Expected,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(sTensorI->GetStorageShape()).c_str(),
                (std::string("dim0 must equal ") + dim1Name + " (" + std::to_string(dim1Expected) + ")").c_str()),
            return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// 校验 bias1/bias2 输入, 当且仅当 INT4 权重时存在 bias
static ge::graphStatus CheckBiasInput(gert::TilingContext *context, uint32_t inputIndex, const char *inputName,
                                      uint32_t expertPerRank, int64_t dim0Expected, const char *dim0Name)
{
    const gert::StorageShape *biasStorageShape = context->GetDynamicInputShape(inputIndex, 0);
    OP_TILING_CHECK(biasStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, inputName), return GRAPH_FAILED);
    auto biasTensor = context->GetDynamicInputTensor(inputIndex, 0);
    OP_TILING_CHECK(biasTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, inputName), return GRAPH_FAILED);

    auto biasDesc = context->GetDynamicInputDesc(inputIndex, 0);
    OP_TILING_CHECK(biasDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, inputName), return GRAPH_FAILED);
    OP_TILING_CHECK(
        biasDesc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            K_OP_NAME, inputName, Ops::Base::ToString(biasDesc->GetDataType()).c_str(), "The dtype must be DT_FLOAT."),
        return GRAPH_FAILED);
    OP_TILING_CHECK(static_cast<ge::Format>(ge::GetPrimaryFormat(biasDesc->GetStorageFormat())) != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, inputName,
                                               Ops::Base::ToString(biasDesc->GetStorageFormat()).c_str(), "FORMAT_ND"),
                    return GRAPH_FAILED);

    uint32_t biasListLen = GetDynamicInputTensorListLen(context, inputIndex);
    OP_TILING_CHECK(biasListLen != expertPerRank,
                    OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                        K_OP_NAME, (std::string(inputName) + ", weight1").c_str(),
                        (std::to_string(biasListLen) + ", " + std::to_string(expertPerRank)).c_str(),
                        "The bias tensor list length must equal the weight1 tensor list length."),
                    return GRAPH_FAILED);

    for (uint32_t i = 0; i < biasListLen; i++) {
        std::string tensorName = std::string(inputName) + "[" + std::to_string(i) + "]";
        auto bTensorI = context->GetDynamicInputTensor(inputIndex, i);
        OP_TILING_CHECK(bTensorI == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, tensorName.c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            bTensorI->GetOriginShape().GetDimNum() != ONE_DIM,
            OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, tensorName.c_str(),
                                         std::to_string(bTensorI->GetOriginShape().GetDimNum()).c_str(), "1D"),
            return GRAPH_FAILED);
        uint32_t bDim0 = bTensorI->GetStorageShape().GetDim(0);
        OP_TILING_CHECK(
            bDim0 != static_cast<uint32_t>(dim0Expected),
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(bTensorI->GetStorageShape()).c_str(),
                (std::string("dim0 must equal ") + dim0Name + " (" + std::to_string(dim0Expected) + ")").c_str()),
            return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSharedWeightList(gert::TilingContext *context, uint32_t inputIndex, const char *inputName,
                                             uint32_t sharedExpertNum, ge::DataType expectedDataType,
                                             ge::Format expectedFormat, int64_t expectedDim0, int64_t expectedDim1)
{
    for (uint32_t i = 0; i < sharedExpertNum; ++i) {
        std::string tensorName = std::string(inputName) + "[" + std::to_string(i) + "]";
        auto tensor = context->GetDynamicInputTensor(inputIndex, i);
        auto desc = context->GetDynamicInputDesc(inputIndex, i);
        OP_TILING_CHECK(tensor == nullptr || desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, tensorName.c_str()),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            tensor->GetOriginShape().GetDimNum() != TWO_DIMS,
            OP_LOGE_FOR_INVALID_SHAPEDIM(K_OP_NAME, tensorName.c_str(),
                                         std::to_string(tensor->GetOriginShape().GetDimNum()).c_str(), "2D"),
            return GRAPH_FAILED);
        OP_TILING_CHECK(desc->GetDataType() != expectedDataType,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, tensorName.c_str(),
                                                              Ops::Base::ToString(desc->GetDataType()).c_str(),
                                                              "The dtype must match the selected shared GMM mode."),
                        return GRAPH_FAILED);
        ge::Format format = static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat()));
        OP_TILING_CHECK(format != expectedFormat,
                        OP_LOGE_FOR_INVALID_FORMAT(K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(format).c_str(),
                                                   Ops::Base::ToString(expectedFormat).c_str()),
                        return GRAPH_FAILED);
        const auto &shape = tensor->GetStorageShape();
        OP_TILING_CHECK(
            shape.GetDim(0) != expectedDim0 || shape.GetDim(1) != expectedDim1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                K_OP_NAME, tensorName.c_str(), Ops::Base::ToString(shape).c_str(),
                ("shape must be [" + std::to_string(expectedDim0) + ", " + std::to_string(expectedDim1) + "]").c_str()),
            return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

struct SharedExpertInputCounts {
    uint32_t weight1;
    uint32_t weight2;
    uint32_t scale1;
    uint32_t scale2;
    uint32_t bias1;
    uint32_t bias2;
};

static SharedExpertInputCounts GetSharedExpertInputCounts(gert::TilingContext *context)
{
    // 使用逻辑长度：aclnn 为未提供的 DynamicInput 创建的 shape={0} placeholder 不代表共享专家。
    return {
        GetEffectiveDynamicInputTensorListLen(context, SHARED_WEIGHT1_INDEX),
        GetEffectiveDynamicInputTensorListLen(context, SHARED_WEIGHT2_INDEX),
        GetEffectiveDynamicInputTensorListLen(context, SHARED_WEIGHT_SCALES1_INDEX),
        GetEffectiveDynamicInputTensorListLen(context, SHARED_WEIGHT_SCALES2_INDEX),
        GetEffectiveDynamicInputTensorListLen(context, SHARED_BIAS1_INDEX),
        GetEffectiveDynamicInputTensorListLen(context, SHARED_BIAS2_INDEX),
    };
}

static ge::graphStatus CheckSharedInputCounts(const SharedExpertInputCounts &counts)
{
    OP_TILING_CHECK(counts.weight1 != counts.weight2,
                    OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                        K_OP_NAME, "shared_weight1, shared_weight2",
                        (std::to_string(counts.weight1) + ", " + std::to_string(counts.weight2)).c_str(),
                        "The shared weight tensor list lengths must be the same."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(counts.weight1 > MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM,
                    OP_LOGE_FOR_INVALID_TENSORNUM(K_OP_NAME, "shared_weight1", counts.weight1, "in [0, 2]"),
                    return GRAPH_FAILED);

    if (counts.weight1 == 0U) {
        OP_TILING_CHECK(counts.scale1 != 0U || counts.scale2 != 0U || counts.bias1 != 0U || counts.bias2 != 0U,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "shared expert scales/biases", "present",
                                                              "shared weights must be provided first"),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSharedGateWeight(gert::TilingContext *context, ge::DataType routedWeightDataType,
                                             ge::Format routedWeightFormat, uint32_t &n, ge::DataType &weightDataType,
                                             ge::Format &weightFormat)
{
    const std::string socVersion = mc2tiling::GetSocVersion(context);
    const bool isA3 = socVersion == "Ascend910_93";
    const bool isA2 = socVersion == "Ascend910B";
    OP_TILING_CHECK(!isA3 && !isA2,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        K_OP_NAME, "soc_version", socVersion.c_str(),
                        "Shared experts are supported only on Ascend910B and Ascend910_93 for Arch22."),
                    return GRAPH_FAILED);

    const auto sharedW1Desc = context->GetDynamicInputDesc(SHARED_WEIGHT1_INDEX, 0);
    const auto sharedW1Shape = context->GetDynamicInputShape(SHARED_WEIGHT1_INDEX, 0);
    OP_TILING_CHECK(
        sharedW1Desc == nullptr || sharedW1Shape == nullptr || sharedW1Shape->GetStorageShape().GetDimNum() != TWO_DIMS,
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char *>{"opName", "reason"}),
                                  (std::vector<const char *>{K_OP_NAME, "Shared weight1 must be a 2D expert tensor."})),
        return GRAPH_FAILED);
    weightDataType = sharedW1Desc->GetDataType();
    weightFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(sharedW1Desc->GetStorageFormat()));
    OP_TILING_CHECK(
        weightFormat != routedWeightFormat,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char *>{"opName", "reason"}),
            (std::vector<const char *>{K_OP_NAME, "Shared/routed weight formats must match; dtype and I may differ."})),
        return GRAPH_FAILED);
    const int64_t sharedN = sharedW1Shape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(sharedN < 2 * MIN_INTERMEDIATE_HIDDEN || sharedN % (2 * INTERMEDIATE_HIDDEN_ALIGN) != 0,
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char *>{"opName", "reason"}),
                        (std::vector<const char *>{K_OP_NAME, "Shared I must be >= 256 and aligned to 128."})),
                    return GRAPH_FAILED);
    n = static_cast<uint32_t>(sharedN);
    OP_TILING_CHECK(
        weightDataType != ge::DT_BF16 && weightDataType != ge::DT_INT8 && weightDataType != ge::DT_INT4,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "shared_weight1", Ops::Base::ToString(weightDataType).c_str(),
                                              "Arch22 shared experts support DT_BF16, DT_INT8 and DT_INT4 only."),
        return GRAPH_FAILED);
    // A2 always runs the shared FFN as the independent serial stage, and currently
    // supports only W4A8 routing (INT4 or packed INT32) with a W8A8 shared FFN.
    if (isA2) {
        const bool routedIsW4 = routedWeightDataType == ge::DT_INT4 || routedWeightDataType == ge::DT_INT32;
        OP_TILING_CHECK(!routedIsW4 || weightDataType != ge::DT_INT8,
                        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                            K_OP_NAME, "weight1 and shared_weight1",
                            Ops::Base::ToString(routedWeightDataType) + " and " + Ops::Base::ToString(weightDataType),
                            "Ascend910B (" + socVersion +
                                ") supports only W4A8 routing (weight1 DT_INT4 or DT_INT32) with a W8A8 shared FFN "
                                "(shared_weight1 DT_INT8)."),
                        return GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSharedDownWeight(gert::TilingContext *context, ge::DataType routedWeightDataType,
                                             ge::DataType weightDataType, ge::Format weightFormat, bool &mixedInt8Bf16,
                                             ge::Format &sharedW2Format)
{
    auto sharedW2Desc = context->GetDynamicInputDesc(SHARED_WEIGHT2_INDEX, 0);
    OP_TILING_CHECK(sharedW2Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "shared_weight2"),
                    return GRAPH_FAILED);
    mixedInt8Bf16 = weightDataType == ge::DT_INT8 && sharedW2Desc->GetDataType() == ge::DT_BF16;
    OP_TILING_CHECK(
        mixedInt8Bf16 && routedWeightDataType != ge::DT_INT8,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char *>{"opName", "reason"}),
            (std::vector<const char *>{K_OP_NAME, "Legacy INT8/BF16 shared mixed pair requires INT8 routing."})),
        return GRAPH_FAILED);
    sharedW2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(sharedW2Desc->GetStorageFormat()));
    // A3 mixed GMM2 accepts native BF16 ND as well as the legacy BF16 NZ.
    // Other modes (including A2) retain their existing format contract.
    const bool mixedNd = mixedInt8Bf16 && mc2tiling::GetSocVersion(context) == "Ascend910_93" &&
                         weightFormat == ge::FORMAT_FRACTAL_NZ && sharedW2Format == ge::FORMAT_ND;
    OP_TILING_CHECK(
        sharedW2Format != weightFormat && !mixedNd,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char *>{"opName", "reason"}),
            (std::vector<const char *>{K_OP_NAME, "Only A3 INT8/BF16 shared experts allow NZ gateup with ND down."})),
        return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSharedScalesAndBiases(gert::TilingContext *context, uint32_t n, int64_t hiddenSize,
                                                  const SharedExpertInputCounts &counts, bool isQuantized, bool isW4A8,
                                                  bool mixedInt8Bf16)
{
    const uint32_t expectedScale2Num = mixedInt8Bf16 ? 0U : counts.weight1;
    if (isQuantized) {
        OP_TILING_CHECK(counts.scale1 != counts.weight1 || counts.scale2 != expectedScale2Num,
                        OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                            K_OP_NAME, "shared_weight_scales1/shared_weight_scales2, shared_weight1",
                            (std::to_string(counts.scale1) + "/" + std::to_string(counts.scale2) + ", " +
                             std::to_string(counts.weight1))
                                .c_str(),
                            "Each quantized shared GMM requires scales; BF16 shared GMM2 must not have scales."),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(CheckWeightScaleInput(context, SHARED_WEIGHT_SCALES1_INDEX, "shared_weight_scales1",
                                              counts.weight1, n, "N") != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Check shared_weight_scales1 failed."),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            !mixedInt8Bf16 && CheckWeightScaleInput(context, SHARED_WEIGHT_SCALES2_INDEX, "shared_weight_scales2",
                                                    counts.weight1, hiddenSize, "hidden_size") != ge::GRAPH_SUCCESS,
            OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Check shared_weight_scales2 failed."), return GRAPH_FAILED);
    } else {
        OP_TILING_CHECK(counts.scale1 != 0U || counts.scale2 != 0U,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "shared expert scales", "present",
                                                              "BF16 shared experts do not use scales"),
                        return GRAPH_FAILED);
    }

    if (isW4A8) {
        OP_TILING_CHECK(counts.bias1 != counts.weight1 || counts.bias2 != counts.weight1,
                        OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                            K_OP_NAME, "shared_bias1/shared_bias2, shared_weight1",
                            (std::to_string(counts.bias1) + "/" + std::to_string(counts.bias2) + ", " +
                             std::to_string(counts.weight1))
                                .c_str(),
                            "INT4 shared experts require one bias tensor per shared expert."),
                        return GRAPH_FAILED);
        OP_TILING_CHECK(
            CheckBiasInput(context, SHARED_BIAS1_INDEX, "shared_bias1", counts.weight1, n, "N") != ge::GRAPH_SUCCESS,
            OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Check shared_bias1 failed."), return GRAPH_FAILED);
        OP_TILING_CHECK(CheckBiasInput(context, SHARED_BIAS2_INDEX, "shared_bias2", counts.weight1, hiddenSize,
                                       "hidden_size") != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Check shared_bias2 failed."), return GRAPH_FAILED);
    } else {
        OP_TILING_CHECK(counts.bias1 != 0U || counts.bias2 != 0U,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "shared expert biases", "present",
                                                              "Bias is supported only for INT4 shared experts"),
                        return GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSharedExpertInputs(gert::TilingContext *context, int64_t hiddenSize, uint32_t &n,
                                               ge::DataType routedWeightDataType, ge::Format routedWeightFormat,
                                               uint32_t &sharedExpertNum, uint32_t &sharedGmm2Bf16,
                                               uint32_t &sharedIsQuant, uint32_t &sharedIsW4A8)
{
    sharedGmm2Bf16 = 0U;
    const auto counts = GetSharedExpertInputCounts(context);
    if (CheckSharedInputCounts(counts) != ge::GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (counts.weight1 == 0U) {
        sharedExpertNum = 0U;
        return ge::GRAPH_SUCCESS;
    }

    ge::DataType weightDataType;
    ge::Format weightFormat;
    if (CheckSharedGateWeight(context, routedWeightDataType, routedWeightFormat, n, weightDataType, weightFormat) !=
        ge::GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    const bool isQuantized = weightDataType == ge::DT_INT8 || weightDataType == ge::DT_INT4;
    const bool isW4A8 = weightDataType == ge::DT_INT4;
    sharedIsQuant = isQuantized ? 1U : 0U;
    sharedIsW4A8 = isW4A8 ? 1U : 0U;
    bool mixedInt8Bf16;
    ge::Format sharedW2Format;
    if (CheckSharedDownWeight(context, routedWeightDataType, weightDataType, weightFormat, mixedInt8Bf16,
                              sharedW2Format) != ge::GRAPH_SUCCESS ||
        CheckSharedScalesAndBiases(context, n, hiddenSize, counts, isQuantized, isW4A8, mixedInt8Bf16) !=
            ge::GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    OP_TILING_CHECK(CheckSharedWeightList(context, SHARED_WEIGHT1_INDEX, "shared_weight1", counts.weight1,
                                          weightDataType, weightFormat, hiddenSize, n) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Check shared_weight1 failed."), return GRAPH_FAILED);
    OP_TILING_CHECK(CheckSharedWeightList(context, SHARED_WEIGHT2_INDEX, "shared_weight2", counts.weight2,
                                          mixedInt8Bf16 ? ge::DT_BF16 : weightDataType, sharedW2Format, n / 2,
                                          hiddenSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Check shared_weight2 failed."), return GRAPH_FAILED);

    sharedExpertNum = counts.weight1;
    sharedGmm2Bf16 = mixedInt8Bf16 ? 1U : 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckWeightScalesForType(gert::TilingContext *context, ge::DataType w1DataType,
                                                uint32_t expertPerRank, uint32_t N, int64_t hiddenSize)
{
    // ==================== 量化权重必须提供 scale 校验 ====================
    // 当 weight1 和 weight2 的类型都为 INT8 或 INT4 时，GMM1/GMM2 需要进行反量化
    // 此时 weight_scales1/weight_scales2 必须存在
    if (w1DataType == ge::DT_INT8 || w1DataType == ge::DT_INT4) {
        // ==================== 8. weight_scales1 输入校验（可选） ====================
        // weight_scales1：可选输入，weight1/weight2 为 INT8 或 INT4 时需要，GMM1 反量化参数
        // 支持两种场景：
        //   1. 传入一个 TensorList，list 包含一个 2 维 tensor，shape 为 (num_experts_per_rank, N)
        //   2. 传入一个 TensorList，list 包含 num_experts_per_rank 个 tensor，每个 tensor 的 shape 为 (N,)
        OP_TILING_CHECK(CheckWeightScaleInput(context, WEIGHT_SCALES1_INDEX, "weight_scales1", expertPerRank, N, "N") !=
                            ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckWeightScaleInput for weight_scales1 failed."),
                        return GRAPH_FAILED);

        // ==================== 9. weight_scales2 输入校验（可选） ====================
        // weight_scales2：可选输入，weight1/weight2 为 INT8 或 INT4 时需要，GMM2 反量化参数
        // 支持两种场景：
        //   1. 传入一个 TensorList，list 包含一个 2 维 tensor，shape 为 (num_experts_per_rank, hidden_size)
        //   2. 传入一个 TensorList，list 包含 num_experts_per_rank 个 tensor，
        //      每个 tensor 的 shape 为 (hidden_size,)
        OP_TILING_CHECK(CheckWeightScaleInput(context, WEIGHT_SCALES2_INDEX, "weight_scales2", expertPerRank,
                                              hiddenSize, "hidden_size") != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckWeightScaleInput for weight_scales2 failed."),
                        return GRAPH_FAILED);
    } else {
        const bool hasWeight1Scale = GetEffectiveDynamicInputTensorListLen(context, WEIGHT_SCALES1_INDEX) > 0U;
        const bool hasWeight2Scale = GetEffectiveDynamicInputTensorListLen(context, WEIGHT_SCALES2_INDEX) > 0U;
        OP_TILING_CHECK(hasWeight1Scale || hasWeight2Scale,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            K_OP_NAME, "weight_scales1/weight_scales2", "present",
                            "weight scales are supported only when weight1/weight2 is INT8 or INT4"),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckBiasForType(gert::TilingContext *context, ge::DataType w1DataType, uint32_t expertPerRank,
                                        uint32_t N, int64_t hiddenSize)
{
    if (w1DataType == ge::DT_INT4) {
        // ==================== 10. bias1 输入校验 ====================
        // 当 weight1 和 weight2 数据类型都为 INT4 时，bias1 必须存在
        OP_TILING_CHECK(CheckBiasInput(context, BIAS1_INDEX, "bias1", expertPerRank, N, "N") != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckBiasInput for bias1 failed."), return GRAPH_FAILED);

        // ==================== 11. bias2 输入校验 ====================
        // 当 weight1 和 weight2 数据类型都为 INT4 时，bias2 必须存在
        OP_TILING_CHECK(
            CheckBiasInput(context, BIAS2_INDEX, "bias2", expertPerRank, hiddenSize, "hiddenSize") != ge::GRAPH_SUCCESS,
            OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckBiasInput for bias2 failed."), return GRAPH_FAILED);
    } else {
        const bool hasBias1 = GetEffectiveDynamicInputTensorListLen(context, BIAS1_INDEX) > 0U;
        const bool hasBias2 = GetEffectiveDynamicInputTensorListLen(context, BIAS2_INDEX) > 0U;
        OP_TILING_CHECK(hasBias1 || hasBias2,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "bias1/bias2", "present",
                                                              "bias is supported only when weight1/weight2 is INT4"),
                        return GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRoutingInputShapes(gert::TilingContext *context, int64_t &bs, int64_t &hiddenSize,
                                               int64_t &topK)
{
    // ==================== 1. 输入张量非空校验 ====================
    const gert::StorageShape *contextStorageShape = context->GetInputShape(CONTEXT_INDEX);
    const gert::StorageShape *xStorageShape = context->GetInputShape(X_INDEX);
    const gert::StorageShape *topkIdsStorageShape = context->GetInputShape(TOPK_IDS_INDEX);
    const gert::StorageShape *topkWeightsStorageShape = context->GetInputShape(TOPK_WEIGHTS_INDEX);
    OP_TILING_CHECK(contextStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "context"),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(xStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "x"), return GRAPH_FAILED);
    OP_TILING_CHECK(topkIdsStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "topk_ids"),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(topkWeightsStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "topk_weights"),
                    return GRAPH_FAILED);

    // ==================== 2. context 输入校验 ====================
    OP_TILING_CHECK(CheckContextInput(context, contextStorageShape) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckContextInput failed."), return GRAPH_FAILED);

    // ==================== 3. x 输入校验 ====================
    OP_TILING_CHECK(CheckXInput(context, xStorageShape, bs, hiddenSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckXInput failed."), return GRAPH_FAILED);

    // ==================== 4. topk_ids 输入校验 ====================
    OP_TILING_CHECK(CheckTopkIdsInput(context, topkIdsStorageShape, bs, topK) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckTopkIdsInput failed."), return GRAPH_FAILED);

    // ==================== 5. topk_weights 输入校验 ====================
    OP_TILING_CHECK(CheckTopkWeightsInput(context, topkWeightsStorageShape, bs, topK) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckTopkWeightsInput failed."), return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckWeightInputShapes(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                              int64_t hiddenSize, uint32_t &N, uint32_t &expertPerRank,
                                              ge::DataType &w1DataType, ge::Format &w1Format)
{
    // ==================== 6. weight1 输入校验 ====================
    OP_TILING_CHECK(CheckWeight1Input(context, hiddenSize, N, expertPerRank, w1DataType, w1Format) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckWeight1Input failed."), return GRAPH_FAILED);

    info.isQuantRouting = (w1DataType == ge::DT_FLOAT16 || w1DataType == ge::DT_BF16) ? 0U : 1U;
    info.isW4A8 = (w1DataType == ge::DT_INT32 || w1DataType == ge::DT_INT4) ? 1U : 0U;

    // expertPerRank 范围校验
    OP_TILING_CHECK(expertPerRank < MIN_EXPERT_PER_RANK || expertPerRank > MAX_EXPERT_PER_RANK,
                    OP_LOGE_FOR_INVALID_TENSORNUM(K_OP_NAME, "weight1", expertPerRank, "in [1, 128]"),
                    return GRAPH_FAILED);

    // ==================== 7. weight2 输入校验 ====================
    ge::DataType w2DataType = ge::DT_UNDEFINED;
    OP_TILING_CHECK(
        CheckWeight2Input(context, hiddenSize, N, expertPerRank, w1DataType, w1Format, w2DataType) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckWeight2Input failed."), return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MegaMoeA2A3CheckShapeAndSetTiling(gert::TilingContext *context, MegaMoeA2A3TilingData &info)
{
    int64_t bs = 0;
    int64_t hiddenSize = 0;
    int64_t topK = 0;
    if (CheckRoutingInputShapes(context, bs, hiddenSize, topK) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    uint32_t N = 0;
    uint32_t expertPerRank = 0;
    ge::DataType w1DataType = ge::DT_UNDEFINED;
    ge::Format w1Format = ge::FORMAT_RESERVED;
    if (CheckWeightInputShapes(context, info, hiddenSize, N, expertPerRank, w1DataType, w1Format) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckWeightScalesForType(context, w1DataType, expertPerRank, N, hiddenSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckBiasForType(context, w1DataType, expertPerRank, N, hiddenSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // ==================== 12. x_active_mask 输入校验（可选） ====================
    bool isActiveMask = false;
    OP_TILING_CHECK(CheckXActiveMaskInput(context, bs, isActiveMask) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckXActiveMaskInput failed."), return GRAPH_FAILED);

    // ==================== 13. scales 输入校验（可选，预留） ====================
    const gert::StorageShape *scalesStorageShape = context->GetOptionalInputShape(SCALES_INDEX);
    OP_TILING_CHECK(scalesStorageShape != nullptr, OP_LOGE_FOR_INVALID_VALUE(K_OP_NAME, "scales", "not null", "null"),
                    return GRAPH_FAILED);

    // ==================== 14. shared expert 输入校验 ====================
    uint32_t sharedExpertNum = 0U;
    info.sharedN = N;
    OP_TILING_CHECK(
        CheckSharedExpertInputs(context, hiddenSize, info.sharedN, w1DataType, w1Format, sharedExpertNum,
                                info.sharedGmm2Bf16, info.sharedIsQuant, info.sharedIsW4A8) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "CheckSharedExpertInputs failed."), return GRAPH_FAILED);

    // ==================== 15. 设置 tiling data ====================
    info.M = static_cast<uint32_t>(bs);
    info.N = N;
    info.K = static_cast<uint32_t>(hiddenSize);
    info.expertPerRank = expertPerRank;
    info.topK = static_cast<uint32_t>(topK);
    info.listLen = expertPerRank;
    info.sharedExpertNum = sharedExpertNum;

    OP_LOGD(K_INNER_DEBUG, "bs=%u", info.M);
    OP_LOGD(K_INNER_DEBUG, "K=%u", info.K);
    OP_LOGD(K_INNER_DEBUG, "N=%u", info.N);
    OP_LOGD(K_INNER_DEBUG, "expertPerRank=%u", info.expertPerRank);
    OP_LOGD(K_INNER_DEBUG, "topK=%u", info.topK);
    OP_LOGD(K_INNER_DEBUG, "listLen=%u", info.listLen);
    OP_LOGD(K_INNER_DEBUG, "sharedExpertNum=%u", info.sharedExpertNum);
    OP_LOGD(K_INNER_DEBUG, "isActiveMask=%d", static_cast<int>(isActiveMask));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MegaMoeA2A3GetPlatformInfoAndSetTiling(gert::TilingContext *context, MegaMoeA2A3TilingData &info)
{
    auto *platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get platform info."),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK(aivNum == 0U, OP_LOGE_FOR_INVALID_VALUE(K_OP_NAME, "aivNum", "0", "greater than 0"),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_TILING_CHECK(ubSize == 0U, OP_LOGE_FOR_INVALID_VALUE(K_OP_NAME, "ubSize", "0", "greater than 0"),
                    return ge::GRAPH_FAILED);
    info.aivNum = aivNum;
    info.totalUbSize = ubSize;

    OP_LOGD(K_INNER_DEBUG, "aivNum=%d", info.aivNum);
    OP_LOGD(K_INNER_DEBUG, "ubSize=%lu", info.totalUbSize);

    return ge::GRAPH_SUCCESS;
}

// 表示通信亲和内存布局算法，当前版本仅支持 ""。
static ge::graphStatus MegaMoeA2A3CommAlg(const gert::TilingContext *context)
{
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get operator attributes."),
                    return ge::GRAPH_FAILED);
    auto commAlg = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_COMM_ALG_INDEX));
    OP_TILING_CHECK(commAlg == nullptr, OP_LOGE_WITH_INVALID_INPUT(K_OP_NAME, "comm_alg"), return ge::GRAPH_FAILED);

    if (strlen(commAlg) > 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "comm_alg", commAlg, "empty string");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MegaMoeA2A3CheckHcclBuffSize(const gert::TilingContext *context, MegaMoeA2A3TilingData &info)
{
    const char *nodeName = K_INNER_DEBUG;
    // info.cclBufferSize是winIn和winOut空间之和（两者相等），这里只通过winIn校验
    int64_t cclBufferSize = info.cclBufferSize / 2;
    OP_LOGD(nodeName, "cclBufferSize = %ld Bytes (%ld MB).", cclBufferSize,
            ops::CeilDiv(cclBufferSize, static_cast<int64_t>(MB_SIZE)));

    int64_t h = info.K;
    int64_t maxRecvTokenNum = info.maxRecvTokenNum;
    int64_t epWorldSize = info.epWorldSize;
    int64_t expertPerRank = info.moeExpertNum / epWorldSize;
    bool isQuantRouting = (info.isQuantRouting != 0U);
    bool isW4A8 = (info.isW4A8 != 0U);

    std::string socVersion = mc2tiling::GetSocVersion(context);
    bool isA3 = (socVersion == "Ascend910_93");
    bool useBatchedDispatch = CanUseBatchedDispatch(context, info, isA3 ? SOC_ASCEND910_93 : SOC_ASCEND910B);
    // Rollback switch: MEGA_MOE_DISABLE_BATCHED_DISPATCH=1 keeps the legacy dispatch on this build (A2 W4A8 only).
    if (useBatchedDispatch && !isA3 && isW4A8 && MegaMoeConfig::BatchedDispatchDisabledByEnv()) {
        useBatchedDispatch = false;
    }
    info.useBatchedDispatch = useBatchedDispatch ? 1U : 0U;
    info.permuteChunkTokens =
        static_cast<uint32_t>(SelectPermuteChunkTokens(useBatchedDispatch, isA3, isW4A8, static_cast<int64_t>(info.M)));
    OP_LOGD(nodeName, "useBatchedDispatch=%u permuteChunkTokens=%u", info.useBatchedDispatch, info.permuteChunkTokens);

    const bool useA3SplitWindows = isA3 && info.useBatchedDispatch;
    // A2 按内核的发送批长校验，A3 双窗口按独立的 2K 通信批长校验。
    const int64_t permuteChunk =
        isA3 ? (useA3SplitWindows ? MegaMoeConfig::A3_COMM_CHUNK : MOE_PERMUTE_CHUNK) : GetStoredPermuteChunk(info);
    if (useA3SplitWindows) {
        SetA3SplitWindowRecvBudget(info, socVersion, permuteChunk);
    }
    // 通信窗口按发送批长校验，接收 workspace 按单轮预算另算。
    int64_t leastCclBufferSize = CalcLeastCclBufferSize(
        maxRecvTokenNum, h, epWorldSize, expertPerRank, isQuantRouting, isW4A8, isA3, static_cast<int64_t>(info.M),
        static_cast<int64_t>(info.topK), permuteChunk, useA3SplitWindows);

    if (isA3) {
        const int64_t compactIndexBufferSize = ConfigureA3CompactIndexWindow(info, cclBufferSize);
        // 双窗口已选中 CompactIndex 时，按该布局的实际容量校验。
        if (useA3SplitWindows && info.compactIndexLayout.indexStride != 0U) {
            leastCclBufferSize = compactIndexBufferSize;
        } else if (!useA3SplitWindows && compactIndexBufferSize > 0) {
            leastCclBufferSize = std::min(leastCclBufferSize, compactIndexBufferSize);
        }
        const auto *recvCapacity = context->GetAttrs()->GetAttrPointer<int64_t>(ATTR_MAX_RECV_TOKEN_NUM_INDEX);
        if (info.compactIndexLayout.indexStride != 0U && *recvCapacity == 0) {
            info.maxRecvTokenNum = static_cast<uint64_t>(info.numMaxTokensPerRank) * epWorldSize *
                                   std::min<int64_t>(info.topK, expertPerRank);
        }
    }
    // 普通路径先处理 CompactIndex 的自动接收上限，再计算单轮预算。
    if (!useA3SplitWindows) {
        SetRecvRoundBudget(info, socVersion, permuteChunk);
    }
    int64_t leastTotalCclBufferSize = leastCclBufferSize * 2;
    OP_TILING_CHECK(cclBufferSize < leastCclBufferSize,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        K_OP_NAME, "ccl_buffer_size", std::to_string(info.cclBufferSize).c_str(),
                        (">= " + std::to_string(leastTotalCclBufferSize) + " Bytes (suggest at least " +
                         std::to_string(ops::CeilDiv(leastTotalCclBufferSize, static_cast<int64_t>(MB_SIZE))) +
                         " MB; max_recv_token_num=" + std::to_string(maxRecvTokenNum) +
                         ", hidden_size=" + std::to_string(h) + ", ep_world_size=" + std::to_string(epWorldSize) +
                         ", expert_per_rank=" + std::to_string(expertPerRank) + ")")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    OP_LOGD(nodeName, "cclBufferSize is %ld, leastCclBufferSize is %ld", cclBufferSize, leastCclBufferSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckYOutput(gert::TilingContext *context, const MegaMoeA2A3TilingData &info)
{
    // ==================== 1. y 输出校验 ====================
    const gert::StorageShape *yStorageShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_TILING_CHECK(yStorageShape == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get output y shape."),
                    return GRAPH_FAILED);

    // 维度数校验：必须为 2 维
    OP_TILING_CHECK(yStorageShape->GetStorageShape().GetDimNum() != TWO_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        K_OP_NAME, "y", std::to_string(yStorageShape->GetStorageShape().GetDimNum()).c_str(), "2D"),
                    return GRAPH_FAILED);

    int64_t yDim0 = yStorageShape->GetStorageShape().GetDim(0);
    int64_t yDim1 = yStorageShape->GetStorageShape().GetDim(1);

    // Shape 一致性校验：y 的 shape 应该与 x 的 shape 一致 [M, K]
    OP_TILING_CHECK(yDim0 != static_cast<int64_t>(info.M),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        K_OP_NAME, "y", Ops::Base::ToString(yStorageShape->GetStorageShape()).c_str(),
                        ("dim0 must equal M (" + std::to_string(info.M) + ")").c_str()),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(yDim1 != static_cast<int64_t>(info.K),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        K_OP_NAME, "y", Ops::Base::ToString(yStorageShape->GetStorageShape()).c_str(),
                        ("dim1 must equal K (" + std::to_string(info.K) + ")").c_str()),
                    return GRAPH_FAILED);

    // 数据类型校验
    auto yDesc = context->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_TILING_CHECK(yDesc == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get output y descriptor."),
                    return GRAPH_FAILED);
    ge::DataType yDataType = yDesc->GetDataType();
    OP_TILING_CHECK(yDataType != ge::DT_FLOAT16 && yDataType != ge::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_OP_NAME, "y", Ops::Base::ToString(yDataType).c_str(),
                                                          "The dtype of y must be DT_FLOAT16 or DT_BF16."),
                    return GRAPH_FAILED);

    OP_LOGD(K_INNER_DEBUG, "y dim0 = %ld", yDim0);
    OP_LOGD(K_INNER_DEBUG, "y dim1 = %ld", yDim1);
    OP_LOGD(K_INNER_DEBUG, "y dataType = %d", static_cast<int>(yDataType));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckExpertTokenNumsOutput(gert::TilingContext *context, const MegaMoeA2A3TilingData &info)
{
    // ==================== 2. expert_token_nums 输出校验 ====================
    const gert::StorageShape *expertTokenNumsStorageShape = context->GetOutputShape(OUTPUT_EXPERT_TOKEN_NUMS_INDEX);
    OP_TILING_CHECK(expertTokenNumsStorageShape == nullptr,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get output expert_token_nums shape."),
                    return GRAPH_FAILED);

    // 维度数校验：必须为 1 维
    OP_TILING_CHECK(expertTokenNumsStorageShape->GetStorageShape().GetDimNum() != ONE_DIM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        K_OP_NAME, "expert_token_nums",
                        std::to_string(expertTokenNumsStorageShape->GetStorageShape().GetDimNum()).c_str(), "1D"),
                    return GRAPH_FAILED);

    int64_t expertTokenNumsDim0 = expertTokenNumsStorageShape->GetStorageShape().GetDim(0);

    // Shape 校验：expert_token_nums 的 dim0 应该等于 expertPerRank（本卡专家数量）
    OP_TILING_CHECK(
        expertTokenNumsDim0 != static_cast<int64_t>(info.expertPerRank),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            K_OP_NAME, "expert_token_nums", Ops::Base::ToString(expertTokenNumsStorageShape->GetStorageShape()).c_str(),
            ("dim0 must equal expert_per_rank (" + std::to_string(info.expertPerRank) + ")").c_str()),
        return GRAPH_FAILED);

    // 数据类型校验
    auto expertTokenNumsDesc = context->GetOutputDesc(OUTPUT_EXPERT_TOKEN_NUMS_INDEX);
    OP_TILING_CHECK(expertTokenNumsDesc == nullptr,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get output expert_token_nums descriptor."),
                    return GRAPH_FAILED);
    OP_TILING_CHECK(expertTokenNumsDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        K_OP_NAME, "expert_token_nums", Ops::Base::ToString(expertTokenNumsDesc->GetDataType()).c_str(),
                        "The dtype of expertTokenNums must be DT_INT32."),
                    return GRAPH_FAILED);

    OP_LOGD(K_INNER_DEBUG, "expert_token_nums dim0 = %ld", expertTokenNumsDim0);
    OP_LOGD(K_INNER_DEBUG, "expert_token_nums dataType = %d", static_cast<int>(expertTokenNumsDesc->GetDataType()));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MegaMoeA2A3CheckOutputTensor(gert::TilingContext *context, const MegaMoeA2A3TilingData &info)
{
    auto status = CheckYOutput(context, info);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    return CheckExpertTokenNumsOutput(context, info);
}

static ge::graphStatus CheckAndSetCommonTiling(gert::TilingContext *context, MegaMoeA2A3TilingData &info)
{
    OP_TILING_CHECK(MegaMoeA2A3GetPlatformInfoAndSetTiling(context, info) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "MegaMoeA2A3 GetPlatformInfoAndSetTiling Failed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(MegaMoeA2A3CommAlg(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "MegaMoeA2A3 CheckCommAlg Failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(MegaMoeA2A3CheckShapeAndSetTiling(context, info) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "MegaMoeA2A3 CheckShapeAndSetTiling Failed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(MegaMoeA2A3CheckAttrAndSetTiling(context, info) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "MegaMoeA2A3 CheckAttrAndSetTiling Failed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(MegaMoeA2A3CheckOutputTensor(context, info) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "MegaMoeA2A3 CheckOutputTensor Failed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(MegaMoeA2A3CheckHcclBuffSize(context, info) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "MegaMoeA2A3 CheckHcclBuffSize Failed"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetMegaMoeTilingKey(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                           uint32_t &archCode)
{
    // 3. set tiling key
    uint32_t quantMode = info.isQuantRouting != 0U ? MEGA_MOE_QUANT_MODE_PER_TOKEN : MEGA_MOE_QUANT_MODE_NO_QUANT;
    uint32_t quantOutType = MEGA_MOE_QUANT_OUT_TYPE_UNDEFINED;
    if (info.dispatchQuantOutDtype == static_cast<int32_t>(ge::DT_INT8)) {
        quantOutType = MEGA_MOE_QUANT_OUT_TYPE_INT8;
    }
    if (quantMode == MEGA_MOE_QUANT_MODE_NO_QUANT) {
        OP_TILING_CHECK(quantOutType != MEGA_MOE_QUANT_OUT_TYPE_UNDEFINED,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "dispatch_quant_out_dtype",
                                                              std::to_string(info.dispatchQuantOutDtype).c_str(),
                                                              "DT_UNDEFINED in non-quant mode"),
                        return ge::GRAPH_FAILED);
    } else {
        OP_TILING_CHECK(quantOutType != MEGA_MOE_QUANT_OUT_TYPE_INT8,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_OP_NAME, "dispatch_quant_out_dtype",
                                                              std::to_string(info.dispatchQuantOutDtype).c_str(),
                                                              "DT_INT8 in quant mode"),
                        return ge::GRAPH_FAILED);
    }
    // archCode 在910B时为0, 910_93时为1
    std::string socVersion = mc2tiling::GetSocVersion(context);
    archCode = socVersion == "Ascend910B" ? SOC_ASCEND910B : SOC_ASCEND910_93;

    uint64_t tilingKey =
        GET_TPL_TILING_KEY(static_cast<int64_t>(info.isTransposeW1), static_cast<int64_t>(info.isTransposeW2),
                           static_cast<int64_t>(quantMode), static_cast<int64_t>(quantOutType),
                           static_cast<int64_t>(archCode), false, false, false);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static void SetA3WorkspaceSize(const MegaMoeA2A3TilingData &info, uint32_t n2, uint32_t k2, uint64_t &megeMoeWorkspace,
                               int64_t permuteChunk)
{
    // 接收缓冲按单轮路由行数分配，超过预算的接收数据分轮处理并复用缓冲。
    const uint64_t recvBudget = info.recvRoundBudget;
    const bool useW8BatchedLayout = info.useBatchedDispatch && info.isQuantRouting && !info.isW4A8;
    // W8A8 的多批计数放在 winOut，workspace 计数区固定保留一份。
    const int64_t alignedExpertNum = (info.expertPerRank * info.worldSize + 7) / 8 * 8;
    int64_t permuteCountsSize = PERMUTE_MAX_CORES * alignedExpertNum * sizeof(int32_t);
    const int64_t numChunks = (info.M + permuteChunk - 1) / permuteChunk;
    if (info.useBatchedDispatch && !useW8BatchedLayout) {
        if (MegaMoeConfig::UseSingleA3Histogram(recvBudget, /*isW8A8=*/false)) {
            // 接收预算较小时，各通信批逐次复用一份计数表，只为实际 AIV 数预留。
            permuteCountsSize = static_cast<int64_t>(info.aivNum) * alignedExpertNum * sizeof(int32_t);
        } else {
            // 提前准备一个调度块内各通信批的计数，下个调度块复用。
            permuteCountsSize *=
                std::min<int64_t>(numChunks, MegaMoeConfig::BATCHED_PERMUTE_CHUNK_TOKENS / permuteChunk);
        }
    }
    // 偏移与 kernel 的 ChunkCumsumStride 和 RoundTableSegmentBytes 保持一致。
    constexpr uint64_t routeTableAlignment = 512;
    const uint64_t cumsumBytes = info.worldSize * info.worldSize * info.expertPerRank * sizeof(int32_t);
    const uint64_t roundSegmentBytes = info.worldSize * info.expertPerRank * sizeof(int32_t);
    const uint64_t cumsumStride =
        info.useBatchedDispatch ? (cumsumBytes + routeTableAlignment - 1) / routeTableAlignment * routeTableAlignment
                                : ops::CeilAlign(cumsumBytes, 64UL);
    const uint64_t roundSegmentStride = info.useBatchedDispatch ? (roundSegmentBytes + routeTableAlignment - 1) /
                                                                      routeTableAlignment * routeTableAlignment
                                                                : ops::CeilAlign(roundSegmentBytes, 64UL);
    // 优化路径的尾批按实际 token 数计算轮表份数，完整批仍按最大接收轮数预留。
    const uint64_t roundSlots =
        info.useBatchedDispatch
            ? MegaMoeConfig::A3RoundTableSlots(
                  info.M, static_cast<uint64_t>(info.epWorldSize) * std::min(info.topK, info.expertPerRank), recvBudget,
                  info.recvRoundsMax, permuteChunk)
            : numChunks * info.recvRoundsMax;
    // CompactIndex 的 expandedRowIdx 放在 winOut，普通 W8A8 批处理保留 1K 的 workspace 索引区。
    const auto indexRows =
        useW8BatchedLayout
            ? (info.compactIndexLayout.indexStride != 0 ? 0 : std::min<int64_t>(MOE_PERMUTE_CHUNK, permuteChunk))
            : permuteChunk;
    // 优化量化布局每个输入元素占 1 字节。W4A8 的两个 4-bit 分量合计也是 1 字节。
    const bool usePackedGmmInput = useW8BatchedLayout || (info.useBatchedDispatch && info.isW4A8);
    const uint64_t gmmInputElementBytes = usePackedGmmInput ? sizeof(int8_t) : sizeof(int16_t);
    megeMoeWorkspace =
        permuteCountsSize +                        // prologue 每核计数区
        indexRows * info.topK * sizeof(int32_t) +  // expandedRowIdx（单 chunk，逐 chunk 复用）
        numChunks * cumsumStride +                 // 每 chunk 按缓存行隔离
        // 接收侧轮表区：每 (chunk, round) 独立一份 [cumsumMM_r | tokenPerExpert_r | preSumBeforeRank_r]，
        // 各 EP*expertPerRank int32（cumsumMM_r 与 GetCumsumForMMAIV 输出同紧凑布局）
        roundSlots * ROUND_TABLE_SEGMENT_COUNT * roundSegmentStride +
        recvBudget * std::max(info.N, n2) * sizeof(int16_t) +       // GMM1&2 Out
        recvBudget * std::max(info.K, k2) * gmmInputElementBytes +  // GMM1&2 input
        (info.worldSize * (info.expertPerRank + SUM_BEFORE_RANK_ALIGN_INT32 - 1) / SUM_BEFORE_RANK_ALIGN_INT32 *
         SUM_BEFORE_RANK_ALIGN_INT32 * sizeof(int32_t)) +                // SumBeforeRank
        info.worldSize * sizeof(int32_t) * SUM_BEFORE_RANK_ALIGN_INT32;  // sync
    // 普通 W8A8 可将 Dispatch 进度放入计数表未使用的槽位。
    const bool progressInHistogram = useW8BatchedLayout && info.compactIndexLayout.indexStride == 0 &&
                                     MegaMoeConfig::A3W8ProgressHistogramOffset(
                                         alignedExpertNum, info.aivNum, PERMUTE_MAX_CORES, info.recvRoundBudget) != 0;
    if (info.useBatchedDispatch && !progressInHistogram) {
        megeMoeWorkspace += static_cast<uint64_t>(info.aivNum) * MegaMoeConfig::DISPATCH_PROGRESS_STRIDE_BYTES;
    }
    if (info.isQuantRouting == 1U) {
        megeMoeWorkspace += recvBudget * sizeof(float) * 2;  // perTokenScale GMM1&2
    }
    if (info.useBatchedDispatch && !info.isQuantRouting && MegaMoeConfig::CompactBf16Rows(info.K, k2)) {
        // GMM2 输出复用已用完的 GMM1 输入，缓冲行宽从 2H 个元素减为 H + 3I。
        megeMoeWorkspace -= recvBudget * (info.K - 3 * k2) * sizeof(int16_t);
    }
    if (info.isW4A8) {
        // when W4A8 matrix_A need int8->int4, M->2*M
        megeMoeWorkspace += recvBudget * std::max(info.N, n2) * sizeof(int16_t);  // GMM1&2 Out
    }
}

static void SetA2WorkspaceSize(const MegaMoeA2A3TilingData &info, uint32_t n2, uint32_t k2, uint64_t &megeMoeWorkspace,
                               int64_t permuteChunk)
{
    // A2 发送侧 chunk：逐 PERMUTE_CHUNK token 一条完整 dispatch/GMM/combine 流水，逐 chunk 复用。
    // 接收行按 chunk 本地化（rowStart 基于单 chunk cumsum），winIn A/D 区容量仍由 max_recv_token_num
    // 保护（单 chunk 接收行数 <= 总接收行数）；B = max_recv_token_num 驱动 workspace GMM 缓冲。
    // cumsum 按 chunk 独立多份（不复用，规避 AIC/AIV 跨 chunk cache 陈旧读）。
    uint64_t swigluSize = info.isQuantRouting ? 1UL : 2UL;
    uint64_t paddedExpertNumAligned = (info.worldSize * info.expertPerRank + 1 + 128 - 1) / 128 * 128;
    const int64_t numChunks = (info.M + permuteChunk - 1) / permuteChunk;
    const int64_t alignedExpertNum =
        ops::CeilAlign(static_cast<int64_t>(info.expertPerRank) * info.worldSize, static_cast<int64_t>(8));
    const uint64_t recvBudget = info.recvRoundBudget;
    megeMoeWorkspace =
        PERMUTE_MAX_CORES * alignedExpertNum * sizeof(int32_t) +  // prologue 每核计数区（独立）
        ops::CeilAlign(std::min<int64_t>(info.M, permuteChunk), EXPANDED_ROW_IDX_ALIGN) * info.topK *
            sizeof(int32_t) +  // expandedRowIdx（单 chunk，逐 chunk 复用）
        numChunks * paddedExpertNumAligned * info.worldSize * sizeof(int32_t) +  // cumsum（按 chunk 独立，不复用）
        paddedExpertNumAligned * SUM_BEFORE_RANK_VIEW_COUNT * sizeof(int32_t) +  // SumBeforeRank ForDispatch/ForCombine
        recvBudget * std::max(info.N, n2) * sizeof(int16_t) +                    // GMM1&2 Out
        recvBudget * std::max(info.K, k2) * swigluSize +                         // swiglu out
        info.worldSize * sizeof(int32_t) * SUM_BEFORE_RANK_ALIGN_INT32;          // sync
    if (info.isQuantRouting) {
        megeMoeWorkspace += recvBudget * sizeof(float) * 2UL;  // perTokenScale GMM1&2
    }
    if (info.isW4A8) {
        megeMoeWorkspace += recvBudget * std::max(info.N, n2) * sizeof(int16_t);  // GMM1&2 Out
    }
}

static void SetA2BatchedWorkspaceSize(const MegaMoeA2A3TilingData &info, uint32_t n2, uint32_t k2,
                                      uint64_t &megeMoeWorkspace)
{
    SetA2WorkspaceSize(info, n2, k2, megeMoeWorkspace, GetStoredPermuteChunk(info));
    // GMM1 可从通信窗口读入，复用缓冲只需覆盖 GMM2 的 I 列输入；若 H <= I，原缓冲已按 I 列预留。
    const uint64_t elementBytes = info.isQuantRouting ? 1UL : 2UL;
    megeMoeWorkspace -= info.recvRoundBudget * (std::max(info.K, k2) - k2) * elementBytes;
}

static ge::graphStatus StoreMegaMoeCommonTiling(gert::TilingContext *context, MegaMoeA2A3TilingData &info)
{
    if (info.isQuantRouting != 0U) {
        MegaMoeTilingDataQuant *quantTilingData = context->GetTilingData<MegaMoeTilingDataQuant>();
        OP_TILING_CHECK(quantTilingData == nullptr,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get quant tiling data."),
                        return ge::GRAPH_FAILED);
        quantTilingData->common = info;
    } else {
        MegaMoeTilingDataNonQuant *nonQuantTilingData = context->GetTilingData<MegaMoeTilingDataNonQuant>();
        OP_TILING_CHECK(nonQuantTilingData == nullptr,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get non-quant tiling data."),
                        return ge::GRAPH_FAILED);
        nonQuantTilingData->common = info;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetDedupWorkspace(MegaMoeA2A3TilingData &info, int64_t chunkTokens, uint64_t dedupRecvBudget,
                                         double dedupGateG, uint64_t &megeMoeWorkspace)
{
    MegaMoeDedup::DedupTilingOutput dedupOut;
    OP_TILING_CHECK(MegaMoeDedup::CalcDedupTiling(chunkTokens, info.K, info.topK, info.worldSize,
                                                  static_cast<int64_t>(dedupRecvBudget), dedupOut) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "[DEDUP] CalcDedupTiling failed"), return ge::GRAPH_FAILED);
    if (!info.useBatchedDispatch) {
        info.dedupOn = 1U;
        info.offsetExpandedDstToSrcRow = dedupOut.offsetExpandedDstToSrcRow;
        info.dedupOffsetD = dedupOut.offsetD;
        info.distTokenFirstPosSize = dedupOut.distTokenFirstPosSize;
        info.distTokenLastPosSize = dedupOut.distTokenLastPosSize;
        info.dedupRowMetaSize = dedupOut.rowMetaSize;
        // workspace Dedup 增量段：FP → LP → rowMeta（段序与 kernel 侧 WorkspaceInfo 一致）
        megeMoeWorkspace += static_cast<uint64_t>(dedupOut.distTokenFirstPosSize) +
                            static_cast<uint64_t>(dedupOut.distTokenLastPosSize) +
                            static_cast<uint64_t>(dedupOut.rowMetaSize);
        OP_LOGI(K_INNER_DEBUG, "[DEDUP] enabled: m=%u G=%ldB (combine_comm_mode=1)", info.M,
                static_cast<long>(dedupGateG));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConfigureRequestedDedup(MegaMoeA2A3TilingData &info, uint64_t &megeMoeWorkspace)
{
    const int64_t chunkTokens = std::min<int64_t>(info.M, MOE_PERMUTE_CHUNK);
    uint64_t dedupRecvBudget = info.recvRoundBudget;
    if (info.useBatchedDispatch) {
        const uint64_t chunkRecvMax =
            static_cast<uint64_t>(MOE_PERMUTE_CHUNK) * info.epWorldSize * std::min(info.topK, info.expertPerRank);
        dedupRecvBudget = std::max<uint64_t>(1, std::min(chunkRecvMax, info.maxRecvTokenNum));
    }
    const MegaMoeDedup::DedupFeasibility feasibility = MegaMoeDedup::CheckDedupFeasible(
        chunkTokens, info.K, info.topK, info.worldSize, static_cast<int64_t>(info.expertPerRank),
        static_cast<int64_t>(dedupRecvBudget), info.cclBufferSize);
    // 配置须人工调整的不可行（路径/位宽/窗口）→ fail-fast（原因见上方 [DEDUP] infeasible
    // 日志；回基线须显式设 combine_comm_mode=0）
    OP_TILING_CHECK(feasibility == MegaMoeDedup::DedupFeasibility::kInfeasible,
                    OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG,
                                           "[DEDUP] requested by combine_comm_mode=1 but infeasible "
                                           "(see the [DEDUP] infeasible line above for reason); "
                                           "set combine_comm_mode=0 to stay on baseline"),
                    return ge::GRAPH_FAILED);
    // 单轮不满足（手配 max_recv_token_num 过小）→ 自动回基线（[DEDUP] fallback 日志已在
    // CheckDedupFeasible 内打出）：基线按同预算多轮跑，不违背调用方资源意图
    if (feasibility == MegaMoeDedup::DedupFeasibility::kFeasible) {
        // G 收益门控（可行性校验之后）：可行但 G ≤ 门限 → 静默回基线
        // （阈值判断非正确性，不报错）+ decision 日志
        const double dedupGateG = MegaMoeDedup::CalcDedupGateGBytes(
            static_cast<int64_t>(info.M), static_cast<int64_t>(info.K), static_cast<int64_t>(info.topK),
            static_cast<int64_t>(info.expertPerRank), static_cast<int64_t>(info.worldSize));
        if (dedupGateG <= static_cast<double>(MegaMoeDedup::DEDUP_GATE_G_THRESHOLD_BYTES)) {
            OP_LOGI(K_INNER_DEBUG, "[DEDUP] decision: m=%u G=%ldB thetaG=%ldB ccm=1 -> master (gate)", info.M,
                    static_cast<long>(dedupGateG), static_cast<long>(MegaMoeDedup::DEDUP_GATE_G_THRESHOLD_BYTES));
        } else {
            if (SetDedupWorkspace(info, chunkTokens, dedupRecvBudget, dedupGateG, megeMoeWorkspace) !=
                ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConfigureDedupTiling(gert::TilingContext *context, MegaMoeA2A3TilingData &info,
                                            uint32_t archCode, uint64_t &megeMoeWorkspace)
{
    // ===== 通信零冗余（Dedup）=====
    // 开启 = combineCommMode=1（属性位 19，arch22 复用为 Dedup 特性总开关）&& 单轮可行 &&
    // winIn ≥ Dedup least && G > 门限（收益门控，常数见 mega_moe_dedup_layout.h）。门序：客观门
    // fail-fast 在前（显式请求撞物理约束必报错），收益门控静默在后——可行但无收益时回基线 +
    // decision 日志（阈值判断非正确性，不报错；回基线亦可显式设 combine_comm_mode=0）。
    // 先执行 A3 + W4A8、容量、单轮和收益校验，通过后再判断是否使用批量 Dispatch。
    // dedupOn=0 时 Dedup 字段全 0、kernel 走基线布局（逐位一致）；=1 时偏移由
    // dedup_layout 单一口径透传。
    info.dedupOn = 0U;
    info.offsetExpandedDstToSrcRow = 0;
    info.dedupOffsetD = 0;
    info.distTokenFirstPosSize = 0;
    info.distTokenLastPosSize = 0;
    info.dedupRowMetaSize = 0;
    {
        auto attrs = context->GetAttrs();
        auto combineCommModePtr =
            (attrs == nullptr) ? nullptr : attrs->GetAttrPointer<int64_t>(ATTR_COMBINE_COMM_MODE_INDEX);
        const int64_t combineCommMode = (combineCommModePtr == nullptr) ? 0 : *combineCommModePtr;
        OP_TILING_CHECK(
            combineCommMode != 0 && combineCommMode != 1,
            OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "[DEDUP] combine_comm_mode only supports 0 or 1, but got %ld",
                                   static_cast<long>(combineCommMode)),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(combineCommMode == 1 && !(archCode == SOC_ASCEND910_93 && info.isW4A8 != 0U),
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG,
                                               "[DEDUP] combine_comm_mode=1 (combine dedup) currently "
                                               "supports only the W4A8 (A8W4-INT) quant path on Atlas A3; "
                                               "set combine_comm_mode=0 on this configuration"),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(combineCommMode == 1 && info.sharedExpertNum != 0U,
                        OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG,
                                               "[DEDUP] combine_comm_mode=1 with shared experts is not "
                                               "supported; set combine_comm_mode=0"),
                        return ge::GRAPH_FAILED);
        if (combineCommMode == 1) {
            if (ConfigureRequestedDedup(info, megeMoeWorkspace) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalcSharedExpertWorkspace(MegaMoeA2A3TilingData &info, uint32_t archCode,
                                                 uint64_t &sharedExpertWorkspace)
{
    if (info.sharedExpertNum > 0U) {
        const auto alignSharedBuffer = [](uint64_t size) {
            constexpr uint64_t sharedBufferAlignment = static_cast<uint64_t>(ALIGN_512);
            return (size + sharedBufferAlignment - 1UL) / sharedBufferAlignment * sharedBufferAlignment;
        };
        // Shared GMM1 C and GMM2 C are not live at the same time and reuse the
        // larger buffer. W4A8 uses two logical M rows for its high/low nibbles.
        const uint64_t msdFactor = info.sharedIsW4A8 != 0U ? 2UL : 1UL;
        // The W8 shared FFN on quantized routing spills int32 accumulators (see
        // IndependentSharedTypes / SharedExpert: ElementC is int32_t when the shared
        // weight is INT8 and GMM2 is not mixed BF16). This holds for A2 and A3 alike.
        const bool sharedW8Pair = info.sharedIsQuant != 0U && info.sharedIsW4A8 == 0U && info.sharedGmm2Bf16 == 0U;
        const uint64_t cElementSize = sharedW8Pair ? sizeof(int32_t) : sizeof(int16_t);
        const uint64_t sharedGmmBuffer = alignSharedBuffer(static_cast<uint64_t>(info.sharedExpertNum) * info.M *
                                                           std::max(info.sharedN, info.K) * cElementSize * msdFactor);
        const uint64_t activationElementSize =
            info.sharedIsQuant != 0U && info.sharedGmm2Bf16 == 0U ? sizeof(int8_t) : sizeof(int16_t);
        const uint64_t sharedActivationBuffer = alignSharedBuffer(static_cast<uint64_t>(info.sharedExpertNum) * info.M *
                                                                  (info.sharedN / 2U) * activationElementSize);
        sharedExpertWorkspace = sharedGmmBuffer + sharedActivationBuffer;

        if (info.sharedIsQuant != 0U) {
            // Dense X is quantized once and reused by every shared expert.
            const uint64_t sharedInputBuffer =
                alignSharedBuffer(static_cast<uint64_t>(info.M) * info.K * sizeof(int8_t));
            const uint64_t sharedInputScaleBuffer = alignSharedBuffer(static_cast<uint64_t>(info.M) * sizeof(float));
            const uint64_t sharedActivationScaleBuffer =
                alignSharedBuffer(static_cast<uint64_t>(info.sharedExpertNum) * info.M * sizeof(float));
            // The quantized GMM2 AIV epilogue publishes BF16 into a separate
            // result buffer, avoiding in-place W4A8 high/low-row aliasing.
            const uint64_t sharedResultBuffer =
                alignSharedBuffer(static_cast<uint64_t>(info.sharedExpertNum) * info.M * info.K * sizeof(int16_t));
            sharedExpertWorkspace +=
                sharedInputBuffer + sharedInputScaleBuffer + sharedActivationScaleBuffer + sharedResultBuffer;
        }
        // The shared stage starts at a 512-byte aligned offset on both Arch22 platforms.
        if (archCode == SOC_ASCEND910B || archCode == SOC_ASCEND910_93) {
            OP_TILING_CHECK(info.sharedWorkspaceOffset > UINT64_MAX - (ALIGN_512 - 1),
                            REPORT_PREDEFINED_ERR_MSG(
                                "EZ1008", (std::vector<const char *>{"opName", "reason"}),
                                (std::vector<const char *>{K_OP_NAME, "Shared workspace alignment overflow"})),
                            return ge::GRAPH_FAILED);
            info.sharedWorkspaceOffset = alignSharedBuffer(info.sharedWorkspaceOffset);
            OP_TILING_CHECK(
                info.sharedWorkspaceOffset > UINT64_MAX - SYSTEM_NEED_WORKSPACE ||
                    sharedExpertWorkspace > UINT64_MAX - SYSTEM_NEED_WORKSPACE - info.sharedWorkspaceOffset,
                REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char *>{"opName", "reason"}),
                                          (std::vector<const char *>{K_OP_NAME, "Shared workspace size overflow"})),
                return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

struct RoutedWorkspaceResult {
    uint64_t workspaceSize;
    std::optional<uint64_t> compactIndexTilingKey;
};

static RoutedWorkspaceResult CalcRoutedWorkspace(const MegaMoeA2A3TilingData &info, uint32_t archCode)
{
    uint32_t n2 = info.K;
    uint32_t k2 = info.N / 2;
    uint64_t megeMoeWorkspace = 0;
    std::optional<uint64_t> compactIndexTilingKey;
    if (archCode == SOC_ASCEND910_93) {
        SetA3WorkspaceSize(info, n2, k2, megeMoeWorkspace,
                           info.useBatchedDispatch ? MegaMoeConfig::A3_COMM_CHUNK : MOE_PERMUTE_CHUNK);
    } else if (archCode == SOC_ASCEND910B) {
        if (info.useBatchedDispatch) {
            SetA2BatchedWorkspaceSize(info, n2, k2, megeMoeWorkspace);
        } else {
            SetA2WorkspaceSize(info, n2, k2, megeMoeWorkspace, GetStoredPermuteChunk(info));
        }
    }

    // ===== CompactIndex 路由 =====
    if (archCode == SOC_ASCEND910_93 && info.compactIndexLayout.indexStride != 0U) {
        const uint64_t chunk = info.compactIndexLayout.chunkTokens;
        const bool blockedOutput = chunk >= CompactIndexLayout::L1_TILE_M &&
                                   info.K % CompactIndexLayout::L1_TILE_N == 0 &&
                                   info.recvRoundBudget >= chunk * info.topK;
        const bool useInt32 = info.compactIndexLayout.indexBytes == sizeof(int32_t);
        compactIndexTilingKey = GET_TPL_TILING_KEY(
            static_cast<int64_t>(info.isTransposeW1), static_cast<int64_t>(info.isTransposeW2),
            static_cast<int64_t>(MEGA_MOE_QUANT_MODE_PER_TOKEN), static_cast<int64_t>(MEGA_MOE_QUANT_OUT_TYPE_INT8),
            static_cast<int64_t>(archCode), true, blockedOutput, useInt32);
        OP_LOGI(K_INNER_DEBUG,
                "[COMPACT_INDEX] selected: M=%u topK=%u EP=%u batch=%u chunk=%llu indexBytes=%u stride=%u key=%llu "
                "compact=1",
                info.M, info.topK, info.epWorldSize, info.useBatchedDispatch, static_cast<unsigned long long>(chunk),
                info.compactIndexLayout.indexBytes, info.compactIndexLayout.indexStride,
                static_cast<unsigned long long>(*compactIndexTilingKey));
        megeMoeWorkspace += CalcCompactIndexWorkspaceAddon(info.recvRoundBudget);
    }

    return {megeMoeWorkspace, compactIndexTilingKey};
}

static ge::graphStatus InitCommonTiling(gert::TilingContext *context, MegaMoeA2A3TilingData *&common,
                                        uint32_t &archCode)
{
    // 涉及SyncAll，设置batch mode模式，所有核同时启动
    uint32_t batch_mode = 1U;
    auto ret = context->SetScheduleMode(batch_mode);

    // 1. tilingData
    MegaMoeTilingDataQuant *tilingData = context->GetTilingData<MegaMoeTilingDataQuant>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get tiling data."),
                    return ge::GRAPH_FAILED);
    OP_LOGI(K_INNER_DEBUG, "MegaMoeA2A3 get tilingData.");
    common = &tilingData->common;
    MegaMoeA2A3TilingData &info = *common;
    info = {};
    OP_LOGI(K_INNER_DEBUG, "MegaMoeA2A3 get tilingData info.");

    if (CheckAndSetCommonTiling(context, info) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ret != ge::GRAPH_SUCCESS && info.sharedExpertNum > 0U) {
        OP_LOGE_WITHOUT_REPORT(K_OP_NAME, "Shared stages require batch scheduling for barriers.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char *>{"opName", "reason"}),
            (std::vector<const char *>{K_OP_NAME, "Shared stages require batch scheduling for barriers."}));
        return ge::GRAPH_FAILED;
    }

    // 2. set blockDim
    uint32_t blockDim = 1U;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aicNum = ascendcPlatform.GetCoreNumAic();
    blockDim = ascendcPlatform.CalcTschBlockDim(info.aivNum, aicNum, info.aivNum);
    context->SetBlockDim(blockDim);

    if (SetMegaMoeTilingKey(context, info, archCode) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MegaMoeA2A3TilingFuncImpl(gert::TilingContext *context)
{
    MegaMoeA2A3TilingData *common = nullptr;
    uint32_t archCode;
    if (InitCommonTiling(context, common, archCode) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    MegaMoeA2A3TilingData &info = *common;
    int64_t expertNum = info.expertPerRank * info.worldSize;
    size_t initRoutingWorkspace = 0;

    // 公共 tiling 统一在各特性增量算完后落库（见下方 StoreMegaMoeCommonTiling 调用）。
    Mc2Tiling::MoePermutePrologueTilingBase permuteTilingBase;
    permuteTilingBase.DoTiling(info.M, info.topK, expertNum);
    initRoutingWorkspace = permuteTilingBase.workspaceSize_;

    // 4. workspace
    size_t *workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr, OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Failed to get workspace sizes."),
                    return ge::GRAPH_FAILED);

    auto [megeMoeWorkspace, compactIndexTilingKey] = CalcRoutedWorkspace(info, archCode);
    if (compactIndexTilingKey.has_value()) {
        context->SetTilingKey(*compactIndexTilingKey);
    }
    if (ConfigureDedupTiling(context, info, archCode, megeMoeWorkspace) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (info.useBatchedDispatch) {
        auto standardDispatchInfo = info;
        standardDispatchInfo.useBatchedDispatch = 0;
        if (archCode == SOC_ASCEND910B) {
            standardDispatchInfo.permuteChunkTokens = MOE_PERMUTE_CHUNK;
        }
        standardDispatchInfo.compactIndexLayout = {};
        if (archCode == SOC_ASCEND910_93) {
            SetRecvRoundBudget(standardDispatchInfo, "Ascend910_93", MOE_PERMUTE_CHUNK);
        }
        uint64_t standardWorkspaceBytes = CalcRoutedWorkspace(standardDispatchInfo, archCode).workspaceSize;
        if (ConfigureDedupTiling(context, standardDispatchInfo, archCode, standardWorkspaceBytes) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        OP_TILING_CHECK(
            megeMoeWorkspace > std::max(standardWorkspaceBytes, static_cast<uint64_t>(initRoutingWorkspace)),
            OP_LOGE_WITHOUT_REPORT(K_INNER_DEBUG, "Batched workspace exceeds standard workspace budget"),
            return ge::GRAPH_FAILED);
        megeMoeWorkspace = standardWorkspaceBytes;
    }
    info.sharedWorkspaceOffset = std::max(megeMoeWorkspace, static_cast<uint64_t>(initRoutingWorkspace));
    uint64_t sharedExpertWorkspace = 0UL;
    if (CalcSharedExpertWorkspace(info, archCode, sharedExpertWorkspace) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    workSpaces[0] = SYSTEM_NEED_WORKSPACE + info.sharedWorkspaceOffset + sharedExpertWorkspace;

    if (StoreMegaMoeCommonTiling(context, info) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (archCode == SOC_ASCEND910_93) {
        OP_LOGD(K_INNER_DEBUG, "[A3_ROUTE] key=%llu shared=%u m=%u topK=%u recvBudget=%llu",
                static_cast<unsigned long long>(context->GetTilingKey()), info.sharedExpertNum, info.M, info.topK,
                static_cast<unsigned long long>(info.recvRoundBudget));
    }

    OP_LOGI(K_INNER_DEBUG, "Leave MegaMoeA2A3 tiling func.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MegaMoeA2A3TilingFunc(gert::TilingContext *context)
{
    return MegaMoeA2A3TilingFuncImpl(context);
}

struct MegaMoeA2A3CompileInfo {};
ge::graphStatus TilingParseForMegaMoeA2A3(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SglMegaMoe)
    .Tiling(MegaMoeA2A3TilingFunc)
    .TilingParse<MegaMoeA2A3CompileInfo>(TilingParseForMegaMoeA2A3);

#if RUNTIME_VERSION_NUM >= EXCEPTION_DUMP_SUPPORT_VERSION && METADEF_VERSION_NUM >= EXCEPTION_DUMP_SUPPORT_VERSION
inline void MegaMoeExceptionImplWrapper(aclrtExceptionInfo *args, void *userdata)
{
    Mc2Exception::Mc2ExceptionImpl(args, userdata, "MegaMoe");
}

__attribute__((constructor)) void RegisterMegaMoeExceptionFunc()
{
    int32_t runtimeVersionNum = 0;
    int32_t metadefVersionNum = 0;

    if (aclsysGetVersionNum("runtime", &runtimeVersionNum) != ACL_SUCCESS) {
        OP_LOGW("MegaMoe", "Get runtime version failed when register exception func.");
        return;
    }
    if (aclsysGetVersionNum("metadef", &metadefVersionNum) != ACL_SUCCESS) {
        OP_LOGW("MegaMoe", "Get metadef version failed when register exception func.");
        return;
    }

    if (runtimeVersionNum < EXCEPTION_DUMP_SUPPORT_VERSION || metadefVersionNum < EXCEPTION_DUMP_SUPPORT_VERSION) {
        OP_LOGW("MegaMoe",
                "The runtime(%d) or metadata(%d) version is lower than the version(%d) supporting exception func.",
                runtimeVersionNum, metadefVersionNum, EXCEPTION_DUMP_SUPPORT_VERSION);
        return;
    }

    IMPL_OP(SglMegaMoe).ExceptionDumpParseFunc(MegaMoeExceptionImplWrapper);
}
#endif
}  // namespace MegaMoeA2A3Tiling
