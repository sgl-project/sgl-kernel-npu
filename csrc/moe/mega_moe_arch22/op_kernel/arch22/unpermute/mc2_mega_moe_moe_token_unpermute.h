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
 * \file mc2_mega_moe_moe_token_unpermute.h
 * \brief
 */

#ifndef MOE_TOKEN_UNPERMUTE_MC2
#define MOE_TOKEN_UNPERMUTE_MC2

#include "kernel_operator.h"
#include "mc2_mega_moe_moe_token_unpermute_tiling.h"
#include "mc2_mega_moe_moe_token_unpermute_ub_budget.h"
using namespace AscendC;

// A3 must opt in explicitly; the default preserves the legacy A2 hidden tiling.
template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS = 0, bool UseA3UbBudget = false>
class KernelMoeTokenUnpermute
{
    static_assert(!UseA3UbBudget || BLOCKED_COLUMNS == 0 ||
                      MoeTokenUnpermuteUbBudget::TILE_ALIGN_BYTES % BLOCKED_COLUMNS == 0,
                  "A3 UB tiling must preserve routed column blocks");

public:
    __aicore__ inline KernelMoeTokenUnpermute() {}

    __aicore__ inline void Init(GM_ADDR permuted_tokens, GM_ADDR sorted_indices, GM_ADDR probs,
                                GM_ADDR unpermuted_tokens, const MoeTokenUnpermuteTilingData *__restrict tiling_data,
                                bool useAllVectorCore = false, GM_ADDR shared_tokens = nullptr,
                                uint32_t shared_expert_num = 0, GM_ADDR x_active_mask = nullptr,
                                int64_t shared_token_count = 0, int64_t shared_token_base = 0,
                                int64_t blocked_row_stride = 0);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void LoadTilingData(const MoeTokenUnpermuteTilingData *__restrict tiling_data);
    __aicore__ inline void InitLocalBuffers(const MoeTokenUnpermuteTilingData *__restrict tiling_data, GM_ADDR probs,
                                            int64_t blockOffset, int64_t blockLength);
    __aicore__ inline int64_t CoreElementOffset(int64_t elementsPerToken) const;
    __aicore__ inline void CalMultiOutToken(const int64_t out_offset, const int64_t out_tokens_number);
    __aicore__ inline void CalSingleOutToken(const int64_t start_token, const int64_t out_token_idx);
    __aicore__ inline void CalPartOutToken(const int64_t start_token, const int64_t h_index, const int64_t h_length,
                                           const int64_t out_token_index);
    __aicore__ inline void AccumulateSharedTokens(int64_t out_token_index, int64_t h_index, int64_t h_length);
    template <bool FIRST>
    __aicore__ inline void AccumulateValidToken(T2 tokenIndex, int64_t probIndex, int64_t hIndex, int64_t hLength);
    __aicore__ inline void CopyTokenIn(const T2 in_token_index, const int64_t h_index, const int64_t h_length);
    __aicore__ inline void CopySharedTokenIn(const int64_t shared_expert_index, const int64_t out_token_index,
                                             const int64_t h_index, const int64_t h_length);
    __aicore__ inline void CalFirstToken(const float prob_value, const int64_t h_length);
    __aicore__ inline void CalToken(const float prob_value, const int64_t h_length);
    __aicore__ inline void CalSharedToken(const int64_t h_length);
    __aicore__ inline void CopyOut(const int64_t out_token_index, const int64_t h_index, const int64_t h_length);

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> tokens_inque, indices_inque, probs_inque;
    TBuf<TPosition::VECCALC> temp_buffer0, temp_buffer1, temp_buffer2;
    TBuf<TPosition::VECCALC> shared_sum_buffer, branch_round_buffer;
    TQue<QuePosition::VECOUT, 1> outque;
    GlobalTensor<T1> tokensGM, sharedTokensGM, outGM;
    GlobalTensor<T2> indicesGM;
    GlobalTensor<T3> probsGM;
    LocalTensor<T2> indicesLocal;
    LocalTensor<float> token_tensor0, token_tensor1, probs_tensor;
    LocalTensor<float> shared_sum_tensor;
    LocalTensor<T1> branch_round_tensor;
    DataCopyPadExtParams<T1> extParams1{false, 0, 0, 0};
    DataCopyPadExtParams<T2> extParams2{false, 0, 0, 0};
    DataCopyPadExtParams<T3> extParams3{false, 0, 0, 0};
    DataCopyExtParams copyParams{1, 0, 0, 0, 0};

    constexpr static uint32_t BLOCK_SIZE = 32;
    constexpr static uint32_t ALIGN_512 = 512;

    int64_t hidden_size;
    int64_t top_k;
    int64_t num_out_tokens;
    int64_t blocked_row_stride;
    int64_t out_token_count;
    int64_t out_token_offset;
    uint32_t shared_expert_num;
    int64_t hidden_splited_length;
    int64_t hidden_splited_num;
    int64_t hidden_splited_remain;
    int64_t tokens_core_length;
    int64_t tokens_core_remain;
    int64_t tokens_splited_length;
    int64_t tokens_splited_num;
    int64_t tokens_splited_remain;
    int32_t blockIdx;
    int32_t blockNum;
};

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::Init(
    GM_ADDR permuted_tokens, GM_ADDR sorted_indices, GM_ADDR probs, GM_ADDR unpermuted_tokens,
    const MoeTokenUnpermuteTilingData *__restrict tiling_data, bool useAllVectorCore, GM_ADDR shared_tokens,
    uint32_t shared_expert_num, GM_ADDR x_active_mask, int64_t shared_token_count, int64_t shared_token_base,
    int64_t blocked_row_stride)
{
    if (useAllVectorCore) {
        this->blockIdx = get_block_idx() + get_subblockid() * get_block_num();
        this->blockNum = get_block_num() * get_subblockdim();
    } else {
        this->blockIdx = get_block_idx();
        this->blockNum = get_block_num();
    }

    if (blockIdx >= blockNum) {
        return;
    }
    ASSERT(blockNum != 0 && "block dim can not be zero!");
    this->shared_expert_num = shared_expert_num;
    (void)x_active_mask;
    LoadTilingData(tiling_data);
    if constexpr (BLOCKED_COLUMNS > 0) {
        this->blocked_row_stride = blocked_row_stride > 0 ? blocked_row_stride : this->num_out_tokens;
    }
    // Shared output is expert-major over the full batch, not the routed chunk.
    this->out_token_count = shared_token_count > 0 ? shared_token_count : this->num_out_tokens / this->top_k;

    int64_t block_length = this->tokens_core_length * this->top_k;

    int64_t block_offset = CoreElementOffset(this->top_k);

    this->tokensGM.SetGlobalBuffer((__gm__ T1 *)permuted_tokens);
    this->indicesGM.SetGlobalBuffer((__gm__ T2 *)sorted_indices + block_offset, block_length);

    int64_t out_block_offset = CoreElementOffset(this->hidden_size);

    this->outGM.SetGlobalBuffer((__gm__ T1 *)unpermuted_tokens + out_block_offset,
                                this->tokens_core_length * this->hidden_size);

    this->out_token_offset = shared_token_base + out_block_offset / this->hidden_size;
    if (this->shared_expert_num > 0U) {
        this->sharedTokensGM.SetGlobalBuffer((__gm__ T1 *)shared_tokens);
    }
    InitLocalBuffers(tiling_data, probs, block_offset, block_length);
};

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::LoadTilingData(
    const MoeTokenUnpermuteTilingData *__restrict tiling_data)
{
    this->hidden_size = tiling_data->hidden_size;
    this->top_k = tiling_data->top_k;
    this->num_out_tokens = tiling_data->num_out_tokens;
    this->hidden_splited_length = tiling_data->hidden_splited_length;
    this->hidden_splited_num = tiling_data->hidden_splited_num;
    this->hidden_splited_remain = tiling_data->hidden_splited_remain;
    if constexpr (!IsSameType<T1, float>::value) {
        if (this->shared_expert_num > 0U) {
            // Bound all hidden-dimension buffers, including the independent
            // shared accumulator and rounding scratch. Token/index tiling is unchanged.
            // A3 opts into the UB budget; A2 keeps the legacy 1024 limit by default.
            // The A3 limit is derived from the UB budget rather than hardcoded: a fixed
            // 1024 cut H=7168 into 7 passes and sliced the routed summation along with
            // it, while the shared buffers only raise the per-element cost from 18 to
            // 24 bytes. Needs shared_expert_num and T1/T2/T3/PROBS, so it cannot live
            // in MoeTokenUnpermuteTiling().
            MoeTokenUnpermuteUbBudget::HiddenTiling fromTiling{this->hidden_splited_length, this->hidden_splited_num,
                                                               this->hidden_splited_remain};
            const MoeTokenUnpermuteUbBudget::HiddenTiling clamped =
                MoeTokenUnpermuteUbBudget::ClampHiddenTiling<UseA3UbBudget>(
                    fromTiling, this->hidden_size, tiling_data->tokens_splited_length * tiling_data->top_k,
                    tiling_data->buffer_num, static_cast<int64_t>(sizeof(T1)), static_cast<int64_t>(sizeof(T2)),
                    static_cast<int64_t>(sizeof(T3)), PROBS, PROBS && !IsSameType<T3, float>::value, true);
            this->hidden_splited_length = clamped.length;
            this->hidden_splited_num = clamped.num;
            this->hidden_splited_remain = clamped.remain;
        }
    }
    this->tokens_core_length = tiling_data->tokens_core_length;
    this->tokens_core_remain = tiling_data->tokens_core_remain;
    this->tokens_splited_length = tiling_data->tokens_splited_length;
    this->tokens_splited_num = tiling_data->tokens_splited_num;
    this->tokens_splited_remain = tiling_data->tokens_splited_remain;

    if (this->tokens_core_remain > 0 && blockIdx < this->tokens_core_remain) {
        this->tokens_core_length += 1;
        this->tokens_splited_remain += 1;
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::InitLocalBuffers(
    const MoeTokenUnpermuteTilingData *__restrict tiling_data, GM_ADDR probs, int64_t blockOffset, int64_t blockLength)
{
    int64_t hidden_splited_length_align512 = (this->hidden_splited_length + ALIGN_512 - 1) & ~(ALIGN_512 - 1);
    int64_t block_splited_length = this->tokens_splited_length * this->top_k;
    this->pipe.InitBuffer(tokens_inque, tiling_data->buffer_num, hidden_splited_length_align512 * sizeof(T1));
    this->pipe.InitBuffer(indices_inque, 1, block_splited_length * (sizeof(T2)));
    this->pipe.InitBuffer(outque, 1, hidden_splited_length_align512 * sizeof(T1));

    if constexpr (!IsSameType<T1, float>::value) {
        this->pipe.InitBuffer(temp_buffer0, hidden_splited_length_align512 * sizeof(float) + 256);
        this->pipe.InitBuffer(temp_buffer1, hidden_splited_length_align512 * sizeof(float));
        this->token_tensor0 = this->temp_buffer0.template Get<float>();
        this->token_tensor1 = this->temp_buffer1.template Get<float>();
        if (this->shared_expert_num > 0U) {
            this->pipe.InitBuffer(shared_sum_buffer, hidden_splited_length_align512 * sizeof(float));
            this->pipe.InitBuffer(branch_round_buffer, hidden_splited_length_align512 * sizeof(T1));
            this->shared_sum_tensor = this->shared_sum_buffer.template Get<float>();
            this->branch_round_tensor = this->branch_round_buffer.template Get<T1>();
        }
    }

    if constexpr (PROBS) {
        this->probsGM.SetGlobalBuffer((__gm__ T3 *)probs + blockOffset, blockLength);
        this->pipe.InitBuffer(probs_inque, 1, block_splited_length * (sizeof(T3)));
        if constexpr (!IsSameType<T3, float>::value) {
            this->pipe.InitBuffer(temp_buffer2, block_splited_length * sizeof(float));
            this->probs_tensor = this->temp_buffer2.template Get<float>();
        }
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline int64_t KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CoreElementOffset(
    int64_t elementsPerToken) const
{
    const int64_t blockLength = tokens_core_length * elementsPerToken;
    if (tokens_core_remain > 0 && blockIdx >= tokens_core_remain) {
        return (blockLength + elementsPerToken) * tokens_core_remain + blockLength * (blockIdx - tokens_core_remain);
    }
    return blockLength * blockIdx;
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::Process()
{
    if (blockIdx >= blockNum) {
        return;
    }
    for (int64_t i = 0; i < this->tokens_splited_num; ++i) {
        CalMultiOutToken(i * this->tokens_splited_length, this->tokens_splited_length);
    }
    // Handle the tail block when tokens_num is not evenly divisible by core count
    if (this->tokens_splited_remain > 0) {
        CalMultiOutToken(this->tokens_splited_num * this->tokens_splited_length, this->tokens_splited_remain);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CalMultiOutToken(
    const int64_t out_offset, const int64_t out_tokens_number)
{
    this->indicesLocal = this->indices_inque.template AllocTensor<T2>();
    int64_t in_offset = out_offset * this->top_k;
    this->copyParams.blockLen = out_tokens_number * this->top_k * sizeof(T2);
    DataCopyPad(this->indicesLocal, this->indicesGM[in_offset], this->copyParams, this->extParams2);
    this->indices_inque.template EnQue(this->indicesLocal);

    if constexpr (PROBS) {
        LocalTensor<T3> temp_probs_tensor = this->probs_inque.template AllocTensor<T3>();
        this->copyParams.blockLen = out_tokens_number * this->top_k * sizeof(T3);
        DataCopyPad(temp_probs_tensor, this->probsGM[in_offset], this->copyParams, this->extParams3);
        this->probs_inque.template EnQue(temp_probs_tensor);
        temp_probs_tensor = this->probs_inque.template DeQue<T3>();
        if constexpr (!IsSameType<T3, float>::value) {
            Cast(this->probs_tensor, temp_probs_tensor, RoundMode::CAST_NONE, out_tokens_number * this->top_k);
            this->probs_inque.FreeTensor(temp_probs_tensor);
            PipeBarrier<PIPE_V>();
        } else {
            this->probs_tensor = temp_probs_tensor;
        }
    }
    this->indicesLocal = this->indices_inque.template DeQue<T2>();

    for (int64_t out_token_idx = 0; out_token_idx < out_tokens_number; ++out_token_idx) {
        CalSingleOutToken(out_token_idx * this->top_k, out_offset + out_token_idx);
    }
    // Free Tensor
    this->indices_inque.FreeTensor(this->indicesLocal);
    if constexpr (PROBS && IsSameType<T3, float>::value) {
        this->probs_inque.FreeTensor(this->probs_tensor);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CalSingleOutToken(
    const int64_t start_token, const int64_t out_token_idx)
{
    for (int64_t h_index = 0; h_index < this->hidden_splited_num; ++h_index) {
        CalPartOutToken(start_token, h_index, this->hidden_splited_length, out_token_idx);
    }
    // Handle the tail block when a full hidden_size does not fit in one pass
    if (this->hidden_splited_remain > 0) {
        CalPartOutToken(start_token, this->hidden_splited_num, this->hidden_splited_remain, out_token_idx);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CalPartOutToken(
    const int64_t start_token, const int64_t h_index, const int64_t h_length, const int64_t out_token_index)
{
    if constexpr (IsSameType<T1, float>::value) {
        this->token_tensor0 = this->outque.template AllocTensor<T1>();
    }
    PipeBarrier<PIPE_ALL>();
    int64_t end_token = start_token + this->top_k;
    T2 cal_token_idx = this->indicesLocal.GetValue(start_token);

    // Handle the first token
    // 无效索引哨兵（< 0 或 >= num_out_tokens）跳过累加：permute 侧对 masked token /
    // 非法 topk_ids 条目写 -1，必须补下界，否则 -1 < num_out_tokens 误判有效，
    // CopyTokenIn 负偏移越界读且垃圾值污染输出行
    if (cal_token_idx >= 0 && cal_token_idx < this->num_out_tokens) {
        AccumulateValidToken<true>(cal_token_idx, start_token, h_index, h_length);
    } else {
        PipeBarrier<PIPE_V>();
        Duplicate(this->token_tensor0, static_cast<float>(0), h_length);
    }

    // Handle the remaining tokens
    for (int64_t token_index = start_token + 1; token_index < end_token; ++token_index) {
        cal_token_idx = this->indicesLocal.GetValue(token_index);
        // 与首 token 一致：-1 等无效哨兵必须跳过，否则负偏移越界读
        if (cal_token_idx >= 0 && cal_token_idx < this->num_out_tokens) {
            AccumulateValidToken<false>(cal_token_idx, token_index, h_index, h_length);
        }
    }

    if (this->shared_expert_num > 0U) {
        AccumulateSharedTokens(out_token_index, h_index, h_length);
    }

    // Write out the computed result
    CopyOut(out_token_index, h_index, h_length);
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void
KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::AccumulateSharedTokens(
    int64_t out_token_index, int64_t h_index, int64_t h_length)
{
    const int64_t global_out_token_index = this->out_token_offset + out_token_index;
    if constexpr (!IsSameType<T1, float>::value) {
        // Match the unfused reference's rounding boundaries:
        // T1(T1(routed sum) + T1(shared sum)), not T1(routed sum + shared sum).
        // The distinction matters when the two branches nearly cancel.
        // VECCALC scratch has a fixed lifetime. Input/output queues remain
        // exclusively GM transfer queues and never hold saved branch values.
        PipeBarrier<PIPE_V>();
        Cast(this->branch_round_tensor, this->token_tensor0, RoundMode::CAST_RINT, h_length);
        PipeBarrier<PIPE_V>();
        Cast(this->token_tensor0, this->branch_round_tensor, RoundMode::CAST_NONE, h_length);
        PipeBarrier<PIPE_V>();

        // Keep token_tensor0 as the rounded routed result throughout.
        Duplicate(this->shared_sum_tensor, 0.0f, h_length);
        for (uint32_t shared_idx = 0U; shared_idx < this->shared_expert_num; ++shared_idx) {
            CopySharedTokenIn(shared_idx, global_out_token_index, h_index, h_length);
            LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();
            PipeBarrier<PIPE_V>();
            Cast(this->token_tensor1, tokensLocal, RoundMode::CAST_NONE, h_length);
            PipeBarrier<PIPE_V>();
            this->tokens_inque.FreeTensor(tokensLocal);
            Add(this->shared_sum_tensor, this->shared_sum_tensor, this->token_tensor1, h_length);
            PipeBarrier<PIPE_V>();
        }

        Cast(this->branch_round_tensor, this->shared_sum_tensor, RoundMode::CAST_RINT, h_length);
        PipeBarrier<PIPE_V>();
        Cast(this->token_tensor1, this->branch_round_tensor, RoundMode::CAST_NONE, h_length);
        PipeBarrier<PIPE_V>();
        Add(this->token_tensor0, this->token_tensor0, this->token_tensor1, h_length);
    } else {
        for (uint32_t shared_idx = 0U; shared_idx < this->shared_expert_num; ++shared_idx) {
            CopySharedTokenIn(shared_idx, global_out_token_index, h_index, h_length);
            PipeBarrier<PIPE_V>();
            CalSharedToken(h_length);
        }
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
template <bool FIRST>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::AccumulateValidToken(
    T2 tokenIndex, int64_t probIndex, int64_t hIndex, int64_t hLength)
{
    float probsValue = 0;
    if constexpr (PROBS) {
        probsValue = this->probs_tensor.GetValue(probIndex);
    }

    CopyTokenIn(tokenIndex, hIndex, hLength);
    PipeBarrier<PIPE_V>();
    if constexpr (FIRST) {
        CalFirstToken(probsValue, hLength);
    } else {
        CalToken(probsValue, hLength);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CopyTokenIn(
    const T2 in_token_index, const int64_t h_index, const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template AllocTensor<T1>();
    if constexpr (BLOCKED_COLUMNS > 0) {
        // 跨列块读取同一路由槽位的各段特征，在 UB 中拼成连续片段。
        const int64_t column = h_index * this->hidden_splited_length;
        const int64_t source = (column / BLOCKED_COLUMNS) * this->blocked_row_stride * BLOCKED_COLUMNS +
                               static_cast<int64_t>(in_token_index) * BLOCKED_COLUMNS;
        DataCopyExtParams blockedCopy{
            static_cast<uint16_t>(h_length / BLOCKED_COLUMNS), static_cast<uint32_t>(BLOCKED_COLUMNS * sizeof(T1)),
            static_cast<uint32_t>((this->blocked_row_stride - 1) * BLOCKED_COLUMNS * sizeof(T1)), 0, 0};
        DataCopyPad(tokensLocal, this->tokensGM[source], blockedCopy, this->extParams1);
        this->tokens_inque.template EnQue(tokensLocal);
        return;
    }
    int64_t offset = in_token_index * this->hidden_size + h_index * this->hidden_splited_length;

    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(tokensLocal, this->tokensGM[offset], h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(tokensLocal, this->tokensGM[offset], this->copyParams, this->extParams1);
    }

    this->tokens_inque.template EnQue(tokensLocal);
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CopySharedTokenIn(
    const int64_t shared_expert_index, const int64_t out_token_index, const int64_t h_index, const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template AllocTensor<T1>();
    int64_t offset = (shared_expert_index * this->out_token_count + out_token_index) * this->hidden_size +
                     h_index * this->hidden_splited_length;
    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(tokensLocal, this->sharedTokensGM[offset], h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(tokensLocal, this->sharedTokensGM[offset], this->copyParams, this->extParams1);
    }
    this->tokens_inque.template EnQue(tokensLocal);
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CalFirstToken(
    const float prob_value, const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor0, tokensLocal, RoundMode::CAST_NONE, h_length);
    } else {
        uint64_t byteAlign32 = (h_length * sizeof(float) + BLOCK_SIZE - 1) & ~(BLOCK_SIZE - 1);
        DataCopy(this->token_tensor0, tokensLocal, byteAlign32 / sizeof(float));
    }

    this->tokens_inque.FreeTensor(tokensLocal);

    if constexpr (PROBS) {
        PipeBarrier<PIPE_V>();
        Muls(this->token_tensor0, this->token_tensor0, prob_value, h_length);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CalToken(
    const float prob_value, const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor1, tokensLocal, RoundMode::CAST_NONE, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
        if constexpr (PROBS) {
            PipeBarrier<PIPE_V>();
            Muls(this->token_tensor1, this->token_tensor1, prob_value, h_length);
        }
        PipeBarrier<PIPE_V>();
        Add(this->token_tensor0, this->token_tensor0, this->token_tensor1, h_length);
    } else {
        if constexpr (PROBS) {
            Muls(tokensLocal, tokensLocal, prob_value, h_length);
            PipeBarrier<PIPE_V>();
        }
        Add(this->token_tensor0, this->token_tensor0, tokensLocal, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void
KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CalSharedToken(const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor1, tokensLocal, RoundMode::CAST_NONE, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
        PipeBarrier<PIPE_V>();
        Add(this->token_tensor0, this->token_tensor0, this->token_tensor1, h_length);
    } else {
        Add(this->token_tensor0, this->token_tensor0, tokensLocal, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, uint32_t BLOCKED_COLUMNS, bool UseA3UbBudget>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, BLOCKED_COLUMNS, UseA3UbBudget>::CopyOut(
    const int64_t out_token_index, const int64_t h_index, const int64_t h_length)
{
    LocalTensor<T1> temp_out_tensors;
    if constexpr (!IsSameType<T1, float>::value) {
        temp_out_tensors = this->outque.template AllocTensor<T1>();
        PipeBarrier<PIPE_V>();
        Cast(temp_out_tensors, this->token_tensor0, RoundMode::CAST_RINT, h_length);
    } else {
        temp_out_tensors = this->token_tensor0;
    }

    this->outque.template EnQue<T1>(temp_out_tensors);
    temp_out_tensors = this->outque.template DeQue<T1>();

    int64_t offset = out_token_index * this->hidden_size + h_index * this->hidden_splited_length;
    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(this->outGM[offset], temp_out_tensors, h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(this->outGM[offset], temp_out_tensors, this->copyParams);
    }

    this->outque.FreeTensor(temp_out_tensors);
}
#endif  // MOE_TOKEN_UNPERMUTE_MC2
