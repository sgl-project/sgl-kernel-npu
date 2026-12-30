/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sgl_kv_quant_sparse_flash_attention.cpp
 * \brief
 */

// The top-level AscendC build does not define the event identifiers that the
// original OPP generator injected for the cube implementation.
#ifndef EVENT_ID0
#define EVENT_ID0 0
#endif
#ifndef EVENT_ID1
#define EVENT_ID1 1
#endif
#ifndef EVENT_ID2
#define EVENT_ID2 2
#endif
#ifndef EVENT_ID3
#define EVENT_ID3 3
#endif
#ifndef EVENT_ID4
#define EVENT_ID4 4
#endif
#ifndef EVENT_ID5
#define EVENT_ID5 5
#endif
#ifndef EVENT_ID6
#define EVENT_ID6 6
#endif
#ifndef EVENT_ID7
#define EVENT_ID7 7
#endif

#include "kernel_operator.h"
#include "sgl_kv_quant_sparse_flash_attention_template_tiling_key.h"
#if (__CCE_AICORE__ == 310)
#include "arch35/sgl_kv_quant_sparse_flash_attention_kernel_mla.h"
#else
#include "arch22/sgl_kv_quant_sparse_flash_attention_kernel_mla.h"
#endif

using namespace AscendC;

#if (__CCE_AICORE__ == 310)
#if defined(__DAV_C310_CUBE__)
#define QSFA_OP_IMPL(templateClass, tilingdataClass, ...)                                                             \
    do {                                                                                                              \
        using CubeBlockType =                                                                                         \
            typename std::conditional<g_coreType == AscendC::AIC, BaseApi::QSFAMatmulService<__VA_ARGS__>,            \
                                      BaseApi::QSFAMatmulServiceDummy<__VA_ARGS__>>::type;                            \
        using VecBlockType =                                                                                          \
            typename std::conditional<g_coreType == AscendC::AIC, BaseApi::QSFAVectorServiceDummy<__VA_ARGS__>,       \
                                      BaseApi::QSFAVectorService<__VA_ARGS__>>::type;                                 \
        templateClass<CubeBlockType, VecBlockType> op;                                                                \
        op.Init(query, queryRope, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery, \
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, nullptr, &tPipe);                     \
        op.Process();                                                                                                 \
    } while (0)
#else
#define QSFA_OP_IMPL(templateClass, tilingdataClass, ...)                                                             \
    do {                                                                                                              \
        using CubeBlockType =                                                                                         \
            typename std::conditional<g_coreType == AscendC::AIC, BaseApi::QSFAMatmulService<__VA_ARGS__>,            \
                                      BaseApi::QSFAMatmulServiceDummy<__VA_ARGS__>>::type;                            \
        using VecBlockType =                                                                                          \
            typename std::conditional<g_coreType == AscendC::AIC, BaseApi::QSFAVectorServiceDummy<__VA_ARGS__>,       \
                                      BaseApi::QSFAVectorService<__VA_ARGS__>>::type;                                 \
        templateClass<CubeBlockType, VecBlockType> op;                                                                \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tilingDataIn, tiling);                                           \
        const tilingdataClass *__restrict tilingData = &tilingDataIn;                                                 \
        op.Init(query, queryRope, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery, \
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tilingData, &tPipe);                  \
        op.Process();                                                                                                 \
    } while (0)
#endif
#else
#define QSFA_OP_IMPL(templateClass, tilingdataClass, ...)                                                     \
    do {                                                                                                      \
        templateClass<QSFAType<__VA_ARGS__>> op;                                                              \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tiling_data_in, tiling);                                 \
        const tilingdataClass *__restrict tiling_data = &tiling_data_in;                                      \
        op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,    \
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling_data, tiling, &tPipe); \
        op.Process();                                                                                         \
    } while (0)
#endif

#if (__CCE_AICORE__ == 310)
template <int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G,
          bool NO_ROPE, bool IS_VEC_S2PHYADDR>
__aicore__ inline void DispatchKernelDtype310Impl(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                                  __gm__ uint8_t *sparseIndices, __gm__ uint8_t *keyScale,
                                                  __gm__ uint8_t *valueScale, __gm__ uint8_t *blocktable,
                                                  __gm__ uint8_t *actualSeqLengthsQuery,
                                                  __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *queryRope,
                                                  __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                                  __gm__ uint8_t *softmaxSum, __gm__ uint8_t *user,
                                                  __gm__ uint8_t *tiling, TPipe &tPipe)
{
    if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN &&
                  ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        QSFA_OP_IMPL(BaseApi::SglKvQuantSparseFlashAttentionMla, SglKvQuantSparseFlashAttentionTilingDataMla,
                     bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t, FLASH_DECODE, PAGE_ATTENTION,
                     static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
                     static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_HIFLOAT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        QSFA_OP_IMPL(BaseApi::SglKvQuantSparseFlashAttentionMla, SglKvQuantSparseFlashAttentionTilingDataMla,
                     bfloat16_t, hifloat8_t, float, bfloat16_t, FLASH_DECODE, PAGE_ATTENTION,
                     static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
                     static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_INT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        QSFA_OP_IMPL(BaseApi::SglKvQuantSparseFlashAttentionMla, SglKvQuantSparseFlashAttentionTilingDataMla,
                     bfloat16_t, int8_t, float, bfloat16_t, FLASH_DECODE, PAGE_ATTENTION,
                     static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
                     static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        QSFA_OP_IMPL(BaseApi::SglKvQuantSparseFlashAttentionMla, SglKvQuantSparseFlashAttentionTilingDataMla, half,
                     fp8_e4m3fn_t, float, half, FLASH_DECODE, PAGE_ATTENTION, static_cast<QSFA_LAYOUT>(LAYOUT_T),
                     static_cast<QSFA_LAYOUT>(KV_LAYOUT_T), static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G,
                     NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_HIFLOAT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        QSFA_OP_IMPL(BaseApi::SglKvQuantSparseFlashAttentionMla, SglKvQuantSparseFlashAttentionTilingDataMla, half,
                     hifloat8_t, float, half, FLASH_DECODE, PAGE_ATTENTION, static_cast<QSFA_LAYOUT>(LAYOUT_T),
                     static_cast<QSFA_LAYOUT>(KV_LAYOUT_T), static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G,
                     NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_INT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        QSFA_OP_IMPL(BaseApi::SglKvQuantSparseFlashAttentionMla, SglKvQuantSparseFlashAttentionTilingDataMla, half,
                     int8_t, float, half, FLASH_DECODE, PAGE_ATTENTION, static_cast<QSFA_LAYOUT>(LAYOUT_T),
                     static_cast<QSFA_LAYOUT>(KV_LAYOUT_T), static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G,
                     NO_ROPE, IS_VEC_S2PHYADDR);
    }
}

template <int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__aicore__ inline void DispatchKernelDtype310(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                              __gm__ uint8_t *sparseIndices, __gm__ uint8_t *keyScale,
                                              __gm__ uint8_t *valueScale, __gm__ uint8_t *blocktable,
                                              __gm__ uint8_t *actualSeqLengthsQuery, __gm__ uint8_t *actualSeqLengthsKV,
                                              __gm__ uint8_t *queryRope, __gm__ uint8_t *attentionOut,
                                              __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
                                              __gm__ uint8_t *user, __gm__ uint8_t *tiling, TPipe &tPipe)
{
    GET_TILING_DATA_WITH_STRUCT(SglKvQuantSparseFlashAttentionTilingDataMla, dispatchTiling, tiling);
    const SglKvQuantSparseFlashAttentionTilingDataMla *meta = &dispatchTiling;
    constexpr auto kvDtype = ORIG_DTYPE_KEY;
    constexpr bool isInt8 = kvDtype == DT_INT8;
    constexpr bool isFp8E4M3 = kvDtype == DT_FLOAT8_E4M3FN;
    const bool noRope = meta->baseParams.dSizeVInput == qsfa_a5::kNoRopePackedBytes;
    if constexpr (PAGE_ATTENTION && (isInt8 || isFp8E4M3)) {
        if (qsfa_a5::SupportsAddressPrecomputeKv(isInt8, isFp8E4M3, noRope) &&
            qsfa_a5::CanPrecomputeAddresses(meta->baseParams.blockSize, meta->baseParams.maxBlockNumPerBatch,
                                            meta->baseParams.sparseBlockCount, meta->baseParams.sparseMode, IS_SPLIT_G,
                                            noRope)) {
            if (noRope) {
                DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE,
                                           IS_SPLIT_G, true, true>(
                    query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
                    actualSeqLengthsKV, queryRope, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
            } else if constexpr (isInt8) {
                DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE,
                                           IS_SPLIT_G, false, true>(
                    query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
                    actualSeqLengthsKV, queryRope, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
            }
            return;
        }
    }
    if constexpr (isInt8 || isFp8E4M3) {
        if (noRope) {
            DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G,
                                       true, false>(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
                                                    actualSeqLengthsQuery, actualSeqLengthsKV, queryRope, attentionOut,
                                                    softmaxMax, softmaxSum, user, tiling, tPipe);
            return;
        }
    }
    DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G, false,
                               false>(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
                                      actualSeqLengthsQuery, actualSeqLengthsKV, queryRope, attentionOut, softmaxMax,
                                      softmaxSum, user, tiling, tPipe);
}
#endif

#if (__CCE_AICORE__ != 310)
template <typename Q, int FLASH_DECODE, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, bool NO_ROPE,
          bool ADAPTIVE_ADDRESSES>
__aicore__ inline void DispatchKernelArch22(__gm__ uint8_t *query, __gm__ uint8_t *queryRope, __gm__ uint8_t *key,
                                            __gm__ uint8_t *value, __gm__ uint8_t *sparseIndices,
                                            __gm__ uint8_t *keyScale, __gm__ uint8_t *valueScale,
                                            __gm__ uint8_t *blocktable, __gm__ uint8_t *actualSeqLengthsQuery,
                                            __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *attentionOut,
                                            __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
                                            __gm__ uint8_t *user, __gm__ uint8_t *tiling, TPipe &tPipe)
{
    using BaseType = QSFAType<Q, int8_t, Q, FLASH_DECODE, static_cast<QSFA_LAYOUT>(LAYOUT_T),
                              static_cast<QSFA_LAYOUT>(KV_LAYOUT_T), TEMPLATE_MODE, NO_ROPE>;
    using KernelType = typename QSFAAddressTableType<BaseType, ADAPTIVE_ADDRESSES>::type;
    SglKvQuantSparseFlashAttentionMla<KernelType> op;
    GET_TILING_DATA_WITH_STRUCT(SglKvQuantSparseFlashAttentionTilingDataMla, tilingData, tiling);
    op.Init(query, queryRope, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
            actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, &tilingData, tiling, &tPipe);
    op.Process();
}
#endif

template <int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__global__ __aicore__ void sgl_kv_quant_sparse_flash_attention(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *sparseIndices,
    __gm__ uint8_t *keyScale, __gm__ uint8_t *valueScale, __gm__ uint8_t *blocktable,
    __gm__ uint8_t *actualSeqLengthsQuery, __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *queryRope,
    __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum, __gm__ uint8_t *workspace,
    __gm__ uint8_t *tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    TPipe tPipe;
    __gm__ uint8_t *user = GetUserWorkspace(workspace);
#if (__CCE_AICORE__ == 310)
    DispatchKernelDtype310<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G>(
        query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery, actualSeqLengthsKV,
        queryRope, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
#else
    using Q = typename std::conditional<ORIG_DTYPE_QUERY == DT_FLOAT16, half, bfloat16_t>::type;
    GET_TILING_DATA_WITH_STRUCT(SglKvQuantSparseFlashAttentionTilingDataMla, dispatchTiling, tiling);
    const SglKvQuantSparseFlashAttentionTilingDataMla *meta = &dispatchTiling;
    if (meta->baseParams.dSizeVInput == 528) {
        if (meta->baseParams.sparseBlockCount >= 256 &&
            (meta->baseParams.maxBlockNumPerBatch > 256 || meta->baseParams.sparseBlockCount > 2560)) {
            DispatchKernelArch22<Q, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, true, true>(
                query, queryRope, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
        } else {
            DispatchKernelArch22<Q, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, true, false>(
                query, queryRope, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
        }
    } else {
        DispatchKernelArch22<Q, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, false, false>(
            query, queryRope, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
            actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
    }
#endif
}
