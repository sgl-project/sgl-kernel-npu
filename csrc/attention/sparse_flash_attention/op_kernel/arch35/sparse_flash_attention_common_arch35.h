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
 * \file sparse_flash_attention_common_arch35.h
 * \brief
 */
#ifndef SPARSE_FLASH_ATTENTION_COMMON_ARCH35_H
#define SPARSE_FLASH_ATTENTION_COMMON_ARCH35_H
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"

constexpr uint64_t BLOCK_BYTE = 32;
constexpr uint32_t NEGATIVE_MIN_VALUE_FP32 = 0xFF7FFFFF;

constexpr uint32_t L0AB_SHARED_SIZE_64K = 65536;   // 65536表示64*1024
constexpr uint32_t L0C_SHARED_SIZE_256K = 262144;  // 262144表示256 * 1024

constexpr uint32_t BUFFER_SIZE_16K = 16384;    // 16384表示16 * 1024
constexpr uint32_t BUFFER_SIZE_32K = 32768;    // 32768表示32 * 1024
constexpr uint32_t BUFFER_SIZE_128K = 131072;  // 131072表示128 * 1024

constexpr uint32_t CV_RATIO = 2;
constexpr uint64_t SYNC_MODE = 4;

static constexpr uint32_t SFA_SYNC_MODE0 = 0;

enum class SFA_LAYOUT {
    BSND = 0,
    TND = 1,
    PA_BSND = 2,
};

enum class SFATemplateMode {
    SWA_TEMPLATE_MODE = 0,
    CFA_TEMPLATE_MODE = 1,
    SCFA_TEMPLATE_MODE = 2,
    PACKED_KV_SMALL_G = 3, // BF16 PA, 8 or 16 query heads
    PACKED_KV_LARGE_G = 4, // BF16 PA, 32 or 64 query heads
};

namespace BaseApi {
namespace SfaPackedKv {
template <SFATemplateMode Mode>
struct Config {
    static constexpr bool SMALL = Mode == SFATemplateMode::PACKED_KV_SMALL_G;
    static constexpr bool ENABLED = SMALL || Mode == SFATemplateMode::PACKED_KV_LARGE_G;
    static constexpr uint32_t MAX_HEADS_PER_AIV = (SMALL ? 16U : 64U) / CV_RATIO;
    static constexpr uint32_t TILE_ROWS = SMALL ? 32U : 16U;
    static constexpr uint32_t ND_SLOTS = 2;
    // Larger head groups consume more UB for BMM2 and its FP32 accumulator.
    static constexpr uint32_t NZ_SLOTS = SMALL ? 2U : 1U;
};

// IDs 0..2 are P-ready, 3..5 belong to BMM buffers, 15 is the tiling message.
// Both AIVs must publish ready, even when one AIV owns no rows on the tail.
constexpr uint32_t READY_BASE = 6;
constexpr uint32_t EMPTY_BASE = 12;
constexpr uint32_t L1_SLOTS = 3;
constexpr uint32_t AIV_OFFSET = 16;

} // namespace SfaPackedKv
__aicore__ constexpr uint64_t Align2Func(uint64_t data)
{
    return (data + 1UL) >> 1UL << 1UL;  // 向上2对齐, +1移位2
}

__aicore__ constexpr uint64_t Align8Func(uint64_t data)
{
    return (data + 7UL) >> 3UL << 3UL;  // 向上8对齐, +7移位3
}

__aicore__ constexpr uint64_t Align16Func(uint64_t data)
{
    return (data + 15UL) >> 4UL << 4UL;  // 向上16对齐, +15移位4
}

__aicore__ constexpr uint64_t Align64Func(uint64_t data)
{
    return (data + 63UL) >> 6UL << 6UL;  // 向上64对齐, +63移位6
}
}  // namespace BaseApi

#define TEMPLATE_INTF                                                                                                \
    template <typename Q_T, typename KV_T, typename T, typename OUTPUT_T, bool isFd, bool isPa, SFA_LAYOUT LAYOUT_T, \
              SFA_LAYOUT KV_LAYOUT_T, SFATemplateMode TEMPLATE_MODE, bool IS_SPLIT_G>

#define TEMPLATE_INTF_ARGS Q_T, KV_T, T, OUTPUT_T, isFd, isPa, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G

#define CUBE_BLOCK_TRAITS_TYPE_FIELDS(X) \
    X(Q_T)                               \
    X(KV_T)                              \
    X(T)                                 \
    X(OUTPUT_T)

#define CUBE_BLOCK_TRAITS_CONST_FIELDS(X)                                  \
    X(isFd, bool, false)                                                   \
    X(isPa, bool, true)                                                    \
    X(LAYOUT_T, SFA_LAYOUT, SFA_LAYOUT::BSND)                              \
    X(KV_LAYOUT_T, SFA_LAYOUT, SFA_LAYOUT::PA_BSND)                        \
    X(TEMPLATE_MODE, SFATemplateMode, SFATemplateMode::SCFA_TEMPLATE_MODE) \
    X(IS_SPLIT_G, bool, false)

/* 1. 生成带默认值的模版Template */
#define GEN_TYPE_PARAM(name) typename name,
#define GEN_CONST_PARAM(name, type, default_val) type name = default_val,

#define TEMPLATES_DEF                                                                                                  \
    template <CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TYPE_PARAM) CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_CONST_PARAM) bool end = \
                  true>

/* 2. 生成不带默认值的模版Template */
#define GEN_TEMPLATE_TYPE_NODEF(name) typename name,
#define GEN_TEMPLATE_CONST_NODEF(name, type, default_val) type name,
#define TEMPLATES_DEF_NO_DEFAULT                                     \
    template <CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TEMPLATE_TYPE_NODEF) \
                  CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TEMPLATE_CONST_NODEF) bool end>

/* 3. 生成有默认值的Args */
#define GEN_ARG_NAME(name, ...) name,
#define TEMPLATE_ARGS                           \
    CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_ARG_NAME) \
    CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_ARG_NAME) end

#endif  // SPARSE_FLASH_ATTENTION_COMMON_ARCH35_H
