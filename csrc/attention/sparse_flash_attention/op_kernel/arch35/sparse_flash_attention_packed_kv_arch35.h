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
 * \file sparse_flash_attention_packed_kv_arch35.h
 * \brief Gather packed BF16 MLA rows into UB and publish the NZ tile directly in L1.
 */
#ifndef SPARSE_FLASH_ATTENTION_PACKED_KV_ARCH35_H
#define SPARSE_FLASH_ATTENTION_PACKED_KV_ARCH35_H

#include "c_api/asc_simd.h"
#include "sparse_flash_attention_common_arch35.h"

namespace BaseApi {
namespace SfaPackedKv {
using namespace AscendC;

constexpr uint32_t LATENT_DIM = 512;
constexpr uint32_t ROPE_DIM = 64;
constexpr uint32_t KV_DIM = LATENT_DIM + ROPE_DIM;
constexpr uint32_t NZ_WIDTH = 16;
constexpr uint32_t NZ_BLOCKS = KV_DIM / NZ_WIDTH;
constexpr uint32_t VECTOR_WIDTH = 128;

// ND [Rows, 576] -> NZ [36, Rows + 1, 16]. Skip the padding row on the L1 copy.
template <uint32_t Rows>
__simd_vf__ inline void PackNdToNz(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src)
{
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    uint32_t remaining = ROPE_DIM;
    vector_bool ropeMask = asc_update_mask_b16(remaining);
    asc_store_align_config_post store{};
    store.block_stride = Rows + 1;
    store.repeat_stride = 1;
#pragma unroll
    for (uint16_t k = 0; k < LATENT_DIM; k += 2 * VECTOR_WIDTH) {
        __ubuf__ bfloat16_t* src0 = src + k;
        __ubuf__ bfloat16_t* src1 = src0 + VECTOR_WIDTH;
        __ubuf__ bfloat16_t* dst0 = dst + k * (Rows + 1);
        __ubuf__ bfloat16_t* dst1 = dst0 + VECTOR_WIDTH * (Rows + 1);
#pragma unroll
        for (uint16_t i = 0; i < Rows; ++i) {
            vector_bfloat16_t lhs, rhs;
            asc_loadalign_postupdate(lhs, src0, KV_DIM);
            asc_loadalign_postupdate(rhs, src1, KV_DIM);
            vsstb(lhs, dst0, store.config, all, POST_UPDATE);
            vsstb(rhs, dst1, store.config, all, POST_UPDATE);
        }
    }
    __ubuf__ bfloat16_t* ropeSrc = src + LATENT_DIM;
    __ubuf__ bfloat16_t* ropeDst = dst + LATENT_DIM * (Rows + 1);
#pragma unroll
    for (uint16_t i = 0; i < Rows; ++i) {
        vector_bfloat16_t rope;
        asc_loadalign_postupdate(rope, ropeSrc, KV_DIM);
        vsstb(rope, ropeDst, store.config, ropeMask, POST_UPDATE);
    }
}

// Only the packed specializations allocate these buffers and pipeline events.
template <SFATemplateMode Mode, bool Enabled = Config<Mode>::ENABLED>
class Writer {};

template <SFATemplateMode Mode>
class Writer<Mode, true> {
    using Params = Config<Mode>;
    static constexpr uint32_t ROWS = Params::TILE_ROWS;
    static constexpr uint32_t ND_SLOTS = Params::ND_SLOTS;
    static constexpr uint32_t NZ_SLOTS = Params::NZ_SLOTS;
    // The masked last RoPE store uses a full vector load.
    static constexpr uint32_t ND_BYTES = (ROWS * KV_DIM + VECTOR_WIDTH) * sizeof(bfloat16_t);
    static constexpr uint32_t NZ_BYTES = (ROWS + 1) * KV_DIM * sizeof(bfloat16_t);
    TBuf<> nd_[ND_SLOTS];
    TBuf<> nz_[NZ_SLOTS];
    TEventID ndFree_[ND_SLOTS];
    TEventID ndReady_[ND_SLOTS];
    TEventID nzFree_[NZ_SLOTS];
    TEventID nzReady_[NZ_SLOTS];

public:
    __aicore__ inline void Init(TPipe* pipe)
    {
        for (uint32_t i = 0; i < ND_SLOTS; ++i) {
            pipe->InitBuffer(nd_[i], ND_BYTES);
            ndFree_[i] = pipe->AllocEventID<HardEvent::V_MTE2>();
            ndReady_[i] = pipe->AllocEventID<HardEvent::MTE2_V>();
            SetFlag<HardEvent::V_MTE2>(ndFree_[i]);
        }
        for (uint32_t i = 0; i < NZ_SLOTS; ++i) {
            pipe->InitBuffer(nz_[i], NZ_BYTES);
            nzFree_[i] = pipe->AllocEventID<HardEvent::MTE3_V>();
            nzReady_[i] = pipe->AllocEventID<HardEvent::V_MTE3>();
            SetFlag<HardEvent::MTE3_V>(nzFree_[i]);
        }
    }

    __aicore__ inline void Uninit(TPipe* pipe)
    {
        for (uint32_t i = 0; i < ND_SLOTS; ++i) {
            WaitFlag<HardEvent::V_MTE2>(ndFree_[i]);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(ndFree_[i]);
            pipe->ReleaseEventID<HardEvent::MTE2_V>(ndReady_[i]);
        }
        for (uint32_t i = 0; i < NZ_SLOTS; ++i) {
            WaitFlag<HardEvent::MTE3_V>(nzFree_[i]);
            pipe->ReleaseEventID<HardEvent::MTE3_V>(nzFree_[i]);
            pipe->ReleaseEventID<HardEvent::V_MTE3>(nzReady_[i]);
        }
    }

    __aicore__ inline LocalTensor<bfloat16_t> Acquire(uint32_t tile)
    {
        const uint32_t index = tile % ND_SLOTS;
        WaitFlag<HardEvent::V_MTE2>(ndFree_[index]);
        return nd_[index].template Get<bfloat16_t>();
    }

    __aicore__ inline void Write(uint32_t tile, LocalTensor<bfloat16_t> l1, uint32_t row, uint32_t count,
                                 uint32_t pitch)
    {
        const uint32_t in = tile % ND_SLOTS;
        const uint32_t out = tile % NZ_SLOTS;
        SetFlag<HardEvent::MTE2_V>(ndReady_[in]);
        WaitFlag<HardEvent::MTE2_V>(ndReady_[in]);
        if (unlikely(count == 0)) {
            SetFlag<HardEvent::V_MTE2>(ndFree_[in]);
            return;
        }
        auto nd = nd_[in].template Get<bfloat16_t>();
        auto nz = nz_[out].template Get<bfloat16_t>();
        WaitFlag<HardEvent::MTE3_V>(nzFree_[out]);
        PackNdToNz<ROWS>((__ubuf__ bfloat16_t*)nz.GetPhyAddr(), (__ubuf__ bfloat16_t*)nd.GetPhyAddr());
        SetFlag<HardEvent::V_MTE2>(ndFree_[in]);
        SetFlag<HardEvent::V_MTE3>(nzReady_[out]);
        WaitFlag<HardEvent::V_MTE3>(nzReady_[out]);
        auto dst = l1[row * NZ_WIDTH];
        CopyUbufToCbuf((__cbuf__ bfloat16_t*)dst.GetPhyAddr(), (__ubuf__ bfloat16_t*)nz.GetPhyAddr(),
                       NZ_BLOCKS, count, ROWS + 1 - count, pitch - count);
        SetFlag<HardEvent::MTE3_V>(nzFree_[out]);
    }
};
} // namespace SfaPackedKv
} // namespace BaseApi

#endif // SPARSE_FLASH_ATTENTION_PACKED_KV_ARCH35_H
