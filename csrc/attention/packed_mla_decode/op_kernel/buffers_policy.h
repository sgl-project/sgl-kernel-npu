/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

/*!
 * \file buffers_policy.h
 * \brief 综合管理buffer的内存和同步
 */
#ifndef BUFFERS_POLICY_H
#define BUFFERS_POLICY_H

#include "attn_buffer_manager.h"
#define NUM_2 2
#define NUM_3 3
#define NUM_4 4
// Q复用 KV复用
// 申请单块buffer
namespace fa_base_matmul {
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC,
          SyncMode syncMode = SyncMode::SET_WAIT_FLAG, IdSource idSource = IdSource::INTERNAL>
class BuffersPolicySingleBuffer {
public:
    __aicore__ inline void Init(BufferManager<bufferType>& bufferManager, uint32_t size, uint32_t id = 0U)
    {
        buffer_ = bufferManager.template AllocBuffer<syncType, syncMode>(size);
        if constexpr (idSource == IdSource::INTERNAL) {
            buffer_.template Init<idSource>();
        } else if constexpr (idSource == IdSource::EXTERNAL) {
            buffer_.template Init<idSource>(id);
        }
    }

    __aicore__ inline void Uninit(BufferManager<bufferType>& bufferManager)
    {
        buffer_.template UnInit<idSource>();
        bufferManager.template FreeBuffer<syncType, syncMode>(buffer_);
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& Get()
    {
        return buffer_;
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetPre()
    {
        return Get();
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetReused()
    {
        return Get();
    }

private:
    Buffer<bufferType, syncType, syncMode> buffer_;
};

// 申请2个buffer，乒乓轮转
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC,
          SyncMode syncMode = SyncMode::SET_WAIT_FLAG, IdSource idSource = IdSource::INTERNAL>
class BuffersPolicyDB {
public:
    __aicore__ inline void Init(BufferManager<bufferType>& bufferManager, uint32_t size, uint32_t pingId = 0U,
                                uint32_t pongId = 0U)
    {
        ping_ = bufferManager.template AllocBuffer<syncType, syncMode>(size);
        pong_ = bufferManager.template AllocBuffer<syncType, syncMode>(size);

        if constexpr (idSource == IdSource::INTERNAL) {
            ping_.template Init<idSource>();
            pong_.template Init<idSource>();
        } else if constexpr (idSource == IdSource::EXTERNAL) {
            ping_.template Init<idSource>(pingId);
            pong_.template Init<idSource>(pongId);
        }
    }

    template <uint32_t startBankId>
    __aicore__ inline void Init(DualBankBufferManager<bufferType>& dualBankBufferManager, uint32_t size)
    {
        static_assert(startBankId == 0 || startBankId == 1,
                      "startBankId must be BANK0_START_ID(0) or BANK1_START_ID(1)!");
        ping_ = dualBankBufferManager.template AllocBuffer<syncType, startBankId>(size);
        pong_ = dualBankBufferManager.template AllocBuffer<syncType, (startBankId ^ 1)>(size);

        ping_.Init();
        pong_.Init();
    }

    template <uint32_t startBankId>
    __aicore__ inline void Uninit(DualBankBufferManager<bufferType>& dualBankBufferManager)
    {
        static_assert(startBankId == 0 || startBankId == 1,
                      "startBankId must be BANK0_START_ID(0) or BANK1_START_ID(1)!");
        ping_.UnInit();
        pong_.UnInit();

        dualBankBufferManager.bank[startBankId].template FreeBuffer<syncType>(ping_);
        dualBankBufferManager.bank[startBankId ^ 1].template FreeBuffer<syncType>(pong_);
    }

    __aicore__ inline void Uninit(BufferManager<bufferType>& bufferManager)
    {
        ping_.template UnInit<idSource>();
        pong_.template UnInit<idSource>();

        bufferManager.template FreeBuffer<syncType, syncMode>(ping_);
        bufferManager.template FreeBuffer<syncType, syncMode>(pong_);
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& Get()
    {
        if (flag1_) { // 1
            flag1_ = 0;
            return ping_;
        } else { // 0
            flag1_ = 1;
            return pong_;
        }
    }

    // 需要与Get联用， 首次调用Get，第二次调用GetPre(Q复用)
    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetPre()
    {
        if (flag1_) { // 0->1
            return pong_;
        } else { // 1->0
            return ping_;
        }
    }

    // 需要与Get,GetPre联用， 首次调用Get，第二次调用GetPre,第三次复用时GetReused(KV复用)
    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetReused()
    {
        if (flag2_ == 0) {
            flag2_ = 1;
            return pong_;
        } else {
            flag2_ = 0;
            return ping_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetReused(bool isNextS2IdxNoChange)
    {
        if (isNextS2IdxNoChange) {
            if (flag2_ == 0) {
                return pong_;
            } else {
                return ping_;
            }
        } else {
            return GetReused();
        }
    }

private:
    Buffer<bufferType, syncType, syncMode> ping_;
    Buffer<bufferType, syncType, syncMode> pong_;
    uint32_t flag1_ = 0;
    uint32_t flag2_ = 0;
};

// 申请3个buffer, 轮转
template <BufferType bufferType, SyncType syncType = SyncType::INNER_CORE_SYNC,
          SyncMode syncMode = SyncMode::SET_WAIT_FLAG, IdSource idSource = IdSource::INTERNAL>
class BuffersPolicy3buff {
public:
    __aicore__ inline void Init(BufferManager<bufferType>& bufferManager, uint32_t size, uint32_t aId = 0U,
                                uint32_t bId = 0U, uint32_t cId = 0U)
    {
        a_ = bufferManager.template AllocBuffer<syncType, syncMode>(size);
        b_ = bufferManager.template AllocBuffer<syncType, syncMode>(size);
        c_ = bufferManager.template AllocBuffer<syncType, syncMode>(size);

        if constexpr (idSource == IdSource::INTERNAL) {
            a_.template Init<idSource>();
            b_.template Init<idSource>();
            c_.template Init<idSource>();
        } else if constexpr (idSource == IdSource::EXTERNAL) {
            a_.template Init<idSource>(aId);
            b_.template Init<idSource>(bId);
            c_.template Init<idSource>(cId);
        }
    }

    __aicore__ inline void Uninit(BufferManager<bufferType>& bufferManager)
    {
        a_.template UnInit<idSource>();
        b_.template UnInit<idSource>();
        c_.template UnInit<idSource>();

        bufferManager.template FreeBuffer<syncType, syncMode>(a_);
        bufferManager.template FreeBuffer<syncType, syncMode>(b_);
        bufferManager.template FreeBuffer<syncType, syncMode>(c_);
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& Get()
    {
        if (flag1_ == 0) {
            flag1_ = 1;
            return a_;
        } else if (flag1_ == 1) {
            flag1_ = NUM_2;
            return b_;
        } else {
            flag1_ = 0;
            return c_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetVec()
    { // mixcore architecture
        if (flag1_vec1_ == 0) {
            flag1_vec1_ = 1;
            return a_;
        } else if (flag1_vec1_ == 1) {
            flag1_vec1_ = NUM_2;
            return b_;
        } else {
            flag1_vec1_ = 0;
            return c_;
        }
    }

    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetCube()
    { // mixcore architecture
        if (flag1_bmm2_ == 0) {
            flag1_bmm2_ = 1;
            return a_;
        } else if (flag1_bmm2_ == 1) {
            flag1_bmm2_ = NUM_2;
            return b_;
        } else {
            flag1_bmm2_ = 0;
            return c_;
        }
    }

    // Q复用
    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetPre()
    {
        if (flag1_ == 0) {
            return c_;
        } else if (flag1_ == 1) {
            return a_;
        } else {
            return b_;
        }
    }

    // KV复用
    __aicore__ inline Buffer<bufferType, syncType, syncMode>& GetReused()
    {
        if (flag2_ == 0) {
            flag2_ = 1;
            return a_;
        } else if (flag2_ == 1) {
            flag2_ = NUM_2;
            return b_;
        } else {
            flag2_ = 0;
            return c_;
        }
    }

private:
    Buffer<bufferType, syncType, syncMode> a_;
    Buffer<bufferType, syncType, syncMode> b_;
    Buffer<bufferType, syncType, syncMode> c_;
    uint32_t flag1_ = 0;
    uint32_t flag1_vec1_ = 0;
    uint32_t flag1_bmm2_ = 0;
    uint32_t flag2_ = 0;
};

} // namespace fa_base_matmul
#endif
