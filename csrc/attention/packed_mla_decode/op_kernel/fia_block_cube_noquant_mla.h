/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

/*!
 * \file fia_block_cube_noquant_mla.h
 * \brief arch35 FIA block cube 非量化 MLA
 */
#ifndef FIA_BLOCK_CUBE_NOQUANT_MLA_H_
#define FIA_BLOCK_CUBE_NOQUANT_MLA_H_
#include "matmul.h"
#include "fia_public_define_arch35.h"
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace fa_base_matmul;
using namespace AttentionCommon;

namespace BaseApi {

template <typename INPUT_T, typename T>
class FANoQuantMlaBlockCube {
public:
    static constexpr uint32_t mBaseSize = 64;
    static constexpr uint32_t s2BaseSize = 128;
    static constexpr uint32_t dBaseSize = 576;
    static constexpr uint32_t dVBaseSize = 512;
    static constexpr bool PREFETCH_KV = true;
    static constexpr FixpipeConfig BMM2_FIXPIPE_CONFIG = {CO2Layout::ROW_MAJOR, true}; // true: bmm2Write2Ub
    using ROPE_T = INPUT_T;
    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;
    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    using MM1_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    using KV_BUF_T = Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;

    using ConstInfoX = ConstInfo_t;

    TPipe* tPipe = nullptr;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<ROPE_T> queryRopeGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<int32_t> blockTableGm;

    /* =====================LocalBuffer变量====================*/
    BufferManager<BufferType::L1>* l1BufferManagerPtr;
    BufferManager<BufferType::L0A> l0aBufferManager;
    BufferManager<BufferType::L0B> l0bBufferManager;
    BufferManager<BufferType::L0C> l0cBufferManager;

    BuffersPolicyDB<BufferType::L0A> mmL0ABuffers;
    BuffersPolicyDB<BufferType::L0B> mmL0BBuffers;
    BuffersPolicyDB<BufferType::L0C> mmL0CBuffers;

    BuffersPolicySingleBuffer<BufferType::L1> l1QBuffers;

    const ConstInfoX& constInfo;

    /*============================================================================== */
    __aicore__ inline FANoQuantMlaBlockCube(ConstInfoX& constInfo)
        : constInfo(constInfo){};

    __aicore__ inline void InitCubeBlock(TPipe* pipe, BufferManager<BufferType::L1>* l1BuffMgr,
                                         GM_ADDR query, GM_ADDR queryRope, GM_ADDR kvCache, GM_ADDR blockTable)
    {
        tPipe = pipe;
        l1BufferManagerPtr = l1BuffMgr;
        queryGm.SetGlobalBuffer((__gm__ Q_T*)query);
        queryRopeGm.SetGlobalBuffer((__gm__ ROPE_T*)queryRope);
        keyGm.SetGlobalBuffer((__gm__ KV_T*)kvCache);
        blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        if (constInfo.l2CacheOffFlag) {
            keyGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
    }

    __aicore__ inline void InitBuffers()
    {
        static_assert(mBaseSize == 64 && s2BaseSize == 128, "mBaseSize != 64 or s2BaseSize != 128");
        l1QBuffers.Init(*l1BufferManagerPtr, (uint32_t)mBaseSize * 576 * sizeof(Q_T));

        // L0A B C 当前写死，能否通过基础api获取
        l0aBufferManager.Init(tPipe, 65536);  // 64 * 1024
        l0bBufferManager.Init(tPipe, 65536);  // 64 * 1024
        l0cBufferManager.Init(tPipe, 262144); // 256 * 1024
        // L0A B C当前写死，要改成通过计算获取
        mmL0ABuffers.Init(l0aBufferManager, 32 * 1024);
        mmL0BBuffers.Init(l0bBufferManager, 32 * 1024);
        mmL0CBuffers.Init(l0cBufferManager, 128 * 1024);
    }

    __aicore__ inline void AllocEventID()
    {
        // InitBuffers阶段已完成eventId申请和SetFlag，这里为空实现
    }

    __aicore__ inline void FreeEventID()
    {
        l1QBuffers.Uninit((*l1BufferManagerPtr));
        mmL0ABuffers.Uninit(l0aBufferManager);
        mmL0BBuffers.Uninit(l0bBufferManager);
        mmL0CBuffers.Uninit(l0cBufferManager);
    }

    // One contiguous ND matrix. MTE2 packs into NZ using the actual (possibly tail) height.
    __aicore__ inline void CopyRows(const LocalTensor<INPUT_T>& dst, const GlobalTensor<INPUT_T>& src,
                                    uint32_t rows, uint32_t width)
    {
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = width;
        p.srcDValue = width;
        p.dstNzC0Stride = (rows + 15) / 16 * 16;
        p.dstNzNStride = 1;
        DataCopy(dst, src, p);
    }

    __aicore__ inline void CopyQueryAndRopeTile(const LocalTensor<Q_T>& dst, const RunInfoX& info)
    {
        const uint64_t first = static_cast<uint64_t>(info.bIdx) * constInfo.gSize + info.gS1Idx;
        const uint32_t stride = (info.actMSize + 15) / 16 * 16;
        CopyRows(dst, queryGm[first * 512], info.actMSize, 512);
        CopyRows(dst[stride * 512], queryRopeGm[first * 64], info.actMSize, 64);
    }

    __aicore__ inline void CopyKeyAndRopeTile(KV_BUF_T& kvpSharedBuf, const RunInfoX& runInfo,
                                               uint32_t s2Idx, uint32_t rows)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(kvpSharedBuf.GetEventID<HardEvent::MTE1_MTE2>());
        LocalTensor<KV_T> dstTensor = kvpSharedBuf.GetTensor<KV_T>();

        // Both [P,128,1,576] and [P,128,576] have the same page stride.
        const uint64_t pageIdx = static_cast<uint64_t>(runInfo.bIdx) * constInfo.maxBlockNumPerBatch +
                                 s2Idx / s2BaseSize;
        const uint64_t page = blockTableGm.GetValue(pageIdx);
        CopyRows(dstTensor, keyGm[page * s2BaseSize * dBaseSize], rows, dBaseSize);
        SetFlag<HardEvent::MTE2_MTE1>(kvpSharedBuf.GetEventID<HardEvent::MTE2_MTE1>());
    }

    __aicore__ inline void FixpipeMm1(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize = (runInfo.actSingleLoopS2Size + 7) >> 3 << 3;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        fixpipeParams.mSize = (runInfo.actMSize + 1) >> 1 << 1;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = (fixpipeParams.mSize + 15) >> 4 << 4;
        fixpipeParams.dstStride = s2BaseSize; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void IterateBmm1(MM1_DBUF_T& outputBuf, KV_BUF_T& kvpSharedBuf, RunInfoX& runInfo)
    {
        outputBuf.WaitCrossCore();

        Buffer<BufferType::L1> mm1A;
        if (unlikely(runInfo.isFirstS2Loop)) {
            mm1A = l1QBuffers.Get();
            mm1A.Wait<HardEvent::MTE1_MTE2>();
            LocalTensor<Q_T> mm1ATensor = mm1A.GetTensor<Q_T>();
            CopyQueryAndRopeTile(mm1ATensor, runInfo);
        } else {
            mm1A = l1QBuffers.GetPre();
        }
        mm1A.Set<HardEvent::MTE2_MTE1>();

        if (!PREFETCH_KV || runInfo.isFirstS2Loop) {
            CopyKeyAndRopeTile(kvpSharedBuf, runInfo, runInfo.s2Idx, runInfo.actSingleLoopS2Size);
        }
        mm1A.Wait<HardEvent::MTE2_MTE1>();
        WaitFlag<HardEvent::MTE2_MTE1>(kvpSharedBuf.GetEventID<HardEvent::MTE2_MTE1>());
        {
            Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
            mm1ResL0C.Wait<HardEvent::FIX_M>();

            MMParam mmParam = MakeMMParam((uint32_t)runInfo.actMSize, (uint32_t)runInfo.actSingleLoopS2Size,
                                          (uint32_t)(constInfo.dSize + constInfo.dSizeRope), false, true);

            MatmulK<Q_T, KV_T, T, mBaseSize, s2BaseSize, 128, ABLayout::MK, ABLayout::KN>(
                mm1A.GetTensor<Q_T>(), kvpSharedBuf.GetTensor<KV_T>(), mmL0ABuffers, mmL0BBuffers,
                mm1ResL0C.GetTensor<T>(), mmParam);

            mm1ResL0C.Set<HardEvent::M_FIX>();  // 通知
            mm1ResL0C.Wait<HardEvent::M_FIX>(); // 等待L0C
            FixpipeMm1(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), runInfo);
            mm1ResL0C.Set<HardEvent::FIX_M>();
        }

        if (unlikely(runInfo.isLastS2Loop)) {
            mm1A.Set<HardEvent::MTE1_MTE2>();
        }

        outputBuf.SetCrossCore();
    }

    template <typename DST_TENSOR_T>
    __aicore__ inline void FixpipeMm2PartialN(const DST_TENSOR_T& dstTensor, const LocalTensor<T>& l0C, uint32_t realN,
                                              RunInfoX& runInfo)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB;FixpipeParamsM300:L0C→UB
        fixpipeParams.nSize = (realN + 7) >> 3 << 3;
        fixpipeParams.mSize = (runInfo.actMSize + 1) >> 1 << 1;
        fixpipeParams.srcStride = (fixpipeParams.mSize + 15) >> 4 << 4;
        fixpipeParams.dstStride = ((uint32_t)dVBaseSize + 15) >> 4 << 4;
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void IterateBmm2(mm2ResPos& outputBuf, KV_BUF_T& kvpSharedBuf, RunInfoX& runInfo)
    {
        kvpSharedBuf.WaitCrossCore();
        outputBuf.WaitCrossCore();
        {
            uint64_t VDsize = (uint32_t)dVBaseSize;
            Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
            mm2ResL0C.Wait<HardEvent::FIX_M>(); // 占用
            MMParam param =
                MakeMMParam((uint32_t)mBaseSize, (uint32_t)constInfo.dSizeV, (uint32_t)runInfo.actSingleLoopS2Size,
                            false, false, true, true, 0, (uint32_t)runInfo.actMSize);

            MatmulN<Q_T, KV_T, T, mBaseSize, 128, s2BaseSize, ABLayout::MK, ABLayout::KN>(
                kvpSharedBuf.GetTensor<INPUT_T>(s2BaseSize * VDsize), kvpSharedBuf.GetTensor<INPUT_T>(), mmL0ABuffers,
                mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param);

            mm2ResL0C.Set<HardEvent::M_FIX>();  // 通知
            mm2ResL0C.Wait<HardEvent::M_FIX>(); // 等待
            FixpipeMm2PartialN(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), constInfo.dSizeV, runInfo);
            mm2ResL0C.Set<HardEvent::FIX_M>(); // 释放
        }
        SetFlag<HardEvent::MTE1_MTE2>(kvpSharedBuf.GetEventID<HardEvent::MTE1_MTE2>());

        outputBuf.SetCrossCore();
    }
}; // FANoQuantMlaBlockCube
} // namespace BaseApi

#endif // FIA_BLOCK_CUBE_NOQUANT_MLA_H_
