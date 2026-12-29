// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#pragma once

#include "kernel_operator.h"
namespace {
using namespace AscendC;
constexpr uint32_t kMaxBlocks64K = 16384u;
constexpr uint32_t kBlocksPerRow = 512u;
constexpr uint32_t kInBatchRows = 16u;
constexpr uint32_t kWinTokens = 512u;   // 2 KB slow fallback window
constexpr uint32_t kEmitChunk = 2048u;  // 8 x 256-token tiles per MTE3 burst
constexpr uint32_t kTilesPerChunk = kEmitChunk >> 8u;
constexpr uint32_t kMaxUnionBlocks = 4096u;  // <= 16384 tokens (64 x 256-token tiles)

constexpr uint32_t kDmaPerTile = 64u;  // max 64 batched DMAs per 256-token tile (4-token blocks <= 64)
constexpr uint32_t kMaxTiles = 64u;

__aicore__ inline uint32_t AlignUp32(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

__aicore__ inline uint64_t PackDmaCmd16(uint32_t slot, uint32_t dstTok, uint32_t run, uint32_t ndNum,
                                        uint32_t slotStride)
{
    return (static_cast<uint64_t>(slot) & 0x0FFFFFFFull) | (static_cast<uint64_t>(dstTok & 0xFFu) << 28u) |
           (static_cast<uint64_t>((run - 1u) & 0xFFu) << 36u) | (static_cast<uint64_t>((ndNum - 1u) & 0xFFu) << 44u) |
           (static_cast<uint64_t>(slotStride & 0xFFu) << 52u);
}

template <typename T>
__aicore__ inline void DcciUb16(const LocalTensor<T> &ub)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    __asm__ __volatile__("" ::: "memory");
    dcci(reinterpret_cast<__ubuf__ void *>(ub.GetPhyAddr()),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_UB));
    __asm__ __volatile__("" ::: "memory");
#else
    (void)ub;
#endif
}

__aicore__ inline void DcciUbSingle16(__ubuf__ void *addr)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    __asm__ __volatile__("" ::: "memory");
    dcci(addr, static_cast<uint64_t>(AscendC::CacheLine::SINGLE_CACHE_LINE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_UB));
    __asm__ __volatile__("" ::: "memory");
#else
    (void)addr;
#endif
}

struct InlineDmaBatcher16 {
    bool valid;
    uint32_t slot;
    uint32_t tok;
    uint32_t run;
    uint32_t ndNum;
    uint32_t stride;
    uint32_t lastSlot;
    uint32_t tileLen;
    // Index+1 in low bits, original slot and destination above it. The pending
    // singleton has already been emitted into this tile's private UB buffer.
    uint64_t single4, single8, single12, single16;

    __aicore__ inline bool Pair(uint64_t &prev, __ubuf__ uint64_t *dst)
    {
        if (prev != 0ull) {
            const uint32_t oldSlot = static_cast<uint32_t>((prev >> 8u) & 0x0FFFFFFFull);
            const uint32_t oldTok = static_cast<uint32_t>(prev >> 36u);
            const uint32_t delta = slot - oldSlot;
            const uint32_t gap = tok - oldTok - run;
            if (delta > 0u && delta <= 127u && gap <= 60u && (gap & 3u) == 0u) {
                const uint32_t idx = static_cast<uint32_t>(prev & 0xFFu) - 1u;
                dst[idx] = PackDmaCmd16(oldSlot, oldTok, run, 2u, delta) | (static_cast<uint64_t>(gap >> 2u) << 60u);
                prev = 0ull;
                return true;
            }
        }
        prev = (static_cast<uint64_t>(tok) << 36u) | (static_cast<uint64_t>(slot) << 8u) | (tileLen + 1u);
        return false;
    }

    __aicore__ inline void Reset()
    {
        valid = false;
        tileLen = 0u;
        single4 = single8 = single12 = single16 = 0ull;
    }

    __aicore__ inline void FlushPending(__ubuf__ uint64_t *dst)
    {
        if (!valid) return;
        if (tileLen < kDmaPerTile) {
            bool paired = false;
            if (ndNum == 1u) {
                if (run == 4u)
                    paired = Pair(single4, dst);
                else if (run == 8u)
                    paired = Pair(single8, dst);
                else if (run == 12u)
                    paired = Pair(single12, dst);
                else if (run == 16u)
                    paired = Pair(single16, dst);
            }
            if (!paired) dst[tileLen++] = PackDmaCmd16(slot, tok, run, ndNum, stride);
        }
        valid = false;
    }

    __aicore__ inline void PushRun(uint32_t rSlot, uint32_t rTok, uint32_t rLen, __ubuf__ uint64_t *dst)
    {
        if (valid) {
            if (run <= 16u && rLen == run && rSlot > lastSlot) {
                const uint32_t delta = rSlot - lastSlot;
                if (ndNum == 1u && delta <= 127u) {
                    stride = delta;
                    ndNum = 2u;
                    lastSlot = rSlot;
                    return;
                }
                if (ndNum > 1u && delta == stride && ndNum < 255u) {
                    ++ndNum;
                    lastSlot = rSlot;
                    return;
                }
            }
            FlushPending(dst);
        }
        valid = true;
        slot = rSlot;
        tok = rTok;
        run = rLen;
        ndNum = 1u;
        stride = 0u;
        lastSlot = rSlot;
    }
};

class CompactPrepare
{
public:
    __aicore__ inline void Init(GM_ADDR bGm, GM_ADDR tGm, GM_ADDR reqGm, GM_ADDR wsCodeGm, GM_ADDR dmaCmdsGm,
                                GM_ADDR dmaCntsGm, GM_ADDR uMask16Gm, GM_ADDR uCountsGm, GM_ADDR qGm_,
                                GM_ADDR qPackedGm_, uint32_t rows_, uint32_t tableStride_, uint32_t length_,
                                uint32_t cap_, uint32_t outWidth_, uint32_t qHeads_, uint32_t kvHeads_, uint64_t maxRow)
    {
        GlobalTensor<int64_t> gReq;
        gReq.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(reqGm));
        __asm__ __volatile__("" ::: "memory");
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(gReq);
        __asm__ __volatile__("" ::: "memory");

        rows = rows_;
        length = length_;
        cap = cap_;
        outWidth = outWidth_;
        qHeads = qHeads_;
        kvHeads = kvHeads_;

        const auto request = static_cast<uint64_t>(gReq.GetValue(0));
        if (request > maxRow) length = 0;
        tableOffset = length ? request * tableStride_ : 0;
        maxValidBlocks = (length + 3u) >> 2u;
        cachedBlocks = (maxValidBlocks < kMaxBlocks64K) ? maxValidBlocks : kMaxBlocks64K;
        bufBlocks = AlignUp32((cachedBlocks > 64u) ? cachedBlocks : 64u, 256u);
        bufBitWords = bufBlocks >> 6u;

        pipe.InitBuffer(tbCode, bufBlocks * sizeof(uint32_t));
        pipe.InitBuffer(tbBlkMask, bufBlocks * sizeof(uint16_t));
        pipe.InitBuffer(tbOcc, (bufBlocks < 16384u ? 16384u : bufBlocks) * sizeof(half));
        pipe.InitBuffer(tbBit, bufBitWords * sizeof(uint64_t));
        pipe.InitBuffer(tbInBlk, kInBatchRows * kBlocksPerRow * sizeof(int32_t));
        pipe.InitBuffer(tbWin, kWinTokens * sizeof(int32_t));
        pipe.InitBuffer(tbOutMk16, 2u * kEmitChunk * sizeof(uint16_t));
        pipe.InitBuffer(tbDmaCmd, 2u * kTilesPerChunk * kDmaPerTile * sizeof(uint64_t));
        pipe.InitBuffer(tbDmaCnt, kMaxTiles * sizeof(int32_t));
        pipe.InitBuffer(tbCnt, 16u * sizeof(int32_t));

        ubCode = tbCode.Get<uint32_t>();
        ubBlkMask = tbBlkMask.Get<uint16_t>();
        ubBit = tbBit.Get<int32_t>();
        ubInBlk = tbInBlk.Get<int32_t>();
        ubWin = tbWin.Get<int32_t>();
        ubOutMk16 = tbOutMk16.Get<uint16_t>();
        ubDmaCmd = tbDmaCmd.Get<uint64_t>();
        ubDmaCnt = tbDmaCnt.Get<int32_t>();
        ubCnt = tbCnt.Get<int32_t>();

        gBlocks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(bGm));
        gTable.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tGm));
        gWsCode.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(wsCodeGm));
        gDmaCmds.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(dmaCmdsGm));
        gDmaCnts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dmaCntsGm));
        gUMask16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(uMask16Gm));
        gUCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(uCountsGm));
        if (kvHeads != 1 || rows % 16 != 0) {
            gQIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qGm_));
            gQPacked.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qPackedGm_));
        }

        winStart = 0xFFFFFFFFu;
        winLen = 0u;
        usedWin = false;
        emitBuf = 0u;
        emitInFlight[0] = false;
        emitInFlight[1] = false;
        cntInFlight = false;
        dmaCntInFlight = false;
    }

    __aicore__ inline int32_t ReadSlotSlow(uint32_t pos)
    {
        if (winStart == 0xFFFFFFFFu || pos < winStart || pos >= winStart + winLen) {
            if (usedWin) {
                AscendC::SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
            }
            winStart = pos & ~(kWinTokens - 1u);
            winLen = length - winStart;
            if (winLen > kWinTokens) {
                winLen = kWinTokens;
            }
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(ubWin, gTable[tableOffset + winStart], DataCopyExtParams{1, winLen * 4u, 0, 0, 0},
                                 pad);
            AscendC::SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            DcciUb16(ubWin);
            usedWin = true;
        }
        return winPtr[pos - winStart];
    }

    __aicore__ inline void AcquireEmitBuf(__ubuf__ uint16_t *&curMk, __ubuf__ uint64_t *&curDma)
    {
        if (emitInFlight[emitBuf]) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(emitBuf == 0u ? EVENT_ID2 : EVENT_ID3);
            emitInFlight[emitBuf] = false;
        }
        curMk = outMkPtr + emitBuf * kEmitChunk;
        curDma = dmaCmdPtr + emitBuf * kTilesPerChunk * kDmaPerTile;
    }

    __aicore__ inline void FlushChunkToGmAsync(uint32_t descRow, uint32_t chunkBase, uint32_t localLen)
    {
        if (localLen == 0u) {
            return;
        }
        const uint32_t mkOff = emitBuf * kEmitChunk;
        const uint32_t dmaOff = emitBuf * kTilesPerChunk * kDmaPerTile;
        DcciUb16(ubOutMk16);

        const AscendC::TEventID ev = (emitBuf == 0u) ? EVENT_ID2 : EVENT_ID3;
        AscendC::SetFlag<HardEvent::S_MTE3>(ev);
        AscendC::WaitFlag<HardEvent::S_MTE3>(ev);

        const uint64_t gmMaskBase = static_cast<uint64_t>(descRow) * outWidth + chunkBase;
        AscendC::DataCopyPad(gUMask16[gmMaskBase], ubOutMk16[mkOff], DataCopyExtParams{1, localLen * 2u, 0, 0, 0});

        const uint32_t numChunkTiles = (localLen + 255u) >> 8u;
        const uint32_t baseTileIdx = chunkBase >> 8u;
        const uint64_t dmaRowBase = static_cast<uint64_t>(descRow) * 1056u;
        // Single burst copy of all chunk tiles' compact DMA slots (<= 4 KB total, 1 MTE3 command instead of 8!)
        AscendC::DataCopyPad(gDmaCmds[dmaRowBase + static_cast<uint64_t>(baseTileIdx) * kDmaPerTile], ubDmaCmd[dmaOff],
                             DataCopyExtParams{1, numChunkTiles * kDmaPerTile * 8u, 0, 0, 0});

        AscendC::SetFlag<HardEvent::MTE3_S>(ev);
        emitInFlight[emitBuf] = true;
        emitBuf ^= 1u;
    }

    __aicore__ inline void EmitCounts(uint32_t descRow, uint32_t validCount, uint32_t step, uint64_t sharedBits,
                                      bool compact = true)
    {
        if (cntInFlight) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
            cntInFlight = false;
        }
        cntPtr[0] = static_cast<int32_t>(validCount);
        cntPtr[1] = static_cast<int32_t>(step);
        cntPtr[2] = static_cast<int32_t>(sharedBits);
        cntPtr[3] = static_cast<int32_t>(sharedBits >> 32u);
        cntPtr[4] = compact;
        for (uint32_t k = 5u; k < 16u; ++k) {
            cntPtr[k] = 0;
        }
        DcciUbSingle16(cntPtr);
        AscendC::SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
        AscendC::DataCopy(gUCounts[static_cast<uint64_t>(descRow) * 16u], ubCnt, 16u);
        AscendC::SetFlag<HardEvent::MTE3_S>(EVENT_ID4);
        cntInFlight = true;
    }

    __aicore__ inline void CloseRunInline(uint32_t chunkBase, uint32_t runBegin, uint32_t runSlot, uint32_t runSize,
                                          __ubuf__ uint64_t *curDma, InlineDmaBatcher16 &batcher, bool finishTile)
    {
        const uint32_t lt = runBegin >> 8u;
        __ubuf__ uint64_t *dst = curDma + lt * kDmaPerTile;
        if (runSize != 0u) {
            batcher.PushRun(runSlot, runBegin & 255u, runSize, dst);
        }
        if (finishTile) {
            batcher.FlushPending(dst);
            dmaCntPtr[(chunkBase >> 8u) + lt] = static_cast<int32_t>(batcher.tileLen);
            batcher.Reset();
        }
    }

    __aicore__ inline void BuildOccupancy()
    {
        DcciUb16(ubBlkMask);
        AscendC::SetFlag<HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<HardEvent::S_V>(EVENT_ID0);
        auto occ = tbOcc.Get<half>();
        AscendC::Cast(occ, ubBlkMask.ReinterpretCast<int16_t>(), AscendC::RoundMode::CAST_NONE, bufBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(ubBit.ReinterpretCast<uint8_t>(), occ, static_cast<half>(0), AscendC::CMPMODE::NE,
                               bufBlocks);
        AscendC::SetFlag<HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID0);
        DcciUb16(ubBit);
    }

    __aicore__ inline void FlushActiveUnion(uint32_t descRow, uint32_t step)
    {
        BuildOccupancy();
        const uint16_t fullMask = static_cast<uint16_t>((1u << step) - 1u);
        if (dmaCntInFlight) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
            dmaCntInFlight = false;
        }

        uint64_t sharedTileBits = ~0ull;
        uint16_t tileAndMask = 0xFFFFu;
        uint32_t totalValid = 0u;
        uint32_t chunkBase = 0u;
        uint32_t localPos = 0u;
        uint32_t runBegin = 0u;
        uint32_t runSlot = 0u;
        uint32_t runSize = 0u;

        InlineDmaBatcher16 batcher;
        batcher.Reset();

        __ubuf__ uint16_t *curMk = nullptr;
        __ubuf__ uint64_t *curDma = nullptr;
        AcquireEmitBuf(curMk, curDma);

        // Compact full groups of 128 contiguous four-token mappings. Both
        // gathers use the same membership bits, preserving logical block order.
        // Only complete linear blocks reach this point. The padded bitmap is zero.
        const uint32_t prefix = bufBlocks;
        {
            auto codes = tbOcc.Get<uint32_t>();
            auto masks = tbOcc.Get<uint16_t>()[8192u];
            uint64_t count = 0ull;
            AscendC::SetFlag<HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::S_V>(EVENT_ID0);
            AscendC::GatherMask(codes, ubCode, ubBit.ReinterpretCast<uint32_t>(), true, prefix,
                                AscendC::GatherMaskParams{1, 1, 8, 8}, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::GatherMask(masks, ubBlkMask, ubBit.ReinterpretCast<uint16_t>(), true, prefix,
                                AscendC::GatherMaskParams{1, 1, 8, 8}, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate<int32_t>(ubBlkMask.ReinterpretCast<int32_t>(), 0, prefix / 2u);
            AscendC::SetFlag<HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const uint32_t active = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());
            DcciUb16(codes);
            const auto slots = reinterpret_cast<const __ubuf__ uint32_t *>(codes.GetPhyAddr());
            const auto membership = reinterpret_cast<const __ubuf__ uint16_t *>(masks.GetPhyAddr());
            for (uint32_t begin = 0u; begin < active; begin += 64u) {
                if (begin != 0u) {
                    if (tileAndMask != fullMask) sharedTileBits &= ~(1ull << ((totalValid - 1u) >> 8u));
                    tileAndMask = 0xFFFFu;
                    CloseRunInline(chunkBase, runBegin, runSlot, runSize, curDma, batcher, true);
                    if (localPos == kEmitChunk) {
                        FlushChunkToGmAsync(descRow, chunkBase, kEmitChunk);
                        chunkBase += kEmitChunk;
                        localPos = 0u;
                        AcquireEmitBuf(curMk, curDma);
                    }
                }
                runBegin = localPos;
                runSlot = slots[begin];
                runSize = 0u;
                const uint32_t end = (begin + 64u < active) ? begin + 64u : active;
                __ubuf__ uint64_t *const curTileDma = curDma + (localPos >> 8u) * kDmaPerTile;
                __ubuf__ uint64_t *curMk64 = reinterpret_cast<__ubuf__ uint64_t *>(curMk + localPos);
                uint32_t j = begin;
                for (; j + 4u <= end; j += 4u) {
                    const uint32_t s0 = slots[j + 0u];
                    const uint32_t s1 = slots[j + 1u];
                    const uint32_t s2 = slots[j + 2u];
                    const uint32_t s3 = slots[j + 3u];
                    const uint16_t m0 = membership[j + 0u];
                    const uint16_t m1 = membership[j + 1u];
                    const uint16_t m2 = membership[j + 2u];
                    const uint16_t m3 = membership[j + 3u];
                    tileAndMask &= (m0 & m1 & m2 & m3);
                    curMk64[0] = static_cast<uint64_t>(m0) * 0x0001000100010001ull;
                    curMk64[1] = static_cast<uint64_t>(m1) * 0x0001000100010001ull;
                    curMk64[2] = static_cast<uint64_t>(m2) * 0x0001000100010001ull;
                    curMk64[3] = static_cast<uint64_t>(m3) * 0x0001000100010001ull;
                    curMk64 += 4;
                    if ((s0 == runSlot + runSize) & (s1 == s0 + 4u) & (s2 == s1 + 4u) & (s3 == s2 + 4u)) {
                        runSize += 16u;
                        localPos += 16u;
                    } else {
                        const uint32_t ss[4] = {s0, s1, s2, s3};
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            if (ss[kk] != runSlot + runSize) {
                                batcher.PushRun(runSlot, runBegin & 255u, runSize, curTileDma);
                                runBegin = localPos;
                                runSlot = ss[kk];
                                runSize = 0u;
                            }
                            runSize += 4u;
                            localPos += 4u;
                        }
                    }
                }
                for (; j < end; ++j) {
                    const uint32_t slot = slots[j];
                    if (slot != runSlot + runSize) {
                        batcher.PushRun(runSlot, runBegin & 255u, runSize, curTileDma);
                        runBegin = localPos;
                        runSlot = slot;
                        runSize = 0u;
                    }
                    runSize += 4u;
                    const uint16_t m = membership[j];
                    tileAndMask &= m;
                    *curMk64++ = static_cast<uint64_t>(m) * 0x0001000100010001ull;
                    localPos += 4u;
                }
                totalValid = end * 4u;
            }
        }

        if (localPos > 0u) {
            if (tileAndMask != fullMask) {
                sharedTileBits &= ~(1ull << ((totalValid - 1u) >> 8u));
            }
            CloseRunInline(chunkBase, runBegin, runSlot, runSize, curDma, batcher, true);
            FlushChunkToGmAsync(descRow, chunkBase, localPos);
        }

        const uint32_t numTiles = (totalValid + 255u) >> 8u;
        if (numTiles > 0u) {
            const uint32_t copyInts = AlignUp32(numTiles, 8u);
            DcciUb16(ubDmaCnt);
            AscendC::SetFlag<HardEvent::S_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
            AscendC::DataCopyPad(gDmaCnts[static_cast<uint64_t>(descRow) * 64u], ubDmaCnt,
                                 DataCopyExtParams{1, copyInts * 4u, 0, 0, 0});
            AscendC::SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
            dmaCntInFlight = true;
        }

        const uint64_t tileMask = (numTiles >= 64u) ? ~0ull : ((1ull << numTiles) - 1ull);
        EmitCounts(descRow, totalValid, step, sharedTileBits & tileMask);
    }

    // Store each retained slot explicitly for an irregular or duplicate row.
    // The occupancy scratch is idle between unions.
    __aicore__ inline void EmitExact(uint32_t row, const __ubuf__ int32_t *ids)
    {
        auto slots = tbOcc.Get<int32_t>();
        uint32_t count = 0;
        for (uint32_t j = 0; j < kBlocksPerRow; ++j) {
            uint32_t b = ids[j];
            if (b >= cachedBlocks) continue;
            for (uint32_t i = b * 4; i < min(b * 4 + 4, length); ++i) {
                const uint32_t slot = ReadSlotSlow(i);
                if (slot < cap) slots.SetValue(count++, slot);
            }
        }
        if (count) {
            AscendC::SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gDmaCmds[static_cast<uint64_t>(row) * 1056], slots.ReinterpretCast<uint64_t>(),
                              AlignUp32(count, 8) / 2);
            AscendC::SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        EmitCounts(row, count, 1, ~0ull, false);
    }

    __aicore__ inline void Process()
    {
        codePtr = reinterpret_cast<const __ubuf__ uint32_t *>(ubCode.GetPhyAddr());
        blkMaskPtr = reinterpret_cast<__ubuf__ uint16_t *>(ubBlkMask.GetPhyAddr());
        inBlkPtr = reinterpret_cast<const __ubuf__ int32_t *>(ubInBlk.GetPhyAddr());
        winPtr = reinterpret_cast<const __ubuf__ int32_t *>(ubWin.GetPhyAddr());
        outMkPtr = reinterpret_cast<__ubuf__ uint16_t *>(ubOutMk16.GetPhyAddr());
        dmaCmdPtr = reinterpret_cast<__ubuf__ uint64_t *>(ubDmaCmd.GetPhyAddr());
        dmaCntPtr = reinterpret_cast<__ubuf__ int32_t *>(ubDmaCnt.GetPhyAddr());
        cntPtr = reinterpret_cast<__ubuf__ int32_t *>(ubCnt.GetPhyAddr());

        AscendC::Duplicate<int32_t>(ubBlkMask.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(bufBlocks / 2u));
        AscendC::Duplicate<int32_t>(ubBit, 0, static_cast<int32_t>(bufBitWords * 2u));

        if (cachedBlocks > 0u) {
            AscendC::DataCopy(ubCode, gWsCode[0], AlignUp32(cachedBlocks, 8u));
            AscendC::SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            DcciUb16(ubCode);
        }

        AscendC::SetFlag<HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID0);
        DcciUb16(ubBlkMask);

        const uint32_t totalGroups = (rows + 15u) >> 4u;
        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t coreNum = AscendC::GetBlockNum();

        for (uint32_t group = coreIdx; group < totalGroups; group += coreNum) {
            const uint32_t groupBegin = group << 4u;
            const uint32_t groupQueries = (rows - groupBegin < 16u) ? (rows - groupBegin) : 16u;

            // Full groups with one KV head already have the packed layout.
            if (kvHeads != 1 || rows % 16 != 0) {
                bool qPackInFlight[2] = {false, false};
                const uint32_t groupHeads = qHeads / kvHeads;
                const uint32_t subElems = groupHeads * 256u;  // 2048 bf16 = 4 KB
                constexpr uint32_t chunkRows = 4u;
                const uint32_t slotElems = chunkRows * subElems;  // 8192 bf16 = 16 KB per ping-pong slot
                LocalTensor<bfloat16_t> qScratch = tbOcc.Get<bfloat16_t>();
                const DataCopyPadExtParams<bfloat16_t> padQ{false, 0, 0, 0};
                const uint32_t srcGapBytes = (qHeads - groupHeads) * 256u * sizeof(bfloat16_t);
                uint32_t qSlot = 0u;
                for (uint32_t kv = 0u; kv < kvHeads; ++kv) {
                    const uint64_t dstGroupBase =
                        (static_cast<uint64_t>(group) * 16u * qHeads + static_cast<uint64_t>(kv) * 16u * groupHeads) *
                        256ull;
                    for (uint32_t rBase = 0u; rBase < 16u; rBase += chunkRows) {
                        const uint32_t cur = qSlot & 1u;
                        const AscendC::TEventID qEv = (cur == 0u) ? EVENT_ID6 : EVENT_ID7;
                        if (qPackInFlight[cur]) {
                            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(qEv);
                            qPackInFlight[cur] = false;
                        }
                        LocalTensor<bfloat16_t> buf = qScratch[cur * slotElems];
                        const uint32_t validR =
                            (rBase < groupQueries)
                                ? ((groupQueries - rBase < chunkRows) ? (groupQueries - rBase) : chunkRows)
                                : 0u;
                        if (validR > 0u) {
                            const uint64_t srcOff = (static_cast<uint64_t>(groupBegin + rBase) * qHeads +
                                                     static_cast<uint64_t>(kv) * groupHeads) *
                                                    256ull;
                            AscendC::DataCopyPad(buf, gQIn[srcOff],
                                                 DataCopyExtParams{static_cast<uint16_t>(validR),
                                                                   static_cast<uint32_t>(subElems * sizeof(bfloat16_t)),
                                                                   srcGapBytes, 0u, 0u},
                                                 padQ);
                        }
                        if (validR < chunkRows) {
                            if (qSlot >= 2u) {
                                AscendC::SetFlag<HardEvent::MTE3_V>(qEv);
                                AscendC::WaitFlag<HardEvent::MTE3_V>(qEv);
                            }
                            AscendC::Duplicate<int16_t>(buf[validR * subElems].ReinterpretCast<int16_t>(),
                                                        static_cast<int16_t>(0), (chunkRows - validR) * subElems);
                            AscendC::SetFlag<HardEvent::V_MTE3>(qEv);
                            AscendC::WaitFlag<HardEvent::V_MTE3>(qEv);
                        }
                        if (validR > 0u) {
                            AscendC::SetFlag<HardEvent::MTE2_MTE3>(qEv);
                            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(qEv);
                        }
                        AscendC::DataCopy(gQPacked[dstGroupBase + static_cast<uint64_t>(rBase) * subElems], buf,
                                          slotElems);
                        AscendC::SetFlag<HardEvent::MTE3_MTE2>(qEv);
                        qPackInFlight[cur] = true;
                        ++qSlot;
                    }
                }
                if (qPackInFlight[0]) {
                    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
                    AscendC::SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    AscendC::WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                }
                if (qPackInFlight[1]) {
                    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
                    AscendC::SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                    AscendC::WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                }
            }

            uint32_t pStart = 0u;
            uint32_t curStep = 0u;
            uint32_t unionBlocks = 0u;

            AscendC::SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::DataCopy(ubInBlk, gBlocks[static_cast<uint64_t>(groupBegin) * kBlocksPerRow],
                              groupQueries * kBlocksPerRow);
            AscendC::SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            DcciUb16(ubInBlk);
            uint32_t p = 0;
            while (p < groupQueries) {
                const auto qBlkPtr = inBlkPtr + p * kBlocksPerRow;
                const uint16_t pBit = static_cast<uint16_t>(1u << curStep);
                // A selected block must have four consecutive slots to use at most
                // 64 DMA commands per tile. A repeated block needs its full weight.
                bool exact = false;
                uint32_t added = 0, valid = 0;
                for (uint32_t j = 0; j < kBlocksPerRow; j += 4) {
                    uint32_t a = qBlkPtr[j], b = qBlkPtr[j + 1], c = qBlkPtr[j + 2], d = qBlkPtr[j + 3];
                    if ((a < cachedBlocks) & (b < cachedBlocks) & (c < cachedBlocks) & (d < cachedBlocks)) {
                        auto ma = blkMaskPtr[a], mb = blkMaskPtr[b], mc = blkMaskPtr[c], md = blkMaskPtr[d];
                        if (((ma | mb | mc | md) & pBit) | (a == b) | (a == c) | (a == d) | (b == c) | (b == d) |
                            (c == d) | ((codePtr[a] | codePtr[b] | codePtr[c] | codePtr[d]) >> 31)) {
                            exact = true;
                            break;
                        }
                        blkMaskPtr[a] = ma | pBit;
                        blkMaskPtr[b] = mb | pBit;
                        blkMaskPtr[c] = mc | pBit;
                        blkMaskPtr[d] = md | pBit;
                        added += (ma == 0) + (mb == 0) + (mc == 0) + (md == 0);
                        valid = 1;
                    } else {
                        for (uint32_t i = 0; i < 4; ++i) {
                            uint32_t u = qBlkPtr[j + i];
                            if (u >= cachedBlocks) continue;
                            auto prev = blkMaskPtr[u];
                            if ((prev & pBit) || codePtr[u] >= cap) {
                                exact = true;
                                break;
                            }
                            blkMaskPtr[u] = prev | pBit;
                            added += prev == 0;
                            valid = 1;
                        }
                        if (exact) break;
                    }
                }
                unionBlocks += added;
                if (exact || unionBlocks > kMaxUnionBlocks) {
                    const uint16_t invBit = static_cast<uint16_t>(~pBit);
                    for (uint32_t j = 0u; j < kBlocksPerRow; ++j) {
                        const uint32_t u = static_cast<uint32_t>(qBlkPtr[j]);
                        if (u >= cachedBlocks) continue;
                        const uint16_t m = blkMaskPtr[u];
                        if ((m & pBit) != 0u) {
                            const uint16_t nm = m & invBit;
                            blkMaskPtr[u] = nm;
                        }
                    }
                    if (curStep) FlushActiveUnion(groupBegin + pStart, curStep);
                    if (exact) {
                        EmitExact(groupBegin + p, qBlkPtr);
                        ++p;
                    }
                    pStart = p;
                    curStep = 0u;
                    unionBlocks = 0u;
                    continue;
                }

                if (valid == 0u) {
                    if (curStep > 0u) {
                        FlushActiveUnion(groupBegin + pStart, curStep);
                    }
                    EmitCounts(groupBegin + p, 0u, 1u, 0u);
                    ++p;
                    pStart = p;
                    curStep = 0u;
                    unionBlocks = 0u;
                    continue;
                }

                ++curStep;
                ++p;
            }

            if (curStep > 0u) {
                FlushActiveUnion(groupBegin + pStart, curStep);
            }
        }
        if (emitInFlight[0]) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            emitInFlight[0] = false;
        }
        if (emitInFlight[1]) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
            emitInFlight[1] = false;
        }
        if (cntInFlight) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
            cntInFlight = false;
        }
        if (dmaCntInFlight) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
            dmaCntInFlight = false;
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tbCode, tbBlkMask, tbOcc, tbBit, tbInBlk, tbWin, tbOutMk16, tbDmaCmd, tbDmaCnt, tbCnt;
    LocalTensor<uint32_t> ubCode;
    LocalTensor<int32_t> ubBit, ubInBlk, ubWin, ubDmaCnt, ubCnt;
    LocalTensor<uint16_t> ubBlkMask, ubOutMk16;
    LocalTensor<uint64_t> ubDmaCmd;
    GlobalTensor<int32_t> gBlocks, gTable, gDmaCnts, gUCounts;
    GlobalTensor<uint32_t> gWsCode;
    GlobalTensor<uint64_t> gDmaCmds;
    GlobalTensor<uint16_t> gUMask16;
    GlobalTensor<bfloat16_t> gQIn, gQPacked;
    const __ubuf__ uint32_t *codePtr;
    const __ubuf__ int32_t *inBlkPtr;
    const __ubuf__ int32_t *winPtr;
    __ubuf__ uint16_t *blkMaskPtr;
    __ubuf__ uint16_t *outMkPtr;
    __ubuf__ uint64_t *dmaCmdPtr;
    __ubuf__ int32_t *dmaCntPtr;
    __ubuf__ int32_t *cntPtr;
    uint32_t rows, length, cap, outWidth, qHeads, kvHeads;
    uint32_t maxValidBlocks, cachedBlocks, bufBlocks, bufBitWords;
    uint32_t winStart, winLen, emitBuf;
    bool usedWin, emitInFlight[2], cntInFlight, dmaCntInFlight;
    uint64_t tableOffset;
};

}  // namespace
