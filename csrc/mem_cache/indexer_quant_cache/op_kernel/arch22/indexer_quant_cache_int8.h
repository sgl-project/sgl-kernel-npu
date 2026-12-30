// SPDX-License-Identifier: Apache-2.0
// Ascend 910_93 (A3): adapt the A5 indexer_quant_cache_fp8 grouped writer.
// A page contains [128 x 128 int8 keys] followed by [128 fp16 scales].
#include "kernel_operator.h"
#pragma once
#include "../indexer_quant_cache_packed_tiling.h"

namespace indexer_cache::arch22 {
using namespace AscendC;
constexpr uint32_t D = 128, PAGE = indexer_cache::kPageSize, BYTES = 16640;
constexpr uint32_t TILE = indexer_cache::kInt8Tile, GROUP = indexer_cache::kInt8Group, SROW = 16;
constexpr uint32_t K = TILE * D;
template<HardEvent E> __aicore__ inline void Sync() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline int64_t KOff(uint32_t s) {
    return static_cast<int64_t>(s / PAGE) * BYTES + s % PAGE * D;
}
__aicore__ inline int64_t SOff(uint32_t s) {
    return static_cast<int64_t>(s / PAGE) * (BYTES/2) + PAGE*D/2 + s%PAGE;
}
__aicore__ inline bool Continuous(const LocalTensor<int32_t>& ids, uint32_t r, uint32_t start) {
    if (ids.GetValue(r+1) != static_cast<int32_t>(start+1)) return false;
    uint32_t mismatch = 0;
    for (uint32_t j=2; j<GROUP; ++j)
        mismatch |= static_cast<uint32_t>(ids.GetValue(r+j)) ^ (start+j);
    return mismatch==0;
}

// Quantization is computed in fp32. Rounding the stored scale must not
// affect the int8 payload. Two fp32 vector repeats cover each 128-element row.
__aicore__ inline void Quant(LocalTensor<bfloat16_t> x, LocalTensor<int8_t> k, LocalTensor<half> scale,
                             LocalTensor<float> work, uint32_t n) {
    auto data = work;
    auto tmp = work[K];
    auto peak = work[2*K];
    auto factor = work[2*K+TILE];
    auto numerator = work[2*K+2*TILE];
    auto broad = work[2*K+3*TILE];
    const uint32_t len=n*D;
    const uint8_t rows=static_cast<uint8_t>(n);
    Cast(data,x,RoundMode::CAST_NONE,len);
    Duplicate(numerator,127.0f,TILE);
    PipeBarrier<PIPE_V>();
    Abs(tmp,data,len);
    PipeBarrier<PIPE_V>();
    Max(tmp,tmp,tmp[64],64,rows,{1,1,1,16,16,16});
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak,tmp,64,rows,1,1,16,ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Div(factor,numerator,peak,n);
    PipeBarrier<PIPE_V>();
    Muls(peak,peak,1.0f/127.0f,n);
    Brcb(broad,factor,static_cast<uint8_t>((n+7)/8),{1,8});
    PipeBarrier<PIPE_V>();
    Cast(scale,peak,RoundMode::CAST_RINT,n);
    Mul(tmp,data,broad,64,rows,{1,1,0,16,16,1});
    Mul(tmp[64],data[64],broad,64,rows,{1,1,0,16,16,1});
    PipeBarrier<PIPE_V>();
    auto ints=data.ReinterpretCast<int16_t>();
    auto halves=tmp.ReinterpretCast<half>();
    Cast(ints,tmp,RoundMode::CAST_RINT,len);
    PipeBarrier<PIPE_V>();
    Cast(halves,ints,RoundMode::CAST_ROUND,len);
    PipeBarrier<PIPE_V>();
    Cast(k,halves,RoundMode::CAST_TRUNC,len);
}

__aicore__ inline void IndexerQuantCacheInt8(GM_ADDR input, GM_ADDR mapping, GM_ADDR dst,
                                            uint32_t size, uint32_t pages, uint32_t tile) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    constexpr uint32_t ID = K;
    constexpr uint32_t SCALE = ID+TILE*4;
    constexpr uint32_t PADDED = SCALE+TILE*2;
    constexpr uint32_t INPUT = PADDED+TILE*SROW*2;
    constexpr uint32_t TMP = INPUT+K*2;
    constexpr uint32_t total = TMP+4*(2*K+11*TILE);
    static_assert(total <= 192*1024);
    pipe.InitBuffer(storage,total);
    auto buf=storage.Get<uint8_t>();
    auto k=buf.ReinterpretCast<int8_t>();
    auto loc=buf[ID].ReinterpretCast<int32_t>();
    auto s=buf[SCALE].ReinterpretCast<half>();
    auto aligned=buf[PADDED].ReinterpretCast<half>();
    GlobalTensor<int32_t> ids;
    GlobalTensor<int8_t> outK;
    GlobalTensor<half> outS;
    GlobalTensor<bfloat16_t> in;
    ids.SetGlobalBuffer((__gm__ int32_t*)mapping);
    outK.SetGlobalBuffer((__gm__ int8_t*)dst);
    outS.SetGlobalBuffer((__gm__ half*)dst);
    in.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    const uint32_t step=GetBlockNum()*tile;
    for(uint32_t base=GetBlockIdx()*tile;base<size;base+=step) {
        const uint32_t count=(size-base<tile)?size-base:tile;
        DataCopyPad(loc,ids[base],DataCopyExtParams{1,count*4,0,0,0},
                    DataCopyPadExtParams<int32_t>{false,0,0,0});
        auto x=buf[INPUT].ReinterpretCast<bfloat16_t>();
        DataCopy(x,in[static_cast<int64_t>(base)*D],count*D);
        Sync<HardEvent::MTE2_V>();
        Quant(x,k,s,buf[TMP].ReinterpretCast<float>(),count);
        PipeBarrier<PIPE_V>();
        Brcb(aligned,s,static_cast<uint8_t>((count+7)/8),{1,8});
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_MTE3>();
        for(uint32_t r=0;r<count;r+=GROUP) {
            uint32_t first=static_cast<uint32_t>(loc.GetValue(r));
            if (count-r>=GROUP && first/PAGE<pages && first%PAGE<=PAGE-GROUP
                && Continuous(loc,r,first)) {
                DataCopy(outK[KOff(first)],k[r*D],GROUP*D);
                DataCopy(outS[SOff(first)],s[r],GROUP);
            } else {
                for(uint32_t j=r;j<count && j<r+GROUP;j++) {
                    uint32_t slot=static_cast<uint32_t>(loc.GetValue(j));
                    if(slot/PAGE>=pages) continue;
                    DataCopy(outK[KOff(slot)],k[j*D],D);
                    DataCopyPad(outS[SOff(slot)],aligned[j*SROW],DataCopyExtParams{1,2,0,0,0});
                }
            }
        }
        if(size-base>step) PipeBarrier<PIPE_ALL>();
    }
}
} // namespace indexer_cache::arch22
