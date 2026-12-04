#pragma once
#include "kernel_operator.h"

namespace DcpAiv {
using namespace AscendC;
constexpr uint32_t kHeads = 16, kWidth = 512, kRope = 64, kBlocks = 16;
constexpr uint64_t kDataOffset = 2048;
constexpr uint64_t kRankFlags = kBlocks * 32;
constexpr uint64_t kDoneFlag = kRankFlags + 4 * 32;

template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ T *pointer)
{
    GlobalTensor<T> result;
    result.SetGlobalBuffer(pointer);
    return result;
}
__aicore__ inline GM_ADDR Peer(GM_ADDR windows, uint32_t rank)
{
    return reinterpret_cast<GM_ADDR>(Global(reinterpret_cast<__gm__ uint64_t *>(windows)).GetValue(rank));
}
__aicore__ inline uint64_t Meta(GM_ADDR windows, uint32_t index)
{
    return Global(reinterpret_cast<__gm__ uint64_t *>(windows)).GetValue(index);
}
__aicore__ inline int TileHeads(int queries, int limit)
{
    const int rows = (queries * kHeads + kBlocks - 1) / kBlocks;
    int tile = 1;
    while (tile * 2 <= limit && tile * 2 <= rows)
        tile *= 2;
    return tile;
}

// All blocks fit concurrently. First join local producers, then exchange
// per-rank epochs through the HCCL windows, then release local consumers.
// Monotonic comparisons allow a faster peer to publish the following epoch.
class Barrier
{
public:
    __aicore__ inline Barrier(TPipe &pipe, GM_ADDR windows, uint32_t peers, uint32_t rank)
        : windows_(windows), peers_(peers), rank_(rank)
    {
        pipe.InitBuffer(send_, 32);
        pipe.InitBuffer(poll_, kBlocks * 32);
    }
    __aicore__ inline void Wait(uint32_t sequence)
    {
        auto send = send_.Get<uint32_t>();
        auto poll = poll_.Get<uint32_t>();
        auto local = Peer(windows_, rank_);
        Duplicate(send, sequence, 8);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Flags(local + GetBlockIdx() * 32), send, 8);
        PipeBarrier<PIPE_ALL>();
        if (GetBlockIdx() == 0) {
            Join(local, kBlocks, sequence, poll);
            for (uint32_t peer = 0; peer < peers_; ++peer) {
                DataCopy(Flags(Peer(windows_, peer) + kRankFlags + rank_ * 32), send, 8);
            }
            PipeBarrier<PIPE_ALL>();
            Join(local + kRankFlags, peers_, sequence, poll);
            DataCopy(Flags(local + kDoneFlag), send, 8);
            PipeBarrier<PIPE_ALL>();
        } else {
            Join(local + kDoneFlag, 1, sequence, poll);
        }
    }

private:
    __aicore__ inline GlobalTensor<uint32_t> Flags(GM_ADDR pointer)
    {
        // MC2 peer mappings do not include the allocator's uncached alias.
        // CACHE_MODE_DISABLE adds that alias offset on Ascend910_93.
        return Global(reinterpret_cast<__gm__ uint32_t *>(pointer));
    }
    __aicore__ inline void Join(GM_ADDR pointer, uint32_t count, uint32_t sequence, LocalTensor<uint32_t> poll)
    {
        bool complete;
        do {
            DataCopy(poll, Flags(pointer), count * 8);
            PipeBarrier<PIPE_ALL>();
            complete = true;
            for (uint32_t index = 0; index < count; ++index) {
                complete &= static_cast<int32_t>(poll.GetValue(index * 8) - sequence) >= 0;
            }
        } while (!complete);
    }
    GM_ADDR windows_;
    uint32_t peers_, rank_;
    TBuf<QuePosition::VECCALC> send_, poll_;
};
}  // namespace DcpAiv
