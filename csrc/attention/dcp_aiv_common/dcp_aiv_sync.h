#pragma once
#include "kernel_operator.h"

namespace DcpAiv {
using namespace AscendC;
constexpr uint32_t kWidth = 512, kRope = 64, kBlocks = 16;
constexpr uint32_t kStagingHeads = 64;  // Bound the UB payload, independent of the group size.
__aicore__ inline uint64_t DataOffset(uint32_t peers)
{
    return uint64_t(kBlocks) * peers * 32;
}

template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ T *pointer)
{
    GlobalTensor<T> result;
    result.SetGlobalBuffer(pointer);
    return result;
}
__aicore__ inline GM_ADDR Peer(GM_ADDR windows, uint32_t rank)
{
    return reinterpret_cast<GM_ADDR>(Global(reinterpret_cast<__gm__ uint64_t *>(windows)).GetValue(4 + rank));
}
__aicore__ inline uint64_t Meta(GM_ADDR windows, uint32_t index)
{
    return Global(reinterpret_cast<__gm__ uint64_t *>(windows)).GetValue(index);
}
__aicore__ inline int TileHeads(int queries, int localHeads, int limit)
{
    const int rows = (queries * localHeads + kBlocks - 1) / kBlocks;
    int tile = 1;
    while (tile * 2 <= limit && tile * 2 <= rows && localHeads % (tile * 2) == 0)
        tile *= 2;
    return tile;
}

// Block b sends and consumes the same tiles on every rank. It publishes its
// own epoch after its payload and waits only for block b on the other peers.
// Even idle blocks participate so the ping-pong slots are safe across kernels.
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
        const uint64_t offset = uint64_t(GetBlockIdx()) * peers_ * 32;
        Duplicate(send, sequence, 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t peer = 0; peer < peers_; ++peer) {
            DataCopy(Flags(Peer(windows_, peer) + offset + rank_ * 32), send, 8);
        }
        PipeBarrier<PIPE_ALL>();
        Join(Peer(windows_, rank_) + offset, peers_, sequence, poll);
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
        for (uint32_t start = 0; start < count; start += kBlocks) {
            const uint32_t n = count - start < kBlocks ? count - start : kBlocks;
            bool complete;
            do {
                DataCopy(poll, Flags(pointer + start * 32), n * 8);
                PipeBarrier<PIPE_ALL>();
                complete = true;
                for (uint32_t index = 0; index < n; ++index) {
                    complete &= static_cast<int32_t>(poll.GetValue(index * 8) - sequence) >= 0;
                }
            } while (!complete);
        }
    }
    GM_ADDR windows_;
    uint32_t peers_, rank_;
    TBuf<QuePosition::VECCALC> send_, poll_;
};
}  // namespace DcpAiv
