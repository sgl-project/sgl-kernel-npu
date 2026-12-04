#pragma once
#include "dcp_aiv_sync.h"
namespace DcpAiv {
template <int kPeers>
__aicore__ inline void Gather(GM_ADDR n, GM_ADDR r, GM_ADDR no, GM_ADDR ro, GM_ADDR windows, GM_ADDR state, int queries,
                              int nt, int nh, int rt, int rh)
{
    const int pe = Meta(windows, 6), block = GetBlockIdx();
    const int cap = Meta(windows, 5);
    GM_ADDR ws = Peer(windows, pe) + kDataOffset;
    const int work = queries < cap ? queries : cap;
    const int heads = TileHeads(work, kHeads), output_rows = kPeers * heads;
    const uint64_t nope_elems = uint64_t(cap) * kPeers * kHeads * kWidth;
    const uint64_t slot_bytes = uint64_t(cap) * kPeers * kHeads * (kWidth + kRope) * 2;
    TPipe pipe;
    Barrier barrier(pipe, windows, kPeers, pe);
    TBuf<QuePosition::VECCALC> nb, rb, eb;
    pipe.InitBuffer(nb, output_rows * kWidth * 2);
    pipe.InitBuffer(rb, output_rows * kRope * 2);
    pipe.InitBuffer(eb, 32);
    auto nv = nb.Get<bfloat16_t>();
    auto rv = rb.Get<bfloat16_t>();
    auto epoch = eb.Get<uint32_t>();
    auto epoch_gm = Global(reinterpret_cast<__gm__ uint32_t *>(state + block * 32));
    DataCopy(epoch, epoch_gm, 8);
    PipeBarrier<PIPE_ALL>();
    uint32_t round = epoch.GetValue(0), phase = round & 1U;
    auto ni = Global(reinterpret_cast<__gm__ bfloat16_t *>(n));
    auto ri = Global(reinterpret_cast<__gm__ bfloat16_t *>(r));
    auto nout = Global(reinterpret_cast<__gm__ bfloat16_t *>(no));
    auto rout = Global(reinterpret_cast<__gm__ bfloat16_t *>(ro));
    for (int base = 0; base < queries; base += cap) {
        const int count = queries - base < cap ? queries - base : cap;
        const int tiles = count * kHeads / heads;
        auto *nr = reinterpret_cast<__gm__ bfloat16_t *>(ws + phase * slot_bytes);
        auto *rr = nr + nope_elems;
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int token = tile / (kHeads / heads), head = tile % (kHeads / heads) * heads;
            if (nh == kWidth) {
                DataCopy(nv, ni[uint64_t(base + token) * nt + head * nh], heads * kWidth);
            } else {
                for (int h = 0; h < heads; ++h)
                    DataCopy(nv[h * kWidth], ni[uint64_t(base + token) * nt + (head + h) * nh], kWidth);
            }
            if (rh == kRope) {
                DataCopy(rv, ri[uint64_t(base + token) * rt + head * rh], heads * kRope);
            } else {
                for (int h = 0; h < heads; ++h)
                    DataCopy(rv[h * kRope], ri[uint64_t(base + token) * rt + (head + h) * rh], kRope);
            }
            PipeBarrier<PIPE_ALL>();
            const int row = token * kPeers * kHeads + pe * kHeads + head;
            for (int dst = 0; dst < kPeers; ++dst) {
                DataCopy(Global(reinterpret_cast<__gm__ bfloat16_t *>(Peer(windows, dst) + kDataOffset +
                                                                      phase * slot_bytes + uint64_t(row) * kWidth * 2)),
                         nv, heads * kWidth);
                DataCopy(
                    Global(reinterpret_cast<__gm__ bfloat16_t *>(Peer(windows, dst) + kDataOffset + phase * slot_bytes +
                                                                 nope_elems * 2 + uint64_t(row) * kRope * 2)),
                    rv, heads * kRope);
            }
            PipeBarrier<PIPE_ALL>();
        }
        barrier.Wait(round + 1);
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int row = tile * output_rows;
            DataCopy(nv, Global(nr)[row * kWidth], output_rows * kWidth);
            DataCopy(rv, Global(rr)[row * kRope], output_rows * kRope);
            PipeBarrier<PIPE_ALL>();
            DataCopy(nout[(uint64_t(base) * kPeers * kHeads + row) * kWidth], nv, output_rows * kWidth);
            DataCopy(rout[(uint64_t(base) * kPeers * kHeads + row) * kRope], rv, output_rows * kRope);
            PipeBarrier<PIPE_ALL>();
        }
        ++round;
        phase = round & 1U;
    }
    epoch.SetValue(0, round);
    DataCopy(epoch_gm, epoch, 8);
    PipeBarrier<PIPE_ALL>();
}
template <int kPeers>
__aicore__ inline void Reduce(GM_ADDR out, GM_ADDR maxima, GM_ADDR sums, GM_ADDR result, GM_ADDR windows, GM_ADDR state,
                              int queries)
{
    const int pe = Meta(windows, 6), block = GetBlockIdx();
    const int cap = Meta(windows, 5);
    GM_ADDR ws = Peer(windows, pe) + kDataOffset;
    const int work = queries < cap ? queries : cap;
    const int heads = TileHeads(work, 8), elements = heads * kWidth;
    const uint64_t peer_elems = uint64_t(cap) * kHeads * kWidth;
    const uint64_t peer_stats = uint64_t(cap) * kHeads * 16;
    const uint64_t slot_bytes = uint64_t(cap) * kPeers * kHeads * (kWidth + kRope) * 2;
    TPipe pipe;
    Barrier barrier(pipe, windows, kPeers, pe);
    TBuf<QuePosition::VECCALC> eb, vb, fb, ab, sb, wb, mb, normb, stagingb, sendsb;
    pipe.InitBuffer(eb, 32);
    pipe.InitBuffer(vb, elements * 2);
    pipe.InitBuffer(fb, elements * 4);
    pipe.InitBuffer(ab, elements * 4);
    pipe.InitBuffer(sb, kPeers * 16 * 4);
    pipe.InitBuffer(wb, kPeers * 8 * 4);
    pipe.InitBuffer(mb, 32);
    pipe.InitBuffer(normb, 32);
    pipe.InitBuffer(stagingb, kPeers * elements * 2);
    pipe.InitBuffer(sendsb, kPeers * 16 * 4);
    auto epoch = eb.Get<uint32_t>();
    auto values = vb.Get<bfloat16_t>();
    auto cast_values = fb.Get<float>();
    auto accum = ab.Get<float>();
    auto stats = sb.Get<float>();
    auto weights = wb.Get<float>();
    auto vm = mb.Get<float>();
    auto vn = normb.Get<float>();
    auto staging = stagingb.Get<bfloat16_t>();
    auto send_stats = sendsb.Get<float>();
    auto epoch_gm = Global(reinterpret_cast<__gm__ uint32_t *>(state + block * 32));
    DataCopy(epoch, epoch_gm, 8);
    PipeBarrier<PIPE_ALL>();
    uint32_t round = epoch.GetValue(0), phase = round & 1U;
    auto input = Global(reinterpret_cast<__gm__ bfloat16_t *>(out));
    auto mi = Global(reinterpret_cast<__gm__ float *>(maxima));
    auto si = Global(reinterpret_cast<__gm__ float *>(sums));
    auto output = Global(reinterpret_cast<__gm__ bfloat16_t *>(result));
    for (int base = 0; base < queries; base += cap) {
        const int count = queries - base < cap ? queries - base : cap;
        const int tiles = count * kHeads / heads;
        auto *recv = reinterpret_cast<__gm__ bfloat16_t *>(ws + phase * slot_bytes);
        auto *stat_ptr = reinterpret_cast<__gm__ float *>(recv + kPeers * peer_elems);
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int token = tile / (kHeads / heads), head = tile % (kHeads / heads) * heads;
            for (int dst = 0; dst < kPeers; ++dst) {
                const uint64_t row = uint64_t(base + token) * kPeers * kHeads + dst * kHeads + head;
                DataCopy(staging[dst * elements], input[row * kWidth], elements);
                DataCopy(send_stats[dst * 16], mi[row & ~uint64_t(7)], 8);
                DataCopy(send_stats[dst * 16 + 8], si[row & ~uint64_t(7)], 8);
            }
            PipeBarrier<PIPE_ALL>();
            for (int dst = 0; dst < kPeers; ++dst) {
                auto dv = Global(reinterpret_cast<__gm__ bfloat16_t *>(
                    Peer(windows, dst) + kDataOffset + phase * slot_bytes + (pe * peer_elems + tile * elements) * 2));
                auto ds = Global(reinterpret_cast<__gm__ float *>(Peer(windows, dst) + kDataOffset +
                                                                  phase * slot_bytes + kPeers * peer_elems * 2 +
                                                                  (pe * peer_stats + tile * 16) * 4));
                DataCopy(dv, staging[dst * elements], elements);
                DataCopy(ds, send_stats[dst * 16], 16);
            }
            PipeBarrier<PIPE_ALL>();
        }
        barrier.Wait(round + 1);
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int head = tile % (kHeads / heads) * heads, first_stat = head & 7;
            for (int src = 0; src < kPeers; ++src) {
                DataCopy(stats[src * 16], Global(stat_ptr)[src * peer_stats + tile * 16], 16);
                DataCopy(staging[src * elements], Global(recv)[src * peer_elems + tile * elements], elements);
            }
            PipeBarrier<PIPE_ALL>();
            for (int src = 0; src < kPeers; ++src) {
                Ln(weights[src * 8], stats[src * 16 + 8], 8);
            }
            PipeBarrier<PIPE_V>();
            for (int src = 0; src < kPeers; ++src) {
                Add(weights[src * 8], weights[src * 8], stats[src * 16], 8);
            }
            PipeBarrier<PIPE_V>();
            Max(vm, weights, weights[8], 8);
            PipeBarrier<PIPE_V>();
            for (int src = 2; src < kPeers; ++src) {
                Max(vm, vm, weights[src * 8], 8);
                PipeBarrier<PIPE_V>();
            }
            for (int src = 0; src < kPeers; ++src) {
                Sub(weights[src * 8], weights[src * 8], vm, 8);
            }
            PipeBarrier<PIPE_V>();
            for (int src = 0; src < kPeers; ++src) {
                Exp(weights[src * 8], weights[src * 8], 8);
            }
            PipeBarrier<PIPE_V>();
            Add(vn, weights, weights[8], 8);
            PipeBarrier<PIPE_V>();
            for (int src = 2; src < kPeers; ++src) {
                Add(vn, vn, weights[src * 8], 8);
                PipeBarrier<PIPE_V>();
            }
            for (int src = 0; src < kPeers; ++src) {
                Div(weights[src * 8], weights[src * 8], vn, 8);
            }
            PipeBarrier<PIPE_ALL>();

            Duplicate(accum, 0.0f, elements);
            PipeBarrier<PIPE_ALL>();
            for (int src = 0; src < kPeers; ++src) {
                Cast(cast_values, staging[src * elements], RoundMode::CAST_NONE, elements);
                PipeBarrier<PIPE_V>();
                for (int h = 0; h < heads; ++h)
                    Muls(cast_values[h * kWidth], cast_values[h * kWidth], weights.GetValue(src * 8 + first_stat + h),
                         kWidth);
                PipeBarrier<PIPE_V>();
                Add(accum, accum, cast_values, elements);
                PipeBarrier<PIPE_ALL>();
            }
            Cast(values, accum, RoundMode::CAST_RINT, elements);
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[(uint64_t(base) * kHeads + tile * heads) * kWidth], values, elements);
            PipeBarrier<PIPE_ALL>();
        }
        ++round;
        phase = round & 1U;
    }
    epoch.SetValue(0, round);
    DataCopy(epoch_gm, epoch, 8);
    PipeBarrier<PIPE_ALL>();
}

}  // namespace DcpAiv
