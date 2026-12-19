#pragma once
#include "dcp_aiv_sync.h"
namespace DcpAiv {
__aicore__ inline void Gather(GM_ADDR n, GM_ADDR r, GM_ADDR no, GM_ADDR ro, GM_ADDR windows, GM_ADDR state, int queries,
                              int peers, int localHeads, uint64_t nt, uint64_t nh, uint64_t rt, uint64_t rh)
{
    const int pe = Meta(windows, 2), block = GetBlockIdx();
    const uint64_t offset = DataOffset(peers);
    const uint64_t slot_bytes = ((Meta(windows, 0) - offset) / 2) & ~uint64_t(31);
    const int requested = Meta(windows, 1);
    const int fit = slot_bytes / (uint64_t(peers) * localHeads * (kWidth + kRope) * 2);
    const int cap = requested < fit ? requested : fit;
    GM_ADDR ws = Peer(windows, pe) + offset;
    const int work = queries < cap ? queries : cap;
    const int heads = TileHeads(work, localHeads, kStagingHeads);
    const int output_rows = peers * heads < kStagingHeads ? peers * heads : kStagingHeads;
    const uint64_t nope_elems = uint64_t(cap) * peers * localHeads * kWidth;
    TPipe pipe;
    Barrier barrier(pipe, windows, peers, pe);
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
        const int tiles = count * localHeads / heads;
        auto *nr = reinterpret_cast<__gm__ bfloat16_t *>(ws + phase * slot_bytes);
        auto *rr = nr + nope_elems;
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int token = tile / (localHeads / heads), head = tile % (localHeads / heads) * heads;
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
            // Stage all peers of the same tile next to one another.
            const int row = (tile * peers + pe) * heads;
            for (int dst = 0; dst < peers; ++dst) {
                DataCopy(Global(reinterpret_cast<__gm__ bfloat16_t *>(Peer(windows, dst) + offset + phase * slot_bytes +
                                                                      uint64_t(row) * kWidth * 2)),
                         nv, heads * kWidth);
                DataCopy(Global(reinterpret_cast<__gm__ bfloat16_t *>(Peer(windows, dst) + offset + phase * slot_bytes +
                                                                      nope_elems * 2 + uint64_t(row) * kRope * 2)),
                         rv, heads * kRope);
            }
            PipeBarrier<PIPE_ALL>();
        }
        barrier.Wait(round + 1);
        // Keep the producer block as the consumer. One strided copy places
        // the peer tiles into the head layout required by sparse attention.
        const int gap = localHeads - heads;
        const int group = gap > 65535 / (kWidth / 16) ? 1 : output_rows / heads;
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int token = tile / (localHeads / heads), head = tile % (localHeads / heads) * heads;
            for (int start = 0; start < peers; start += group) {
                const int size = peers - start < group ? peers - start : group;
                const uint64_t row = (uint64_t(tile) * peers + start) * heads;
                DataCopy(nv, Global(nr)[row * kWidth], size * heads * kWidth);
                DataCopy(rv, Global(rr)[row * kRope], size * heads * kRope);
                PipeBarrier<PIPE_ALL>();
                const uint64_t dst = (uint64_t(base + token) * peers + start) * localHeads + head;
                const uint16_t stride = size > 1 ? gap : 0;
                DataCopy(nout[dst * kWidth], nv,
                         DataCopyParams{static_cast<uint16_t>(size), static_cast<uint16_t>(heads * kWidth / 16), 0,
                                        static_cast<uint16_t>(stride * kWidth / 16)});
                DataCopy(rout[dst * kRope], rv,
                         DataCopyParams{static_cast<uint16_t>(size), static_cast<uint16_t>(heads * kRope / 16), 0,
                                        static_cast<uint16_t>(stride * kRope / 16)});
                PipeBarrier<PIPE_ALL>();
            }
        }
        ++round;
        phase = round & 1U;
    }
    epoch.SetValue(0, round);
    DataCopy(epoch_gm, epoch, 8);
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void Reduce(GM_ADDR out, GM_ADDR maxima, GM_ADDR sums, GM_ADDR result, GM_ADDR windows, GM_ADDR state,
                              int queries, int peers, int localHeads)
{
    const int pe = Meta(windows, 2), block = GetBlockIdx();
    const uint64_t offset = DataOffset(peers);
    const uint64_t slot_bytes = ((Meta(windows, 0) - offset) / 2) & ~uint64_t(31);
    const int requested = Meta(windows, 1);
    const int fit = slot_bytes / (uint64_t(peers) * localHeads * (kWidth + kRope) * 2);
    const int cap = requested < fit ? requested : fit;
    GM_ADDR ws = Peer(windows, pe) + offset;
    const int work = queries < cap ? queries : cap;
    const int heads = TileHeads(work, localHeads, 8), elements = heads * kWidth;
    // Keep both BF16 and FP32 views of a batch in UB.
    constexpr int kReduceHeads = 32;
    const int batch = peers * heads <= kReduceHeads ? peers : kReduceHeads / heads;
    const bool aligned = localHeads % 8 == 0 && localHeads <= 2048;
    const uint64_t peer_elems = uint64_t(cap) * localHeads * kWidth;
    const uint64_t peer_stats = uint64_t(cap) * localHeads * 16;
    TPipe pipe;
    Barrier barrier(pipe, windows, peers, pe);
    TBuf<QuePosition::VECCALC> eb, vb, fb, ab, sb, wb, mb, normb, stagingb, sendsb;
    pipe.InitBuffer(eb, 32);
    pipe.InitBuffer(vb, elements * 2);
    pipe.InitBuffer(fb, batch * elements * 4);
    pipe.InitBuffer(ab, elements * 4);
    pipe.InitBuffer(sb, peers * 16 * 4);
    pipe.InitBuffer(wb, peers * 8 * 4);
    pipe.InitBuffer(mb, 32);
    pipe.InitBuffer(normb, 32);
    pipe.InitBuffer(stagingb, batch * elements * 2);
    pipe.InitBuffer(sendsb, batch * 16 * 4);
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
        const int tiles = count * localHeads / heads;
        // One tile per block and one send batch: the local slice is still
        // resident in staging when the matching receive starts.
        const bool keep_local = tiles <= kBlocks && batch == peers;
        auto *recv = reinterpret_cast<__gm__ bfloat16_t *>(ws + phase * slot_bytes);
        auto *stat_ptr = reinterpret_cast<__gm__ float *>(recv + peers * peer_elems);
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int token = tile / (localHeads / heads), head = tile % (localHeads / heads) * heads;
            for (int start = 0; start < peers; start += batch) {
                const int size = peers - start < batch ? peers - start : batch;
                const uint64_t first = (uint64_t(base + token) * peers + start) * localHeads;
                if (aligned) {
                    // Load a whole aligned group of eight statistics. The block
                    // consumes its own lanes after the FP32 normalization.
                    DataCopyParams packed{static_cast<uint16_t>(size), 1, static_cast<uint16_t>(localHeads / 8 - 1), 1};
                    const uint64_t first_stat = first + (head / 8) * 8;
                    DataCopy(send_stats, mi[first_stat], packed);
                    DataCopy(send_stats[8], si[first_stat], packed);
                    DataCopy(staging, input[(first + head) * kWidth],
                             DataCopyParams{static_cast<uint16_t>(size), static_cast<uint16_t>(elements / 16),
                                            static_cast<uint16_t>((localHeads - heads) * kWidth / 16), 0});
                } else {
                    for (int i = 0; i < size; ++i) {
                        const uint64_t row = first + i * localHeads + head;
                        DataCopy(staging[i * elements], input[row * kWidth], elements);
                        DataCopyExtParams params{1, static_cast<uint32_t>(heads * sizeof(float)), 0, 0, 0};
                        DataCopyPadExtParams<float> padding{true, 0, static_cast<uint8_t>(8 - heads), 0.0f};
                        DataCopyPad(send_stats[i * 16], mi[row], params, padding);
                        DataCopyPad(send_stats[i * 16 + 8], si[row], params, padding);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                for (int i = 0; i < size; ++i) {
                    const int dst = start + i;
                    auto dv = Global(reinterpret_cast<__gm__ bfloat16_t *>(
                        Peer(windows, dst) + offset + phase * slot_bytes + (pe * peer_elems + tile * elements) * 2));
                    auto ds = Global(reinterpret_cast<__gm__ float *>(Peer(windows, dst) + offset + phase * slot_bytes +
                                                                      peers * peer_elems * 2 +
                                                                      (pe * peer_stats + tile * 16) * 4));
                    if (!keep_local || dst != pe) DataCopy(dv, staging[i * elements], elements);
                    DataCopy(ds, send_stats[i * 16], 16);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        barrier.Wait(round + 1);
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int lane = aligned ? (tile * heads) % 8 : 0;
            // Split each aligned max/sum pair on input for a single vector
            // log and add over all peers. Preserve the original reduction order.
            for (int src = 0; src < peers; ++src) {
                const uint64_t index = src * peer_stats + tile * 16;
                DataCopy(stats[src * 8], Global(stat_ptr)[index], 8);
                DataCopy(stats[(peers + src) * 8], Global(stat_ptr)[index + 8], 8);
                if (src < batch && (!keep_local || src != pe))
                    DataCopy(staging[src * elements], Global(recv)[src * peer_elems + tile * elements], elements);
            }
            PipeBarrier<PIPE_ALL>();
            Ln(weights, stats[peers * 8], peers * 8);
            PipeBarrier<PIPE_V>();
            Add(weights, weights, stats, peers * 8);
            PipeBarrier<PIPE_V>();
            Max(vm, weights, weights[8], 8);
            PipeBarrier<PIPE_V>();
            for (int src = 2; src < peers; ++src) {
                Max(vm, vm, weights[src * 8], 8);
                PipeBarrier<PIPE_V>();
            }
            for (int src = 0; src < peers; ++src) {
                Sub(weights[src * 8], weights[src * 8], vm, 8);
            }
            PipeBarrier<PIPE_V>();
            Exp(weights, weights, peers * 8);
            PipeBarrier<PIPE_V>();
            Add(vn, weights, weights[8], 8);
            PipeBarrier<PIPE_V>();
            for (int src = 2; src < peers; ++src) {
                Add(vn, vn, weights[src * 8], 8);
                PipeBarrier<PIPE_V>();
            }
            for (int src = 0; src < peers; ++src) {
                Div(weights[src * 8], weights[src * 8], vn, 8);
            }
            PipeBarrier<PIPE_ALL>();

            Duplicate(accum, 0.0f, elements);
            PipeBarrier<PIPE_ALL>();
            for (int start = 0; start < peers; start += batch) {
                const int size = peers - start < batch ? peers - start : batch;
                if (start != 0) {
                    for (int i = 0; i < size; ++i) {
                        DataCopy(staging[i * elements], Global(recv)[(start + i) * peer_elems + tile * elements],
                                 elements);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                Cast(cast_values, staging, RoundMode::CAST_NONE, size * elements);
                PipeBarrier<PIPE_V>();
                for (int i = 0; i < size; ++i) {
                    for (int h = 0; h < heads; ++h) {
                        auto vec = cast_values[i * elements + h * kWidth];
                        Muls(vec, vec, weights.GetValue((start + i) * 8 + lane + h), kWidth);
                    }
                }
                PipeBarrier<PIPE_V>();
                // Keep the FP32 additions in rank order.
                for (int i = 0; i < size; ++i) {
                    Add(accum, accum, cast_values[i * elements], elements);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
            }
            Cast(values, accum, RoundMode::CAST_RINT, elements);
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[(uint64_t(base) * localHeads + tile * heads) * kWidth], values, elements);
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
