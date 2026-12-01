
#include <cstring>
#include <algorithm>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"
using namespace AscendC;
namespace {
// Model/topology constants; query count is a runtime argument.
constexpr int kHeads = 16, kWidth = 512, kRope = 64;
int peer_count = 0;
constexpr int kBlocks = 16, kEpochBytes = kBlocks * 32;
void *workspace = nullptr;
uint64_t ffts = 0;
int capacity = 0;
size_t q_bytes = 0;
size_t QSlot(int cap)
{
    return size_t(cap) * peer_count * kHeads * (kWidth + kRope) * 2;
}
size_t MergeSlot(int cap)
{
    return size_t(peer_count) * cap * kHeads * (kWidth * 2 + 16 * sizeof(float));
}
template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ T *p)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(p);
    return t;
}
__aicore__ inline int TileHeads(int queries, int limit)
{
    const int rows = (queries * kHeads + kBlocks - 1) / kBlocks;
    int tile = 1;
    while (tile * 2 <= limit && tile * 2 <= rows) {
        tile *= 2;
    }
    return tile;
}
// Grid-stride tiles cover arbitrary N. Larger inputs stream chunks through
// two slots, keeping captured workspace addresses stable.
template <int kPeers>
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dcp_q_dynamic_kernel(uint64_t config, GM_ADDR n, GM_ADDR r,
                                                                              GM_ADDR no, GM_ADDR ro, GM_ADDR ws,
                                                                              int queries, int cap, int nt, int nh,
                                                                              int rt, int rh)
{
    util_set_ffts_config(config);
    const int pe = aclshmem_my_pe(), block = GetBlockIdx();
    const int work = queries < cap ? queries : cap;
    const int heads = TileHeads(work, kHeads), output_rows = kPeers * heads;
    const uint64_t nope_elems = uint64_t(cap) * kPeers * kHeads * kWidth;
    const uint64_t slot_bytes = uint64_t(cap) * kPeers * kHeads * (kWidth + kRope) * 2;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> nb, rb, eb;
    pipe.InitBuffer(nb, output_rows * kWidth * 2);
    pipe.InitBuffer(rb, output_rows * kRope * 2);
    pipe.InitBuffer(eb, 32);
    auto nv = nb.Get<bfloat16_t>();
    auto rv = rb.Get<bfloat16_t>();
    auto epoch = eb.Get<uint32_t>();
    auto epoch_gm = Global(reinterpret_cast<__gm__ uint32_t *>(ws + 2 * slot_bytes + block * 32));
    DataCopy(epoch, epoch_gm, 8);
    PipeBarrier<PIPE_ALL>();
    uint32_t phase = epoch.GetValue(0);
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
                DataCopy(Global(reinterpret_cast<__gm__ bfloat16_t *>(aclshmem_ptr(nr + row * kWidth, dst))), nv,
                         heads * kWidth);
                DataCopy(Global(reinterpret_cast<__gm__ bfloat16_t *>(aclshmem_ptr(rr + row * kRope, dst))), rv,
                         heads * kRope);
            }
            PipeBarrier<PIPE_ALL>();
        }
        aclshmemx_sync_vec_all();
        for (int tile = block; tile < tiles; tile += kBlocks) {
            const int row = tile * output_rows;
            DataCopy(nv, Global(nr)[row * kWidth], output_rows * kWidth);
            DataCopy(rv, Global(rr)[row * kRope], output_rows * kRope);
            PipeBarrier<PIPE_ALL>();
            DataCopy(nout[(uint64_t(base) * kPeers * kHeads + row) * kWidth], nv, output_rows * kWidth);
            DataCopy(rout[(uint64_t(base) * kPeers * kHeads + row) * kRope], rv, output_rows * kRope);
            PipeBarrier<PIPE_ALL>();
        }
        phase ^= 1U;
    }
    epoch.SetValue(0, phase);
    DataCopy(epoch_gm, epoch, 8);
    PipeBarrier<PIPE_ALL>();
}
template <int kPeers>
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dcp_merge_dynamic_kernel(uint64_t config, GM_ADDR out,
                                                                                  GM_ADDR maxima, GM_ADDR sums,
                                                                                  GM_ADDR result, GM_ADDR ws,
                                                                                  int queries, int cap)
{
    util_set_ffts_config(config);
    const int pe = aclshmem_my_pe(), block = GetBlockIdx();
    const int work = queries < cap ? queries : cap;
    const int heads = TileHeads(work, 8), elements = heads * kWidth;
    const uint64_t peer_elems = uint64_t(cap) * kHeads * kWidth;
    const uint64_t peer_stats = uint64_t(cap) * kHeads * 16;
    const uint64_t slot_bytes = kPeers * (peer_elems * 2 + peer_stats * 4);
    TPipe pipe;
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
    auto epoch_gm = Global(reinterpret_cast<__gm__ uint32_t *>(ws + 2 * slot_bytes + block * 32));
    DataCopy(epoch, epoch_gm, 8);
    PipeBarrier<PIPE_ALL>();
    uint32_t phase = epoch.GetValue(0);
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
                auto dv = Global(
                    reinterpret_cast<__gm__ bfloat16_t *>(aclshmem_ptr(recv + pe * peer_elems + tile * elements, dst)));
                auto ds =
                    Global(reinterpret_cast<__gm__ float *>(aclshmem_ptr(stat_ptr + pe * peer_stats + tile * 16, dst)));
                DataCopy(dv, staging[dst * elements], elements);
                DataCopy(ds, send_stats[dst * 16], 16);
            }
            PipeBarrier<PIPE_ALL>();
        }
        aclshmemx_sync_vec_all();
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
        phase ^= 1U;
    }
    epoch.SetValue(0, phase);
    DataCopy(epoch_gm, epoch, 8);
    PipeBarrier<PIPE_ALL>();
}

}  // namespace

// One SHMEM context belongs to one DCP group in each worker process.
extern "C" int sgl_dcp_shmem_init(int rank, int peers, const char *address, int cap)
{
    if (workspace || cap <= 0 || (peers != 2 && peers != 4) || rank < 0 || rank >= peers) return -1;
    aclshmemx_init_attr_t attr{};
    if (std::strlen(address) >= sizeof(attr.ip_port)) return -1;
    peer_count = peers;
    capacity = cap;
    q_bytes = 2 * QSlot(cap) + kEpochBytes;
    const size_t bytes = q_bytes + 2 * MergeSlot(cap) + kEpochBytes;
    constexpr size_t align = 2UL << 20;
    attr.my_pe = rank;
    attr.n_pes = peers;
    attr.local_mem_size = std::max(size_t(32UL << 20), (bytes + (8UL << 20) + align - 1) / align * align);
    std::strcpy(attr.ip_port, address);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    int rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    if (rc) return rc;
    workspace = aclshmem_malloc(bytes);
    if (!workspace) {
        aclshmem_finalize();
        return -2;
    }
    auto *ptr = static_cast<uint8_t *>(workspace);
    rc = aclrtMemset(ptr + 2 * QSlot(cap), kEpochBytes, 0, kEpochBytes);
    if (!rc) rc = aclrtMemset(ptr + q_bytes + 2 * MergeSlot(cap), kEpochBytes, 0, kEpochBytes);
    if (rc) {
        aclshmem_free(workspace);
        workspace = nullptr;
        aclshmem_finalize();
        return rc;
    }
    ffts = util_get_ffts_config();
    aclshmem_barrier_all();
    return 0;
}

extern "C" void sgl_dcp_shmem_gather_q(void *stream, uint8_t *n, uint8_t *r, uint8_t *no, uint8_t *ro, int queries,
                                       int nt, int nh, int rt, int rh)
{
    if (!queries) return;
    auto *ws = static_cast<uint8_t *>(workspace);
    if (peer_count == 2)
        dcp_q_dynamic_kernel<2>
            <<<kBlocks, nullptr, stream>>>(ffts, n, r, no, ro, ws, queries, capacity, nt, nh, rt, rh);
    else
        dcp_q_dynamic_kernel<4>
            <<<kBlocks, nullptr, stream>>>(ffts, n, r, no, ro, ws, queries, capacity, nt, nh, rt, rh);
}

extern "C" void sgl_dcp_shmem_output_reduce(void *stream, uint8_t *in, uint8_t *m, uint8_t *s, uint8_t *out,
                                            int queries)
{
    if (!queries) return;
    auto *ws = static_cast<uint8_t *>(workspace) + q_bytes;
    if (peer_count == 2)
        dcp_merge_dynamic_kernel<2><<<kBlocks, nullptr, stream>>>(ffts, in, m, s, out, ws, queries, capacity);
    else
        dcp_merge_dynamic_kernel<4><<<kBlocks, nullptr, stream>>>(ffts, in, m, s, out, ws, queries, capacity);
}

extern "C" int sgl_dcp_shmem_finalize()
{
    if (workspace) {
        aclshmem_free(workspace);
        workspace = nullptr;
    }
    return aclshmem_finalize();
}
