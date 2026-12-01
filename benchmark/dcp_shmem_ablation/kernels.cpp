// Test-only DCP4 output ablation. Appended to the production translation unit.
namespace {
constexpr int kPeers = 4;
}
namespace {
void *ab_workspace = nullptr;
size_t ab_slot = 0;
__aicore__ inline int PeerBytes(int n, int heads) {
  return n * kHeads * kWidth * 2 + (n * kHeads / heads) * 64;
}
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
dcp_ab_pack_kernel(GM_ADDR in, GM_ADDR maxima, GM_ADDR sums, GM_ADDR packed,
                   int queries) {
  const int block = GetBlockIdx(), heads = TileHeads(queries, 8),
            elements = heads * kWidth;
  const int tiles = queries * kHeads / heads,
            value_bytes = queries * kHeads * kWidth * 2,
            peer_bytes = PeerBytes(queries, heads);
  TPipe pipe;
  TBuf<QuePosition::VECCALC> vb, sb;
  pipe.InitBuffer(vb, kPeers * elements * 2);
  pipe.InitBuffer(sb, kPeers * 16 * 4);
  auto v = vb.Get<bfloat16_t>();
  auto s = sb.Get<float>();
  auto input = Global(reinterpret_cast<__gm__ bfloat16_t *>(in));
  auto mi = Global(reinterpret_cast<__gm__ float *>(maxima));
  auto si = Global(reinterpret_cast<__gm__ float *>(sums));
  for (int tile = block; tile < tiles; tile += kBlocks) {
    const int token = tile / (kHeads / heads),
              head = tile % (kHeads / heads) * heads;
    for (int dst = 0; dst < kPeers; ++dst) {
      const uint64_t row =
          uint64_t(token) * kPeers * kHeads + dst * kHeads + head;
      DataCopy(v[dst * elements], input[row * kWidth], elements);
      DataCopy(s[dst * 16], mi[row & ~uint64_t(7)], 8);
      DataCopy(s[dst * 16 + 8], si[row & ~uint64_t(7)], 8);
    }
    PipeBarrier<PIPE_ALL>();
    for (int dst = 0; dst < kPeers; ++dst) {
      DataCopy(Global(reinterpret_cast<__gm__ bfloat16_t *>(
                   packed + dst * peer_bytes))[tile * elements],
               v[dst * elements], elements);
      DataCopy(Global(reinterpret_cast<__gm__ float *>(
                   packed + dst * peer_bytes + value_bytes))[tile * 16],
               s[dst * 16], 16);
    }
    PipeBarrier<PIPE_ALL>();
  }
}

// Match the fused kernel's per-tile staging, peer order, values/stats writes,
// and synchronization. Only the source is an independently packed GM buffer.
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
dcp_ab_exchange_kernel(uint64_t config, GM_ADDR packed, GM_ADDR receive,
                       int queries) {
  util_set_ffts_config(config);
  const int pe = aclshmem_my_pe(), block = GetBlockIdx(),
            heads = TileHeads(queries, 8), elements = heads * kWidth;
  const int tiles = queries * kHeads / heads,
            value_bytes = queries * kHeads * kWidth * 2,
            peer_bytes = PeerBytes(queries, heads);
  TPipe pipe;
  TBuf<QuePosition::VECCALC> vb, sb;
  pipe.InitBuffer(vb, kPeers * elements * 2);
  pipe.InitBuffer(sb, kPeers * 16 * 4);
  auto staging = vb.Get<bfloat16_t>();
  auto stats = sb.Get<float>();
  for (int tile = block; tile < tiles; tile += kBlocks) {
    for (int dst = 0; dst < kPeers; ++dst) {
      DataCopy(staging[dst * elements],
               Global(reinterpret_cast<__gm__ bfloat16_t *>(
                   packed + dst * peer_bytes))[tile * elements],
               elements);
      DataCopy(stats[dst * 16],
               Global(reinterpret_cast<__gm__ float *>(
                   packed + dst * peer_bytes + value_bytes))[tile * 16],
               16);
    }
    PipeBarrier<PIPE_ALL>();
    for (int dst = 0; dst < kPeers; ++dst) {
      auto dv = Global(reinterpret_cast<__gm__ bfloat16_t *>(
          aclshmem_ptr(receive + pe * peer_bytes + tile * elements * 2, dst)));
      auto ds = Global(reinterpret_cast<__gm__ float *>(aclshmem_ptr(
          receive + pe * peer_bytes + value_bytes + tile * 64, dst)));
      DataCopy(dv, staging[dst * elements], elements);
      DataCopy(ds, stats[dst * 16], 16);
    }
    PipeBarrier<PIPE_ALL>();
  }
  aclshmemx_sync_vec_all();
}

} // namespace
extern "C" int dcp_ab_init(int cap) {
  if (peer_count != 4)
    return -1;
  ab_slot = size_t(kPeers) * cap * kHeads * (kWidth * 2 + 64);
  ab_workspace = aclshmem_malloc(ab_slot * 2 + kEpochBytes);
  if (!ab_workspace)
    return -1;
  const int rc = aclrtMemset(static_cast<uint8_t *>(ab_workspace) + 2 * ab_slot,
                             kEpochBytes, 0, kEpochBytes);
  if (rc)
    return rc;
  aclshmem_barrier_all();
  return 0;
}
extern "C" void *dcp_ab_recv(int slot) {
  return static_cast<uint8_t *>(ab_workspace) + slot * ab_slot;
}
extern "C" void dcp_ab_pack(void *stream, uint8_t *in, uint8_t *m, uint8_t *s,
                            uint8_t *packed, int n) {
  dcp_ab_pack_kernel<<<kBlocks, nullptr, stream>>>(in, m, s, packed, n);
}
extern "C" void dcp_ab_exchange(void *stream, uint8_t *packed, int n,
                                int slot) {
  dcp_ab_exchange_kernel<<<kBlocks, nullptr, stream>>>(
      ffts, packed, static_cast<uint8_t *>(dcp_ab_recv(slot)), n);
}

namespace {
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
dcp_split_merge_kernel(uint64_t config, GM_ADDR out, GM_ADDR maxima,
                       GM_ADDR sums, GM_ADDR result, GM_ADDR ws, int queries,
                       int cap, int stage) {
  util_set_ffts_config(config);
  const int pe = aclshmem_my_pe(), block = GetBlockIdx();
  const int work = queries < cap ? queries : cap;
  const int heads = TileHeads(work, 8), elements = heads * kWidth;
  const uint64_t peer_elems = uint64_t(cap) * kHeads * kWidth;
  const uint64_t peer_stats = uint64_t(cap) * kHeads * 16;
  const uint64_t slot_bytes = kPeers * (peer_elems * 2 + peer_stats * 4);
  TPipe pipe;
  TBuf<QuePosition::VECCALC> eb, vb, fb, ab, sb, wb, mb, normb, stagingb,
      sendsb;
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
  auto epoch_gm = Global(
      reinterpret_cast<__gm__ uint32_t *>(ws + 2 * slot_bytes + block * 32));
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
    auto *stat_ptr =
        reinterpret_cast<__gm__ float *>(recv + kPeers * peer_elems);
    if (stage == 0) {
      for (int tile = block; tile < tiles; tile += kBlocks) {
        const int token = tile / (kHeads / heads),
                  head = tile % (kHeads / heads) * heads;
        for (int dst = 0; dst < kPeers; ++dst) {
          const uint64_t row =
              uint64_t(base + token) * kPeers * kHeads + dst * kHeads + head;
          DataCopy(staging[dst * elements], input[row * kWidth], elements);
          DataCopy(send_stats[dst * 16], mi[row & ~uint64_t(7)], 8);
          DataCopy(send_stats[dst * 16 + 8], si[row & ~uint64_t(7)], 8);
        }
        PipeBarrier<PIPE_ALL>();
        for (int dst = 0; dst < kPeers; ++dst) {
          auto dv = Global(reinterpret_cast<__gm__ bfloat16_t *>(
              aclshmem_ptr(recv + pe * peer_elems + tile * elements, dst)));
          auto ds = Global(reinterpret_cast<__gm__ float *>(
              aclshmem_ptr(stat_ptr + pe * peer_stats + tile * 16, dst)));
          DataCopy(dv, staging[dst * elements], elements);
          DataCopy(ds, send_stats[dst * 16], 16);
        }
        PipeBarrier<PIPE_ALL>();
      }
      aclshmemx_sync_vec_all();
    }
    if (stage == 1) {
      for (int tile = block; tile < tiles; tile += kBlocks) {
        const int head = tile % (kHeads / heads) * heads, first_stat = head & 7;
        for (int src = 0; src < kPeers; ++src) {
          DataCopy(stats[src * 16],
                   Global(stat_ptr)[src * peer_stats + tile * 16], 16);
          DataCopy(staging[src * elements],
                   Global(recv)[src * peer_elems + tile * elements], elements);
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
        Max(vm, vm, weights[16], 8);
        PipeBarrier<PIPE_V>();
        Max(vm, vm, weights[24], 8);
        PipeBarrier<PIPE_V>();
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
        Add(vn, vn, weights[16], 8);
        PipeBarrier<PIPE_V>();
        Add(vn, vn, weights[24], 8);
        PipeBarrier<PIPE_V>();
        for (int src = 0; src < kPeers; ++src) {
          Div(weights[src * 8], weights[src * 8], vn, 8);
        }
        PipeBarrier<PIPE_ALL>();

        Duplicate(accum, 0.0f, elements);
        PipeBarrier<PIPE_ALL>();
        for (int src = 0; src < kPeers; ++src) {
          Cast(cast_values, staging[src * elements], RoundMode::CAST_NONE,
               elements);
          PipeBarrier<PIPE_V>();
          for (int h = 0; h < heads; ++h)
            Muls(cast_values[h * kWidth], cast_values[h * kWidth],
                 weights.GetValue(src * 8 + first_stat + h), kWidth);
          PipeBarrier<PIPE_V>();
          Add(accum, accum, cast_values, elements);
          PipeBarrier<PIPE_ALL>();
        }
        Cast(values, accum, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_ALL>();
        DataCopy(output[(uint64_t(base) * kHeads + tile * heads) * kWidth],
                 values, elements);
        PipeBarrier<PIPE_ALL>();
      }
    }
    if (stage == 1)
      phase ^= 1U;
  }
  epoch.SetValue(0, phase);
  DataCopy(epoch_gm, epoch, 8);
  PipeBarrier<PIPE_ALL>();
}
} // namespace

extern "C" void dcp_split_merge_run(void *stream, uint8_t *in, uint8_t *m,
                                    uint8_t *s, uint8_t *out, int n,
                                    int stage) {
  dcp_split_merge_kernel<<<kBlocks, nullptr, stream>>>(
      ffts, in, m, s, out, static_cast<uint8_t *>(workspace) + q_bytes, n,
      capacity, stage);
}

namespace {
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
dcp_ab_exchange_auto_kernel(uint64_t config, GM_ADDR packed, GM_ADDR receive,
                            GM_ADDR phases, uint64_t slot_bytes, int queries) {
  util_set_ffts_config(config);
  const int pe = aclshmem_my_pe(), block = GetBlockIdx(),
            heads = TileHeads(queries, 8), elements = heads * kWidth;
  const int tiles = queries * kHeads / heads,
            value_bytes = queries * kHeads * kWidth * 2,
            peer_bytes = PeerBytes(queries, heads);
  TPipe pipe;
  TBuf<QuePosition::VECCALC> epochb;
  pipe.InitBuffer(epochb, 32);
  auto epoch = epochb.Get<uint32_t>();
  auto phase_gm =
      Global(reinterpret_cast<__gm__ uint32_t *>(phases + block * 32));
  TBuf<QuePosition::VECCALC> vb, sb;
  pipe.InitBuffer(vb, kPeers * elements * 2);
  pipe.InitBuffer(sb, kPeers * 16 * 4);
  auto staging = vb.Get<bfloat16_t>();
  auto stats = sb.Get<float>();
  DataCopy(epoch, phase_gm, 8);
  PipeBarrier<PIPE_ALL>();
  const uint32_t phase = epoch.GetValue(0);
  receive += phase * slot_bytes;
  for (int tile = block; tile < tiles; tile += kBlocks) {
    for (int dst = 0; dst < kPeers; ++dst) {
      DataCopy(staging[dst * elements],
               Global(reinterpret_cast<__gm__ bfloat16_t *>(
                   packed + dst * peer_bytes))[tile * elements],
               elements);
      DataCopy(stats[dst * 16],
               Global(reinterpret_cast<__gm__ float *>(
                   packed + dst * peer_bytes + value_bytes))[tile * 16],
               16);
    }
    PipeBarrier<PIPE_ALL>();
    for (int dst = 0; dst < kPeers; ++dst) {
      auto dv = Global(reinterpret_cast<__gm__ bfloat16_t *>(
          aclshmem_ptr(receive + pe * peer_bytes + tile * elements * 2, dst)));
      auto ds = Global(reinterpret_cast<__gm__ float *>(aclshmem_ptr(
          receive + pe * peer_bytes + value_bytes + tile * 64, dst)));
      DataCopy(dv, staging[dst * elements], elements);
      DataCopy(ds, stats[dst * 16], 16);
    }
    PipeBarrier<PIPE_ALL>();
  }
  aclshmemx_sync_vec_all();
}

[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
dcp_ab_merge_auto_kernel(GM_ADDR receive, GM_ADDR result, GM_ADDR phases,
                         uint64_t slot_bytes, int queries) {
  const int block = GetBlockIdx(), heads = TileHeads(queries, 8),
            elements = heads * kWidth;
  const int tiles = queries * kHeads / heads,
            value_bytes = queries * kHeads * kWidth * 2,
            peer_bytes = PeerBytes(queries, heads);
  TPipe pipe;
  TBuf<QuePosition::VECCALC> epochb;
  pipe.InitBuffer(epochb, 32);
  auto epoch = epochb.Get<uint32_t>();
  auto phase_gm =
      Global(reinterpret_cast<__gm__ uint32_t *>(phases + block * 32));
  TBuf<QuePosition::VECCALC> vb, fb, ab, sb, wb, mb, normb, stagingb;
  pipe.InitBuffer(vb, elements * 2);
  pipe.InitBuffer(fb, elements * 4);
  pipe.InitBuffer(ab, elements * 4);
  pipe.InitBuffer(sb, kPeers * 16 * 4);
  pipe.InitBuffer(wb, kPeers * 8 * 4);
  pipe.InitBuffer(mb, 32);
  pipe.InitBuffer(normb, 32);
  pipe.InitBuffer(stagingb, kPeers * elements * 2);
  auto values = vb.Get<bfloat16_t>();
  auto cast_values = fb.Get<float>();
  auto accum = ab.Get<float>();
  auto stats = sb.Get<float>();
  auto weights = wb.Get<float>();
  auto vm = mb.Get<float>();
  auto vn = normb.Get<float>();
  auto staging = stagingb.Get<bfloat16_t>();
  auto output = Global(reinterpret_cast<__gm__ bfloat16_t *>(result));
  DataCopy(epoch, phase_gm, 8);
  PipeBarrier<PIPE_ALL>();
  const uint32_t phase = epoch.GetValue(0);
  receive += phase * slot_bytes;
  for (int tile = block; tile < tiles; tile += kBlocks) {
    const int head = tile % (kHeads / heads) * heads, first_stat = head & 7;
    for (int src = 0; src < kPeers; ++src) {
      DataCopy(stats[src * 16],
               Global(reinterpret_cast<__gm__ float *>(
                   receive + src * peer_bytes + value_bytes))[tile * 16],
               16);
      DataCopy(staging[src * elements],
               Global(reinterpret_cast<__gm__ bfloat16_t *>(
                   receive + src * peer_bytes))[tile * elements],
               elements);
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
    Max(vm, vm, weights[16], 8);
    PipeBarrier<PIPE_V>();
    Max(vm, vm, weights[24], 8);
    PipeBarrier<PIPE_V>();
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
    Add(vn, vn, weights[16], 8);
    PipeBarrier<PIPE_V>();
    Add(vn, vn, weights[24], 8);
    PipeBarrier<PIPE_V>();
    for (int src = 0; src < kPeers; ++src) {
      Div(weights[src * 8], weights[src * 8], vn, 8);
    }
    PipeBarrier<PIPE_ALL>();

    Duplicate(accum, 0.0f, elements);
    PipeBarrier<PIPE_ALL>();
    for (int src = 0; src < kPeers; ++src) {
      Cast(cast_values, staging[src * elements], RoundMode::CAST_NONE,
           elements);
      PipeBarrier<PIPE_V>();
      for (int h = 0; h < heads; ++h)
        Muls(cast_values[h * kWidth], cast_values[h * kWidth],
             weights.GetValue(src * 8 + first_stat + h), kWidth);
      PipeBarrier<PIPE_V>();
      Add(accum, accum, cast_values, elements);
      PipeBarrier<PIPE_ALL>();
    }
    Cast(values, accum, RoundMode::CAST_RINT, elements);
    PipeBarrier<PIPE_ALL>();
    DataCopy(output[(tile * heads) * kWidth], values, elements);
    PipeBarrier<PIPE_ALL>();
  }

  epoch.SetValue(0, phase ^ 1U);
  DataCopy(phase_gm, epoch, 8);
  PipeBarrier<PIPE_ALL>();
}
} // namespace

extern "C" void dcp_ab_exchange_auto(void *stream, uint8_t *packed, int n) {
  auto *ws = static_cast<uint8_t *>(ab_workspace);
  dcp_ab_exchange_auto_kernel<<<kBlocks, nullptr, stream>>>(
      ffts, packed, ws, ws + 2 * ab_slot, ab_slot, n);
}
extern "C" void dcp_ab_merge_auto(void *stream, uint8_t *result, int n) {
  auto *ws = static_cast<uint8_t *>(ab_workspace);
  dcp_ab_merge_auto_kernel<<<kBlocks, nullptr, stream>>>(
      ws, result, ws + 2 * ab_slot, ab_slot, n);
}

// B and C launch exactly the same merge kernel, including phase read/write.
// B's HCCL receive buffer is a single Torch allocation (slot stride zero);
// C's symmetric receive storage uses the device-selected double-buffer slot.
extern "C" void dcp_ab_merge_hccl_common(void *stream, uint8_t *receive,
                                         uint8_t *result, int n) {
  auto *ws = static_cast<uint8_t *>(ab_workspace);
  dcp_ab_merge_auto_kernel<<<kBlocks, nullptr, stream>>>(
      receive, result, ws + 2 * ab_slot, 0, n);
}

// Compatibility exports for the isolated serving harness. Production Q/output
// kernels come from the included source, rather than copies in this benchmark.
extern "C" void dcp_ab_merge(void *stream, uint8_t *receive, uint8_t *result,
                             int n) {
  dcp_ab_merge_hccl_common(stream, receive, result, n);
}
extern "C" int dcp_dynamic_init(int rank, const char *address, int cap) {
  return sgl_dcp_shmem_init(rank, 4, address, cap);
}
extern "C" void dcp_dynamic_q_run(void *stream, uint8_t *n, uint8_t *p,
                                  uint8_t *no, uint8_t *po, int rows, int nt,
                                  int nh, int pt, int ph) {
  sgl_dcp_shmem_gather_q(stream, n, p, no, po, rows, nt, nh, pt, ph);
}
extern "C" void dcp_dynamic_merge_run(void *stream, uint8_t *in, uint8_t *m,
                                      uint8_t *s, uint8_t *out, int rows) {
  sgl_dcp_shmem_output_reduce(stream, in, m, s, out, rows);
}
extern "C" int dcp_dynamic_finalize() {
  if (ab_workspace) {
    aclshmem_free(ab_workspace);
    ab_workspace = nullptr;
  }
  return sgl_dcp_shmem_finalize();
}
