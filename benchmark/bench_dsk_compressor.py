"""BSH, ratio two, aligned start and full lengths, with projection and cache writes."""

import statistics

import torch
import torch_npu
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention import dsk_compressor


def run(batch, length, stream):
    def bf(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    x = bf(batch, length, 5120)
    weights = bf(1024, 5120) * 0.01
    gamma = bf(512)
    cache = torch.zeros(batch, 8, 1024, device="npu")
    blocks = torch.arange(batch, dtype=torch.int32, device="npu")
    starts = torch.full_like(blocks, 8192 if length <= 8 else 0)
    repeats = 32 if length <= 8 else 4

    def split():
        rows = torch.mm(x.flatten(0, 1), weights.T, out_dtype=torch.float32)
        rows = rows.view(batch, length, 1024)
        if length == 1:
            cache[:, 0].copy_(rows[:, 0])
            return torch.zeros((batch, 1, 512), device="npu", dtype=torch.bfloat16)
        if length <= 8:
            cache[:, :length].copy_(rows)
        else:
            cache.copy_(rows[:, -8:])
        kv, gate = rows.view(batch, length // 2, 2, 1024).chunk(2, -1)
        pooled = (kv * gate.softmax(2)).sum(2).bfloat16()
        return torch_npu.npu_rms_norm(pooled, gamma, epsilon=1e-6)[0]

    def fused():
        return dsk_compressor(x, weights, cache, blocks, starts, gamma)

    graphs, results = [], []
    for fn in [split, fused]:
        cache.zero_()
        graph, out = capture(fn, stream, repeats)
        graphs.append(graph)
        results.append((out.cpu(), cache.cpu()))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0.02, atol=0.004)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    samples = [[], []]
    for i in range(17):
        for j in (i % 2, 1 - i % 2):
            us = measure(graphs[j], repeats)
            if i >= 2:
                samples[j].append(us)
    base, cce = map(statistics.median, samples)
    tf = 2 * batch * length * 5120 * 1024 / (cce * 1e6)
    print(f"{batch},{length},{base:.3f},{cce:.3f},{base/cce:.3f},{tf:.3f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(439)
    print("B,S,split_us,gemm_cce_us,speedup,projection_TF_s", flush=True)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for b, s in ((1, 1), (1, 6), (1, 8), (4, 8), (1, 8192)):
            run(b, s, stream)
