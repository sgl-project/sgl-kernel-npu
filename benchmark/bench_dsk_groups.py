"""Compare compressor tile schedules under identical graph inputs and caches."""

import csv
import statistics
import sys

import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention import dsk_compressor  # noqa: F401


def bench(batch, length, start, stream, writer):
    x = torch.randn(batch * length, 5120, device="npu", dtype=torch.bfloat16)
    w = torch.randn(1024, 5120, device="npu", dtype=torch.bfloat16) * 0.01
    gamma = torch.randn(512, device="npu", dtype=torch.bfloat16)
    ids = torch.arange(batch, dtype=torch.int32, device="npu")
    starts = torch.full_like(ids, start)
    initial = torch.randn(batch, 8, 1024, device="npu")
    cache = initial.clone()
    repeats = 32 if length <= 8 else 4

    def project():
        return torch.mm(x, w.T, out_dtype=torch.float32).view(batch, length, 1024)

    rows = project()
    for full in (False, True):
        snapshots, graphs = [], []
        for ns in (torch.ops.dsk_base, torch.ops.cce):
            def step():
                return ns.dsk_compressor(project() if full else rows, cache, ids, starts,
                                         gamma, 2, 1e-6)

            cache.copy_(initial)
            snapshots.append((step().cpu(), cache.cpu()))
            cache.copy_(initial)
            graphs.append(capture(step, stream, repeats))
            cache.copy_(initial)
            graphs[-1][0].replay()
            snapshots.append((graphs[-1][1].cpu(), cache.cpu()))
        for i in range(2):
            for a, b in zip(snapshots[i], snapshots[i + 2]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        samples = [[], []]
        for i in range(17):
            for j in (i % 2, 1 - i % 2):
                cache.copy_(initial)
                us = measure(graphs[j][0], repeats)
                if i >= 2:
                    samples[j].append(us)
        old, new = map(statistics.median, samples)
        row = (batch, length, start, "gemm+cce" if full else "cce")
        for i, pair in enumerate(zip(*samples)):
            writer.writerow((*row, i, *pair))
        print(*row, f"{old:.3f}", f"{new:.3f}", f"{old/new:.3f}", sep=",", flush=True)


if __name__ == "__main__":
    torch.manual_seed(439)
    torch.ops.load_library(sys.argv[1])
    print("B,S,start,stage,base_us,new_us,speedup", flush=True)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream), open(sys.argv[2], "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("B,S,start,stage,round,base_us,new_us".split(","))
        for b, s, pos in ((1, 1, 8192), (1, 6, 8192), (1, 8, 8192), (4, 8, 8192),
                          (4, 8, 7), (32, 8, 8192), (1, 8192, 0)):
            bench(b, s, pos, stream, writer)
