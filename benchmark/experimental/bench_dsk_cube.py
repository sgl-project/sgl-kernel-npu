"""Compare experimental 950DT Cube-to-UB prefill with MM + CCE. B1, start 0."""

import csv
import ctypes
import statistics
import sys

import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention import dsk_compressor


def bench(length, launch, stream, writer):
    x = torch.randn(1, length, 5120, dtype=torch.bfloat16, device="npu")
    w = torch.randn(1024, 5120, dtype=torch.bfloat16, device="npu") * 0.01
    if "--packed" in sys.argv:
        w_cube = w.view(1024, 40, 128).transpose(0, 1).contiguous()
    else:
        w_cube = w
    gamma = torch.randn(512, dtype=torch.bfloat16, device="npu")
    zero = torch.zeros(1, dtype=torch.int32, device="npu")
    cache = torch.zeros(1, 8, 1024, dtype=torch.float32, device="npu")
    y = torch.empty(1, length // 2, 512, dtype=torch.bfloat16, device="npu")

    def split():
        return dsk_compressor(x, w, cache, zero, zero, gamma)

    def fused():
        status = launch(x.data_ptr(), w_cube.data_ptr(), gamma.data_ptr(), cache.data_ptr(),
                        y.data_ptr(), length, stream.npu_stream)
        if status:
            raise RuntimeError(f"launch failed {status}")
        return y

    out = split().cpu()
    expected = cache.cpu()
    cache.fill_(float("nan"))
    actual = fused().cpu()
    dy = (actual.float() - out.float()).abs().max().item()
    dc = (cache.cpu() - expected).abs().max().item()
    torch.testing.assert_close(cache.cpu(), expected, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(actual, out, rtol=0.02, atol=0.004)
    graphs, samples = [], [[], []]
    for fn in (split, fused):
        graph, result = capture(fn, stream, 4)
        cache.fill_(float("nan"))
        result.fill_(float("nan"))
        graph.replay()
        stream.synchronize()
        torch.testing.assert_close(result.cpu(), out, rtol=0.02, atol=0.004)
        torch.testing.assert_close(cache.cpu(), expected, rtol=1e-4, atol=2e-5)
        graphs.append(graph)
    for i in range(17):
        for j in (i % 2, 1 - i % 2):
            us = measure(graphs[j], 4)
            if i >= 2:
                samples[j].append(us)
    for i, pair in enumerate(zip(*samples)):
        writer.writerow((length, i, *pair))
    base, mix = map(statistics.median, samples)
    print(length, dy, dc, f"{base:.3f}", f"{mix:.3f}", f"{base/mix:.3f}",
          f"{2*length*5120*1024/(mix*1e6):.3f}", sep=",", flush=True)


if __name__ == "__main__":
    torch.manual_seed(624)
    stream = torch.npu.Stream()
    launch = ctypes.CDLL(sys.argv[1]).launch_prefill
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    print("S,max_output_abs,max_cache_abs,mm_cce_us,mix_us,speedup,projection_TF_s", flush=True)
    with torch.npu.stream(stream), open(sys.argv[2], "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["S", "round", "mm_cce_us", "mix_us"])
        for length in (64, 2048, 8192):
            bench(length, launch, stream, writer)
