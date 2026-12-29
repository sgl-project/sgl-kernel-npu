"""Graph replay comparison for DeepSeek four-stream post mixing."""

import statistics

import torch
import torch_npu
from bench_kda_verify import measure
from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4


def capture(fn, stream, repeats):
    for _ in range(3):
        fn()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        for _ in range(repeats):
            result = fn()
    result.fill_(float("nan"))
    graph.replay()
    stream.synchronize()
    return graph, result


def bench(tokens, hidden, stream, repeats=32):
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="npu")
    res = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device="npu")
    post = 2 * torch.randn(tokens, 4, device="npu").sigmoid()
    comb = torch.randn(tokens, 4, 4, device="npu").softmax(-1)
    native, ref = capture(lambda: torch_npu.npu_mhc_post(res, comb, x, post), stream, repeats)
    cce, out = capture(
        lambda: mhc_post_dpskv4(x, res, post, comb, impl="cce"), stream, repeats
    )
    torch.testing.assert_close(out.cpu(), ref.cpu(), atol=1e-3, rtol=8e-3)
    samples = [[], []]
    for i in range(17):
        for j in [i % 2, 1 - i % 2]:
            us = measure((native, cce)[j], repeats)
            if i >= 2:
                samples[j].append(us)
    base, fused = map(statistics.median, samples)
    print(f"{tokens},{hidden},{base:.3f},{fused:.3f},{base/fused:.3f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(20261229)
    print("T,H,npu_mhc_post_us,cce_us,speedup")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for hidden in (4096, 7168):
            for tokens in (1, 4, 16, 64, 128):
                bench(tokens, hidden, stream)
