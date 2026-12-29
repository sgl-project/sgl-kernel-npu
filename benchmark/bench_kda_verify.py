"""Compare warmed NPU graph replays of KDA verify on identical inputs."""

import argparse
import statistics

import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention.kda import kda_target_verify


def inputs(batch, heads, steps, raw, transposed):
    tokens = batch * steps
    shape = (tokens, heads, 128)
    packed = torch.randn(tokens, 3, heads, 128, device="npu", dtype=torch.bfloat16)
    q, k, v = (x.unsqueeze(0) for x in packed.unbind(1))
    a = torch.randn(*shape, device="npu")
    b = torch.randn(tokens, heads, device="npu")
    pool = torch.randn(batch, heads, 128, 128, device="npu") * 0.02
    ids = torch.arange(batch, dtype=torch.int32, device="npu")
    return dict(
        A_log=torch.randn(heads, device="npu") * 0.1 - 1,
        dt_bias=torch.randn(heads, 128, device="npu") * 0.1,
        q=q,
        k=k,
        v=v,
        a=a if raw else -5 * a.sigmoid(),
        b=b if raw else b.sigmoid(),
        initial_state_source=pool.transpose(-1, -2) if transposed else pool,
        initial_state_indices=ids,
        intermediate_states_buffer=torch.empty(batch, steps, heads, 128, 128, device="npu"),
        intermediate_state_indices=ids,
        cache_steps=steps,
        gates_are_preactivated=not raw,
    )


def capture(impl, kw, stream, repeats):
    for _ in range(3):
        kda_target_verify(**kw, impl=impl)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        for _ in range(repeats):
            result = kda_target_verify(**kw, impl=impl)
    kw["intermediate_states_buffer"].fill_(float("nan"))
    result.fill_(float("nan"))
    graph.replay()
    stream.synchronize()
    return graph, result, kw["intermediate_states_buffer"].clone()


def measure(graph, repeats):
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    begin.record()
    graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / repeats


def bench(batch, heads, steps, args, stream):
    kw = inputs(batch, heads, steps, args.raw, not args.vk)
    runs = [capture(impl, kw, stream, args.repeats) for impl in ("triton", "cce")]
    for i, tol in [(1, 5e-3), (2, 1e-5)]:
        torch.testing.assert_close(runs[0][i].cpu(), runs[1][i].cpu(), atol=tol, rtol=tol)
    samples = [[], []]
    for i in range(args.rounds + 2):
        for j in [i % 2, 1 - i % 2]:
            us = measure(runs[j][0], args.repeats)
            if i >= 2:
                samples[j].append(us)
    base, cce = map(statistics.median, samples)
    print(f"{batch},{heads},{steps},{base:.3f},{cce:.3f},{base/cce:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="use raw gates")
    parser.add_argument("--vk", action="store_true", help="use contiguous VK pool")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    torch.manual_seed(20261229)
    print("B,H,S,triton_us,cce_us,speedup")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for case in [(1, 16, 4), (2, 16, 4), (4, 16, 4), (8, 12, 4), (1, 12, 8), (8, 12, 8)]:
            bench(*case, args, stream)
