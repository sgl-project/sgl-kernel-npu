# SPDX-License-Identifier: Apache-2.0
"""Compare the existing split and packed operators with three packed write policies."""
import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import indexer_quant_cache, scatter_nd_update_

from iq8 import quant_cache_fp8_

PAGE = 128
D = 128


def packed_views(cache):
    keys = cache[:, :PAGE * D].view(torch.float8_e4m3fn).view(-1, PAGE, 1, D)
    scales = cache[:, PAGE * D:].view(torch.float32).view(-1, PAGE, 1, 1)
    return keys, scales


def measure(funcs, stream, rounds, inner=12, replays=18):
    graphs = {}
    for name, fn in funcs.items():
        for _ in range(4):
            fn()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(inner):
                fn()
        for _ in range(5):
            graph.replay()
        stream.synchronize()
        graphs[name] = graph
    samples = {name: [] for name in funcs}
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    end.record()
    stream.synchronize()
    keys = list(funcs)
    for r in range(rounds):
        if r % len(keys) == 0:
            random.shuffle(keys)
        keys = keys[1:] + keys[:1]
        for name in keys:
            graph = graphs[name]
            graph.replay()
            graph.replay()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / (inner * replays))
    return samples


def case(n, layout, stream, rounds):
    pages = 769
    if layout == 'scattered':
        slots = torch.randperm((pages - 1) * PAGE, dtype=torch.int32)[:n] + PAGE
    else:
        ids = torch.randperm(pages - 1, dtype=torch.int32)[:(n + PAGE - 1) // PAGE] + 1
        slots = (ids[:, None] * PAGE + torch.arange(PAGE, dtype=torch.int32)).flatten()[:n]
    slots = slots.npu()
    x = torch.randn(n, D, device='npu', dtype=torch.bfloat16)
    cache = torch.zeros(pages, PAGE * (D + 4), device='npu', dtype=torch.uint8)
    k, s = packed_views(cache)
    split_k = torch.zeros((pages * PAGE, 1, D), device='npu', dtype=k.dtype)
    split_s = torch.zeros((pages * PAGE, 1), device='npu', dtype=s.dtype)

    def separate():
        q, scale = torch_npu.npu_dynamic_quant(x, dst_type=k.dtype)
        scatter_nd_update_(split_s, slots.view(-1, 1), scale.view(-1, 1))
        scatter_nd_update_(split_k, slots.view(-1, 1), q.view(-1, 1, D))

    def fused():
        indexer_quant_cache(k, s, x, slots, quant_mode='fp8', round_scale=False)

    ops = {'A': separate, 'D': fused}
    for policy in range(3):
        ops['P' + str(policy)] = lambda p=policy: quant_cache_fp8_(cache, x, slots, policy=p)
    samples = measure(ops, stream, rounds)
    med = {name: statistics.median(values) for name, values in samples.items()}
    print(n, layout, {k: round(v, 3) for k, v in med.items()}, flush=True)
    return dict(tokens=n, layout=layout, samples_us=samples, median_us=med)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rounds', type=int, default=15)
    parser.add_argument('--out', type=Path, default=Path('timings.jsonl'))
    args = parser.parse_args()
    torch.npu.set_device(0)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    stream = torch.npu.Stream()
    with torch.no_grad(), torch.npu.stream(stream), args.out.open('x') as out:
        for n in (1, 16, 64, 128, 512, 1024, 2048, 4096, 8192, 16384):
            record = case(n, 'scattered' if n < 128 else 'paged', stream, args.rounds)
            print(json.dumps(dict(seed=args.seed, **record)), file=out, flush=True)
        print(json.dumps(dict(seed=args.seed, **case(4096, 'scattered', stream, args.rounds))), file=out)
    print('DONE')
