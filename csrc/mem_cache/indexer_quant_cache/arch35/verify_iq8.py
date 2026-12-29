# SPDX-License-Identifier: Apache-2.0
"""Byte-exact comparison of full pages against sgl_kernel_npu IndexerQuantCache."""
import argparse
import json
from pathlib import Path

import torch
from sgl_kernel_npu.operators.mem_cache import indexer_quant_cache

from .bench_iq8 import D, PAGE, packed_views
from .. import quant_cache_fp8_


def cases():
    for n in (1, 7, 8, 9, 16, 55, 64, 112, 127, 128, 129, 255, 384, 441, 448, 449,
              512, 1024, 2048, 4095, 4096, 4097, 8192, 16385, 17921, 32768):
        yield 'pages', n
    for n in (128, 257, 512, 4096, 8192, 32769, 65537):
        yield 'mixed', n
    for kind in ('stride', 'shuffled', 'offset3', 'hole', 'empty', 'reverse', 'special'):
        for n in (17, 512, 4097):
            yield kind, n


def check(kind, n, stream):
    pages = (n + 127) // 128 * 2 + 4
    slots = torch.arange(n, dtype=torch.int32)
    if kind == 'stride':
        slots = slots * 2
    elif kind == 'shuffled':
        slots = torch.randperm(pages * PAGE, dtype=torch.int32)[:n]
    elif kind == 'offset3':
        slots += 3
    elif kind == 'reverse':
        slots = slots.flip(0)
    elif kind == 'hole':
        slots[5::13] = -1
    elif kind == 'empty':
        slots.fill_(-1)
    elif kind == 'mixed':
        for r in range(8, n - 7, 24):
            slots[r:r + 8] = slots[r:r + 8].flip(0)
        slots[23::48] = -1
    elif kind == 'pages':
        ids = torch.randperm(pages, dtype=torch.int32)[:(n + 127) // 128]
        slots = (ids[:, None] * 128 + torch.arange(128, dtype=torch.int32)).flatten()[:n]
    data = torch.randn(n, D, dtype=torch.bfloat16)
    if kind == 'special':
        data[0] = 0
        data[1] = -0.0
        data[2, :3] = torch.tensor([float('nan'), float('inf'), -float('inf')])
        data[3].fill_(torch.finfo(torch.bfloat16).max)
        data[4].fill_(torch.finfo(torch.bfloat16).tiny)
        data[5] = torch.arange(-64, 64)
        data[6] = float('nan')
        data[7] = float('inf')
    x, loc = data.npu(), slots.npu()
    initial = torch.randint(256, (pages, PAGE * (D + 4)), dtype=torch.uint8)
    reference = initial.npu()
    k, s = packed_views(reference)
    indexer_quant_cache(k, s, x, loc, quant_mode='fp8', round_scale=False)
    expected = reference.cpu()
    used = torch.zeros(pages * PAGE, dtype=torch.bool)
    used[slots[slots >= 0].long()] = True
    used = used.view(pages, PAGE)
    assert torch.equal(initial[:, :16384].reshape(pages, PAGE, D)[~used],
                       expected[:, :16384].reshape(pages, PAGE, D)[~used])
    assert torch.equal(initial[:, 16384:].reshape(pages, PAGE, 4)[~used],
                       expected[:, 16384:].reshape(pages, PAGE, 4)[~used])
    runs = {}
    for policy in range(3):
        cache = initial.npu()
        quant_cache_fp8_(cache, x, loc, policy=policy)
        runs[f'P{policy}'] = cache.cpu()
        if n in (17, 128, 512, 4096, 4097, 8192, 16385, 17921, 32768):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                quant_cache_fp8_(cache, x, loc, policy=policy)
            # Reset every page after capture. A no-op replay cannot pass for live rows.
            cache.copy_(initial)
            graph.replay()
            runs[f'G{policy}'] = cache.cpu()
            stream.synchronize()
            del graph
    results = {}
    for name, buf in runs.items():
        diff = buf != expected
        results[name] = [int(diff[:, :16384].sum()), int(diff[:, 16384:].sum())]
    return dict(layout=kind, tokens=n, valid=int(used.sum()), diff_bytes_k_scale=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('correctness.jsonl'))
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    stream = torch.npu.Stream()
    bad = 0
    with torch.no_grad(), torch.npu.stream(stream), args.out.open('x') as report:
        for shape, n in cases():
            result = check(shape, n, stream)
            print(json.dumps(result), file=report, flush=True)
            if any(sum(pair) for pair in result['diff_bytes_k_scale'].values()):
                print('DIFF', result, flush=True)
                bad += 1
    print('Mismatched cases:', bad, flush=True)
    if bad:
        raise SystemExit(1)
