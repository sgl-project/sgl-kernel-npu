# SPDX-License-Identifier: Apache-2.0
"""Run in an A3 environment after building the direct-launch shared library."""
import torch
import torch_npu

from .. import indexer_quant_cache_packed_


@torch.no_grad()
def main():
    torch.npu.set_device(0)
    op = torch.ops.npu.sgl_indexer_quant_cache_packed
    print(op.default._schema)
    gen = torch.Generator().manual_seed(1229)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for n in [0, 1, 31, 32, 33, 64, 127, 128, 256, 512, 639, 640, 641, 1281, 5121]:
            # A 3-row offset crosses page boundaries. Preserve unwritten bytes.
            pages = (n + 130) // 128 + 2
            x = torch.randn((n, 128), generator=gen, dtype=torch.bfloat16).npu()
            if n:
                key, scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
                key = key.cpu().view(torch.uint8)
                scale = scale.half().cpu().flatten()
            base = torch.randint(0, 256, (pages, 16640), generator=gen, dtype=torch.uint8)
            for random in [False, True]:
                slots = (torch.randperm(pages * 128, generator=gen)[:n]
                         if random else torch.arange(n) + 3)
                if random and n >= 2:
                    slots[0], slots[-1] = -1, pages * 128
                expected = base.clone()
                if n:
                    valid = (slots >= 0) & (slots < pages * 128)
                    p, t = slots[valid] // 128, slots[valid] % 128
                    expected[:, :16384].view(pages, 128, 128)[p, t] = key[valid]
                    expected[:, 16384:].view(torch.float16)[p, t] = scale[valid]
                ids = slots.int().npu()
                for kwargs in ({}, {"prefer_grouped": False}, {"prefer_grouped": True}):
                    cache = base.npu()
                    indexer_quant_cache_packed_(x, ids, cache, **kwargs)
                    assert torch.equal(cache.cpu(), expected), (n, random, kwargs)
                    if n == 128:
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph, stream=stream):
                            op(x, ids, cache, **kwargs)
                        cache.copy_(base)
                        graph.replay()
                        assert torch.equal(cache.cpu(), expected), ("graph", random, kwargs)
    print("Passed 90 eager and 6 ACLGraph checks.")


if __name__ == "__main__":
    main()
