# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate the independent Ascend 950 packed cache writer against FP32 and optionally split CANN."""

import argparse

import sgl_kernel_npu  # noqa: F401  # Register the bundled NPU extension.
import torch
from sgl_kernel_npu.operators.attention import packed_kv_rmsnorm_rope_cache
import torch_npu


FILL = -73.0
OP = packed_kv_rmsnorm_rope_cache


def case(batch, seq, page, output, *, broadcast=False, guards=False, compare=False):
    count = batch * seq
    pages = (count + page - 1) // page + 2
    limit = pages * page
    rng = torch.Generator().manual_seed(17 + count)
    fixed = [page - 1, page, 0, limit - 1]
    other = [i for i in torch.randperm(limit, generator=rng).tolist() if i not in fixed]
    slots = torch.tensor((fixed + other)[:count], dtype=torch.int64)
    if guards:
        slots[-2:] = torch.tensor([-1, limit])
    valid = (slots >= 0) & (slots < limit)

    def rand(*shape):
        return torch.randn(shape, generator=rng).bfloat16()

    kv = rand(batch, 1, seq, 576)
    gamma = (1 + 0.1 * rand(512)).bfloat16()
    # Different cos/sin halves detect accidental reuse of the first channel.
    angles = rand(batch, 1, 1 if broadcast else seq, 64).float()
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    epsilon = 2e-4 if broadcast else 1e-5
    x, kr = kv.float().split((512, 64), dim=-1)
    latent = (x / torch.sqrt(x.square().mean(-1, keepdim=True) + epsilon) * gamma.float()).bfloat16()
    even, odd = kr[..., ::2], kr[..., 1::2]
    rope = torch.cat(
        (even * cos[..., :32].float() - odd * sin[..., :32].float(),
         odd * cos[..., 32:].float() + even * sin[..., 32:].float()),
        dim=-1,
    ).bfloat16()
    expected = torch.full((limit, 576), FILL, dtype=torch.bfloat16)
    expected[slots[valid]] = torch.cat((latent, rope), dim=-1).reshape(-1, 576)[valid]

    # Allocate an extra page on both sides to catch negative and overflow slot writes.
    all_pages = torch.full((pages + 2, page, 1, 576), FILL, dtype=torch.bfloat16, device="npu")
    cache = all_pages[1:-1]
    inputs = [t.npu() for t in (kv, gamma, cos, sin, slots)]
    returned, k_rope, c_kv = OP(*inputs, cache, epsilon=epsilon, is_output_kv=output)
    assert returned.data_ptr() == cache.data_ptr() and returned.shape == cache.shape
    host = all_pages.cpu()
    assert (host[[0, -1]] == FILL).all(), "out-of-bounds cache write"
    actual = host[1:-1].reshape(limit, 576)
    unused = torch.ones(limit, dtype=torch.bool)
    unused[slots[valid]] = False
    assert (actual[unused] == FILL).all(), "unselected slot was changed"
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.008)
    if output:
        for dense, ref, written in ((k_rope, rope, actual[:, 512:]), (c_kv, latent, actual[:, :512])):
            cpu = dense.cpu()
            torch.testing.assert_close(cpu, ref, atol=0.002, rtol=0.008)
            torch.testing.assert_close(cpu.reshape(count, -1)[valid], written[slots[valid]], atol=0, rtol=0)
    else:
        assert k_rope.numel() == c_kv.numel() == 0

    if compare and not guards:
        def split_cache(d):
            return torch.full((pages, page, 1, d), FILL, dtype=torch.bfloat16, device="npu")

        kr_cache, kv_cache = split_cache(64), split_cache(512)
        _, _, r, v = torch_npu.npu_kv_rmsnorm_rope_cache(
            *inputs, kr_cache, kv_cache, cache_mode="PA_BNSD", epsilon=epsilon, is_output_kv=output
        )
        split = torch.cat((kv_cache.cpu(), kr_cache.cpu()), -1).reshape(limit, 576)
        assert torch.equal(actual.view(torch.uint8), split.view(torch.uint8)), "cache differs from CANN split"
        if output:
            for a, b in ((k_rope, r), (c_kv, v)):
                assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8)), "dense output differs"
    print(f"PASS B={batch} S={seq} page={page} output={output} broadcast={broadcast} guards={guards}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--compare-split", action="store_true", help="Also check original CANN split results bitwise")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without python -O")
    torch.npu.set_device(args.device)
    torch.set_num_threads(2)
    if "950" not in torch.npu.get_device_name():
        parser.error("Requires Ascend 950")
    batches = [1, 129] if args.quick else [1, 4, 31, 32, 33, 55, 56, 57, 127, 128, 129, 512, 4097]
    shapes = [(n, 1, 128) for n in batches]
    if not args.quick:
        shapes += [(3, 43, 16), (5, 7, 64), (1, 513, 256)]
    with torch.inference_mode():
        for output in (True, False):
            for shape in shapes:
                case(*shape, output, compare=args.compare_split)
            case(3, 131, 128, output, broadcast=True, compare=args.compare_split)
            case(257, 1, 128, output, guards=True)
