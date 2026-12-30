#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check the standalone BF16 decode against FP32 math on shuffled pages."""
import argparse
from typing import NamedTuple

import sgl_kernel_npu  # Register the bundled operators before importing TorchNPU.
import torch
from sgl_kernel_npu.operators.attention import packed_mla_decode
import torch.nn.functional as F


PAGE = 128
LATENT = 512
ROPE = 64
SCALE = 192 ** -0.5
CASES = {
    "one_head": (1, [1, 63, 65, 127, 128, 129]),
    "odd_heads": (17, [17, 255, 512]),
    "long_one": (16, [4097]),
    "head_tail": (65, [129, 255]),
    "multi_tile": (128, [1024]),
    "kv128": (16, [128]),
    "kv512": (16, [512]),
    # Exercise direct MTE2 copies with and without Flash Decode.
    "kv2048": (16, [2048]),
    "fd_boundary": (16, [2048] * 13),
    "batch16": (16, [4096] * 16),
    "long_fd": (16, [8320] * 8),
    "mixed_tail": (16, [256, 511]),
    "short_tail": (16, [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127]),
    "lookahead_tail": (16, [129, 143, 161, 191, 193, 225, 241, 255]),
    "long_fd_tail": (16, [8193, 8209, 8225, 8241, 8257, 8273, 8289, 8305]),
    "tail": (32, [129]),
    "batch": (64, [17, 255, 385]),
}


class Inputs(NamedTuple):
    q: torch.Tensor
    qr: torch.Tensor
    k: torch.Tensor
    kr: torch.Tensor
    table: torch.Tensor
    lengths: list


def make_inputs(name):
    heads, lengths = CASES[name]
    gen = torch.Generator().manual_seed(20261222)
    batch = len(lengths)
    width = (max(lengths) + PAGE - 1) // PAGE
    # Descending odd IDs leave holes between pages. Reading the cache in
    # physical order or assuming an identity block table yields a different result.
    pages = 2 * batch * width
    table = torch.arange(pages - 1, 0, -2, dtype=torch.int32).view(batch, width)

    def rand(*shape):
        return torch.randn(shape, generator=gen).to(torch.bfloat16)

    return Inputs(
        rand(batch, 1, heads, LATENT),
        rand(batch, 1, heads, ROPE),
        rand(pages, PAGE, LATENT),
        rand(pages, PAGE, ROPE),
        table,
        lengths,
    )


def golden(x):
    """FP32 CPU reference using separate NoPE and RoPE dot products."""
    rows = []
    for b, length in enumerate(x.lengths):
        ids = x.table[b, :(length + PAGE - 1) // PAGE].long()
        latent = x.k.index_select(0, ids).flatten(0, 1)[:length].float()
        rope = x.kr.index_select(0, ids).flatten(0, 1)[:length].float()
        score = x.q[b, 0].float() @ latent.T + x.qr[b, 0].float() @ rope.T
        rows.append(torch.softmax(score * SCALE, dim=-1) @ latent)
    return torch.stack(rows).unsqueeze(1)


def check_cpu(x, expected):
    # Independent token addressing and a single packed QK product via CPU SDPA.
    cache = torch.cat((x.k, x.kr), dim=-1)
    query = torch.cat((x.q, x.qr), dim=-1).float()
    for b, length in enumerate(x.lengths):
        pos = torch.arange(length)
        keys = cache[x.table[b, pos // PAGE].long(), pos % PAGE].float()
        out = F.scaled_dot_product_attention(
            query[b, 0], keys, keys[:, :LATENT], scale=SCALE
        )
        torch.testing.assert_close(expected[b, 0], out, atol=1e-5, rtol=1e-5)


def run_case(name, device, layouts):
    x = make_inputs(name)
    expected = golden(x)
    check_cpu(x, expected)
    cache = torch.cat((x.k, x.kr), -1).to(device)
    q, qr, table = (t.to(device) for t in (x.q, x.qr, x.table))
    for layout in layouts:
        view = {"3d": cache, "bnsd": cache.unsqueeze(1), "bsnd": cache.unsqueeze(2)}[layout]
        output = packed_mla_decode(q, qr, view, table, x.lengths, SCALE)
        assert output.shape == q.shape and output.dtype == q.dtype
        actual = output.cpu().float()
        err = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        print(f"PASS {name} {layout} max_abs={err:.6g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--case", nargs="+", choices=CASES)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(2)
    cases = args.case or (["kv128", "mixed_tail", "long_one", "short_tail"] if args.quick else CASES)
    for case in cases:
        run_case(case, f"npu:{args.device}", ["bsnd"] if args.quick else ["3d", "bnsd", "bsnd"])
