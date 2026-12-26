#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare native MXFP8 MLA Prolog projections and BF16 cache to TorchNPU split storage."""
import argparse

import sgl_kernel_npu  # Register the bundled operators before importing TorchNPU.
import torch
from sgl_kernel_npu.operators.attention import packed_mla_prolog
import torch_npu


BF16 = torch.bfloat16
PAGE, HEADS, LATENT, ROTARY = 128, 16, 512, 64
FILL = -37.0


def _cache(pages, dim, padded, page):
    storage = torch.full((pages, page + int(padded), 1, dim), FILL, dtype=BF16, device="npu")
    return storage[:, :page]


def make_inputs(tokens, *, padded=False, negative=False, page=PAGE, deepseek=False):
    """Generate the GLM-5.3 and optional DeepSeek projection shapes."""
    hidden, rank, dim = (7168, 1536, 128) if deepseek else (6144, 2048, 192)
    rng = torch.Generator(device="cpu").manual_seed(42)

    def random(*dims, scale=1.0):
        x = torch.randn(dims, generator=rng, device="cpu")
        return x.mul_(scale).to(BF16).npu()

    def fp8(*dims):
        return torch.randn(dims, generator=rng, device="cpu").to(torch.float8_e4m3fn).npu()

    def nz(k, n):
        weight = fp8(k, n)
        return torch_npu.npu_format_cast(weight, 29)

    def mx_scale(n, k, exponent):
        raw = torch.full((n, k // 32), 127 + exponent, dtype=torch.uint8, device="cpu")
        return raw.view(torch.float8_e8m0fnu).npu()

    pages = (tokens + page - 1) // page + 2
    edges = [page - 1, page, 0, pages * page - 1]
    other = [i for i in range(pages * page) if i not in edges]
    slots = (edges + list(reversed(other[::2])) + other[1::2])[:tokens]
    if negative:
        # The kernel skips negative scatter indices but still computes query.
        slots[-1] = -1
    positions = 17 + 3 * torch.arange(tokens, dtype=torch.float32)
    phase = positions[:, None] * (10000.0 ** (-torch.arange(0, ROTARY, 2) / ROTARY))
    phase = phase.repeat(1, 2)
    inputs = dict(
        token_x=fp8(tokens, hidden),
        weight_dq=nz(hidden, rank),
        weight_uq_qr=nz(rank, HEADS * (dim + ROTARY)),
        weight_uk=random(HEADS, dim, LATENT, scale=dim**-0.5),
        weight_dkv_kr=nz(hidden, LATENT + ROTARY),
        rmsnorm_gamma_cq=1 + random(rank, scale=0.05),
        rmsnorm_gamma_ckv=1 + random(LATENT, scale=0.05),
        rope_sin=phase.sin().to(BF16).npu(),
        rope_cos=phase.cos().to(BF16).npu(),
        kv_cache=_cache(pages, LATENT, padded, page),
        kr_cache=_cache(pages, ROTARY, padded, page),
        cache_index=torch.tensor(slots, dtype=torch.int64, device="npu"),
        cache_mode="PA_BSND",
        query_norm_flag=True,
        weight_quant_mode=3,
        kv_cache_quant_mode=0,
        query_quant_mode=0,
        ckvkr_repo_mode=0,
        quant_scale_repo_mode=0,
        dequant_scale_x=mx_scale(tokens, hidden, 0),
        dequant_scale_w_dq=mx_scale(rank, hidden, -6),
        dequant_scale_w_uq_qr=mx_scale(HEADS * (dim + ROTARY), rank, -5),
        dequant_scale_w_dkv_kr=mx_scale(LATENT + ROTARY, hidden, -6),
    )
    return inputs


def check_case(tokens, *, padded=False, negative=False, deepseek=False, batch=None):
    split = make_inputs(tokens, padded=padded, negative=negative, deepseek=deepseek)
    if batch:
        for k in ("token_x", "rope_sin", "rope_cos", "cache_index"):
            split[k] = split[k].unflatten(0, (batch, tokens // batch))
    expected = torch_npu.npu_mla_prolog_v3(**split)
    pages = len(split["kv_cache"])
    cache = _cache(pages, LATENT + ROTARY, padded, PAGE)
    shared = {k: t for k, t in split.items() if isinstance(t, torch.Tensor) and k not in ("kv_cache", "kr_cache")}
    outputs = packed_mla_prolog(**shared, kv_cache=cache)
    ref = [expected[i] for i in (0, 1, 3, 4)]
    ref.append(torch.cat((split["kv_cache"].cpu(), split["kr_cache"].cpu()), dim=-1))
    for label, a, b in zip(("query", "rope", "norm", "norm_scale", "cache"), ref, (*outputs, cache)):
        assert a.dtype == b.dtype and a.shape == b.shape, (label, a.shape, b.shape, a.dtype, b.dtype)
        av = a.cpu().contiguous().view(torch.uint8)
        bv = b.cpu().contiguous().view(torch.uint8)
        if not torch.equal(av, bv):
            raise AssertionError(f"{label} differs from split: {int((av != bv).sum())} bytes")
    if padded:
        full = cache.as_strided((pages, PAGE + 1, 1, 576), cache.stride())
        assert torch.all(full[:, PAGE].cpu() == FILL), "page padding overwritten"
    print(f"PASS tokens={tokens} padded={padded} negative={negative} deepseek={deepseek} batch={batch}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--deepseek", action="store_true")
    parser.add_argument("--tokens", nargs="+", type=int)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(2)
    counts = args.tokens or ([1, 32] if args.quick else [1, 2, 16, 31, 32, 33, 64, 127, 128, 129, 257, 512])
    for tokens in counts:
        check_case(tokens, deepseek=args.deepseek)
    if not args.quick and not args.tokens:
        check_case(33, negative=True, padded=True, deepseek=args.deepseek)
        check_case(129, batch=3, deepseek=args.deepseek)
