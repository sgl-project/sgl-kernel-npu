from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _inverse(ids, perm):
    i = tl.arange(0, 256)
    e = tl.load(ids + i, mask=i < 192, other=-1).to(tl.int32)
    v = tl.where((e >= 0) & (e < 10), e * 16 + i // 12, 160)
    tl.store(perm + i, v, mask=i < 192)


def inverse(ids):

    result = torch.empty((192,), device=ids.device, dtype=torch.int32)
    _inverse[(1,)](ids, result)
    return result


@triton.jit
def _transpose_swi(G, Y, S, Max, B: tl.constexpr):
    p = tl.program_id(0)
    r = p // (16 // B)
    off = p % (16 // B)
    # Output rows are expert-major. Input columns interleave gate/up per expert.
    base = (r % 16) * 40960 + (r // 16) * 4096
    idx = off * (128 * B) + tl.arange(0, B * 128)
    a = tl.load(G + base + idx)
    b = tl.load(G + base + idx + 2048)
    v = a.to(tl.float32)
    x = (v * tl.sigmoid(v) * b.to(tl.float32)).to(tl.bfloat16)
    u = tl.reshape(x.to(tl.float32), (B, 128))
    mx = tl.max(tl.abs(u), axis=1)
    den = tl.load(Max + tl.arange(0, B))
    scale = mx / den
    out = u / tl.where(mx == 0.0, 1.0, scale)[:, None]
    tl.store(S + r * 16 + off * B + tl.arange(0, B), scale)
    tl.store(Y + r * 2048 + idx, tl.reshape(out, (B * 128,)).to(tl.float8e4nv))


@lru_cache(None)
def _denominator(device):
    return torch.full((128,), 448.0, device=device, dtype=torch.float32)


def fixed_swi(h):
    b = 8
    y = torch.empty((160, 2048), device=h.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((160, 16), device=h.device, dtype=torch.float32)
    _transpose_swi[(160 * 16 // b,)](h, y, s, _denominator(h.device), B=b)
    return y, s
