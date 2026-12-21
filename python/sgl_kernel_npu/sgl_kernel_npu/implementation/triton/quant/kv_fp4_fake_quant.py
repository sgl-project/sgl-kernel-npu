"""Fused per-16 compressed KV round trip for Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scale(peak):
    raw = tl.minimum(448.0, tl.maximum(peak * (1.0 / 6.0), 0.001953125))
    # Three fraction bits. Below the first normal exponent (-6)
    # the spacing stays at 2**-9. No device FP8 conversion is required.
    exponent = raw.to(tl.int32, bitcast=True) & 0x7F800000
    spacing = tl.maximum(exponent.to(tl.float32, bitcast=True), 0.015625) * 0.125
    units = raw / spacing
    lower = tl.floor(units)
    fraction = units - lower
    odd = (lower.to(tl.int32) & 1) != 0
    up = (fraction > 0.5) | ((fraction == 0.5) & odd)
    return tl.where(up, lower + 1.0, lower) * spacing


@triton.jit
def _e2m1(a, s):
    # Compare in input units. Each midpoint goes to the even code,
    # including 1.75 -> 2 and 5 -> 4 when the scale is one.
    low = tl.where(a <= 0.25 * s, 0.0, 0.5)
    mid = tl.where(a <= 1.25 * s, 1.0, 1.5)
    high = tl.where(a <= 2.5 * s, 2.0, 3.0)
    top = tl.where(a <= 5.0 * s, 4.0, 6.0)
    small = tl.where(a < 0.75 * s, low, mid)
    large = tl.where(a < 3.5 * s, high, top)
    return tl.where(a < 1.75 * s, small, large)


@triton.jit
def _round_trip(src, dst, tile, count, BLOCK: tl.constexpr):
    groups = tile * BLOCK + tl.arange(0, BLOCK)
    offsets = groups[:, None].to(tl.int64) * 16 + tl.arange(0, 16)[None, :]
    valid = groups[:, None] < count
    x = tl.load(src + offsets, mask=valid, other=0.0).to(tl.float32)
    a = tl.abs(x)
    s = _scale(tl.max(a, axis=1))[:, None]
    q = _e2m1(a, s)
    tl.store(dst + offsets, tl.where(x < 0, -q, q) * s, mask=valid)


@triton.jit
def _kernel(k, v, ko, vo, nk, nv, BLOCK: tl.constexpr, PAIR: tl.constexpr):
    pid = tl.program_id(0)
    if PAIR:
        split = tl.cdiv(nk, BLOCK)
        if pid < split:
            _round_trip(k, ko, pid, nk, BLOCK)
        else:
            _round_trip(v, vo, pid - split, nv, BLOCK)
    else:
        _round_trip(k, ko, pid, nk, BLOCK)


def launch(k, v=None):
    if k.device.type != "npu":
        raise ValueError("Triton compressed KV quantization requires NPU input")
    pair = v is not None
    k = k.contiguous()
    v = v.contiguous() if pair else k
    ko = torch.empty_like(k)
    vo = torch.empty_like(v) if pair else ko
    nk = k.numel() // 16
    nv = v.numel() // 16 if pair else 0
    block = 64
    tiles = triton.cdiv(nk, block) + triton.cdiv(nv, block)
    if tiles:
        with torch.npu.device(k.device):
            _kernel[(tiles,)](k, v, ko, vo, nk, nv, BLOCK=block, PAIR=pair)
    return (ko, vo) if pair else ko
