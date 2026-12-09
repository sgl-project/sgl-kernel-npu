"""Fused FP4 E2M1 + per-16 E4M3FN round-trip fake quantization for compressed KV.

Matches ``sglang.kernels.ops.quantization.fp4_fake_quant.fake_quant_compressed_kv``
bit-for-bit (IEEE round-to-nearest-even for both E4M3FN scale and FP4 E2M1 grid)
in a single Triton/AIV kernel launch (including paired K+V fusion).
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

__all__ = ["fake_quant_compressed_kv", "fake_quant_compressed_kv_pair"]


@lru_cache(maxsize=None)
def _vector_cores(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    cores = int(props.get("num_vectorcore") or 0)
    if cores <= 0:
        cores = int(props.get("num_aicore") or 0) * 2
    if cores <= 0:
        raise RuntimeError("Invalid NPU vector-core count")
    return cores


@triton.jit
def _round_to_even_nonneg(q):
    """Exact IEEE round-to-nearest-even for finite non-negative FP32 values."""
    q_floor = tl.floor(q)
    frac = q - q_floor
    is_odd = (q_floor.to(tl.int32) & 1) != 0
    return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), q_floor + 1.0, q_floor)


@triton.jit
def _round_fp32_to_e4m3fn_pos(raw_s):
    """Exact round-to-nearest-even to positive finite E4M3FN in [2**-9, 448.0]."""
    # Subnormal E4M3FN (< 2**-6 = 0.015625): grid step is 2**-9 = 1 / 512.
    s_sub = _round_to_even_nonneg(raw_s * 512.0) * (1.0 / 512.0)
    # Normal E4M3FN (>= 2**-6, <= 448.0): keep top 3 of 23 FP32 mantissa bits
    # with round-to-nearest-even (bits [19:0] rounded off).
    bits = raw_s.to(tl.int32, bitcast=True)
    round_inc = 0x7FFFF + ((bits >> 20) & 1)
    s_norm = ((bits + round_inc) & (-0x100000)).to(tl.float32, bitcast=True)
    return tl.where(raw_s < 0.015625, s_sub, s_norm)


@triton.jit
def _fp4_fake_quant_block16(v):
    """Apply per-16-element E4M3FN-scaled FP4 E2M1 round-trip to [B, 16] FP32."""
    amax = tl.max(tl.abs(v), axis=1)
    raw_s = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 0.001953125), 448.0)
    scale = _round_fp32_to_e4m3fn_pos(raw_s)[:, None]
    scaled = tl.minimum(tl.maximum(v / scale, -6.0), 6.0)
    mag = tl.abs(scaled)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    q_round = _round_to_even_nonneg(mag / step)
    sign = tl.where(scaled > 0.0, 1.0, tl.where(scaled < 0.0, -1.0, 0.0))
    return (q_round * step * sign) * scale


@triton.jit(do_not_specialize=["NUM_BLOCKS", "PROGRAMS"])
def _kv_fp4_fake_quant_single_kernel(
    X_ptr,
    Out_ptr,
    NUM_BLOCKS,
    PROGRAMS,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    b_offs = tl.arange(0, BLOCK_B)
    e_offs = tl.arange(0, 16)
    total_tiles = tl.cdiv(NUM_BLOCKS, BLOCK_B)
    for tile in range(pid, total_tiles, PROGRAMS):
        b_idx = tile * BLOCK_B + b_offs
        mask = (b_idx < NUM_BLOCKS)[:, None]
        ptrs = b_idx.to(tl.int64)[:, None] * 16 + e_offs[None, :]
        x = tl.load(X_ptr + ptrs, mask=mask, other=0.0)
        deq = _fp4_fake_quant_block16(x.to(tl.float32))
        tl.store(Out_ptr + ptrs, deq.to(x.dtype), mask=mask)


@triton.jit(do_not_specialize=["K_BLOCKS", "V_BLOCKS", "PROGRAMS"])
def _kv_fp4_fake_quant_pair_kernel(
    K_ptr,
    V_ptr,
    K_out_ptr,
    V_out_ptr,
    K_BLOCKS,
    V_BLOCKS,
    PROGRAMS,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    b_offs = tl.arange(0, BLOCK_B)
    e_offs = tl.arange(0, 16)
    k_tiles = tl.cdiv(K_BLOCKS, BLOCK_B)
    v_tiles = tl.cdiv(V_BLOCKS, BLOCK_B)
    total_tiles = k_tiles + v_tiles
    for tile in range(pid, total_tiles, PROGRAMS):
        if tile < k_tiles:
            b_idx = tile * BLOCK_B + b_offs
            mask = (b_idx < K_BLOCKS)[:, None]
            ptrs = b_idx.to(tl.int64)[:, None] * 16 + e_offs[None, :]
            x = tl.load(K_ptr + ptrs, mask=mask, other=0.0)
            deq = _fp4_fake_quant_block16(x.to(tl.float32))
            tl.store(K_out_ptr + ptrs, deq.to(x.dtype), mask=mask)
        else:
            v_tile = tile - k_tiles
            b_idx = v_tile * BLOCK_B + b_offs
            mask = (b_idx < V_BLOCKS)[:, None]
            ptrs = b_idx.to(tl.int64)[:, None] * 16 + e_offs[None, :]
            x = tl.load(V_ptr + ptrs, mask=mask, other=0.0)
            deq = _fp4_fake_quant_block16(x.to(tl.float32))
            tl.store(V_out_ptr + ptrs, deq.to(x.dtype), mask=mask)


def _validate_tensor(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.device.type != "npu":
        raise ValueError(f"{name} must be on an NPU device, got {x.device}")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"{name} must have dtype bfloat16, float16, or float32, got {x.dtype}"
        )
    if x.ndim < 1 or x.shape[-1] % 16 != 0:
        raise ValueError(
            f"{name} last dimension must be divisible by 16, got shape {tuple(x.shape)}"
        )
    return x if x.is_contiguous() else x.contiguous()


def _select_block_b(total_blocks: int, num_cores: int) -> int:
    # Keep small decode shapes well distributed while maximizing vector coalescing
    # for medium/large shapes (BLOCK_B=64 -> 1024 elements/tile).
    if total_blocks <= num_cores * 4:
        return 16
    if total_blocks <= num_cores * 16:
        return 32
    return 64


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    x_c = _validate_tensor(x, "x")
    out = torch.empty_like(x_c)
    num_blocks = x_c.numel() // 16
    if num_blocks == 0:
        return out
    cores = _vector_cores(x_c.device.index or 0)
    block_b = _select_block_b(num_blocks, cores)
    tiles = triton.cdiv(num_blocks, block_b)
    programs = min(tiles, cores)
    _kv_fp4_fake_quant_single_kernel[(programs,)](
        x_c,
        out,
        num_blocks,
        programs,
        BLOCK_B=block_b,
    )
    return out


def fake_quant_compressed_kv_pair(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    k_c = _validate_tensor(k, "k")
    v_c = _validate_tensor(v, "v")
    if k_c.device != v_c.device:
        raise ValueError(
            f"k and v must be on the same device: {k_c.device} vs {v_c.device}"
        )
    if k_c.dtype != v_c.dtype:
        raise ValueError(
            f"k and v must have the same dtype: {k_c.dtype} vs {v_c.dtype}"
        )
    k_out = torch.empty_like(k_c)
    v_out = torch.empty_like(v_c)
    k_blocks = k_c.numel() // 16
    v_blocks = v_c.numel() // 16
    if k_blocks == 0 and v_blocks == 0:
        return k_out, v_out
    cores = _vector_cores(k_c.device.index or 0)
    block_b = _select_block_b(k_blocks + v_blocks, cores)
    total_tiles = triton.cdiv(k_blocks, block_b) + triton.cdiv(v_blocks, block_b)
    programs = min(total_tiles, cores)
    _kv_fp4_fake_quant_pair_kernel[(programs,)](
        k_c,
        v_c,
        k_out,
        v_out,
        k_blocks,
        v_blocks,
        programs,
        BLOCK_B=block_b,
    )
    return k_out, v_out
