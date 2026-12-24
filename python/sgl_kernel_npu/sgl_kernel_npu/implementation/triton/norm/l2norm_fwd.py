# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)


@triton.jit
def l2norm_fwd_kernel(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    # tl.store(Rstd + i_t, rstd)
    # Normalize and apply linear transformation
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel_opt(
    x,
    y,
    eps,
    T,
    D,
    BT: tl.constexpr,
    BD: tl.constexpr,
    PAD_FEATURES: tl.constexpr,
):
    # Schedule whole tiles, with one owner for each output row.
    for sub_offset in range(tl.program_id(0) * BT, T, tl.num_programs(0) * BT):
        p_x = tl.make_block_ptr(x, (T, D), (D, 1), (sub_offset, 0), (BT, BD), (1, 0))
        # Pad missing feature lanes with zero before the row reduction.
        if PAD_FEATURES:
            b_x = tl.load(p_x, boundary_check=(0, 1), padding_option="zero")
        else:
            b_x = tl.load(p_x, boundary_check=(0, 1))
        b_x = b_x.to(tl.float32)
        b_var = tl.sum(b_x * b_x, axis=1)
        b_y = b_x * tl.rsqrt(b_var + eps)[:, None]
        p_y = tl.make_block_ptr(y, (T, D), (D, 1), (sub_offset, 0), (BT, BD), (1, 0))
        tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


def l2norm_fwd(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None
):
    x_shape_og = x.shape
    # Both kernels address rows as (D, 1). Keep contiguous inputs zero-copy.
    x = x.contiguous().view(-1, x.shape[-1])
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    T, D = x.shape[0], x.shape[-1]
    # rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()

    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))

    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if D <= 512:
        if T == 0:
            return y.view(x_shape_og)

        # Keep the tile no larger than the existing 109 x 128 configuration.
        # Wider padded feature dimensions otherwise overflow UB with the FP32
        # intermediates and multi-buffering used by the optimized kernel.
        bt = min(109, (109 * 128) // BD)
        num_core = get_device_properties()[1]
        grid = (min(num_core, triton.cdiv(T, bt)),)

        l2norm_fwd_kernel_opt[grid](
            x,
            y,
            eps,
            T=T,
            D=D,
            BD=BD,
            BT=bt,
            PAD_FEATURES=D < BD,
            num_warps=8,
            num_stages=3,
        )
    else:
        l2norm_fwd_kernel[(T,)](
            x,
            y,
            eps=eps,
            D=D,
            BD=BD,
            num_warps=8,
            num_stages=3,
        )

    return y.view(x_shape_og)
