"""Grouped Gemma RMSNorm using the existing normalization kernel."""

import math

import torch
import triton

from ..utils.triton_utils import get_device_properties
from .layer_norm_fwd import _layer_norm_fwd_1pass_kernel_npu


def grouped_gemma_rmsnorm(x, weight, group_size, eps):
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected finite positive epsilon")

    rows, hidden = x.shape
    out = torch.empty_like(x)
    if rows == 0:
        return out
    groups = hidden // group_size
    rstd = torch.empty(groups * rows, dtype=torch.float32, device=x.device)

    # Width 2560 pads to 4096. Four rows exceed arch22 UB; two rows fit.
    block_m = 2
    block_n = triton.next_power_of_2(group_size)
    _, num_vectorcore = get_device_properties()
    grid = (min(triton.cdiv(rows, block_m), num_vectorcore), groups)
    _layer_norm_fwd_1pass_kernel_npu[grid](
        x,
        out,
        weight,
        None,  # no bias
        None,  # no gate
        None,  # RMSNorm does not produce means
        rstd,
        x.stride(0),
        out.stride(0),
        0,
        rows,
        group_size,
        eps,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NORM_BEFORE_GATE=True,
        IS_RMS_NORM=True,
        RETURN_STATS=True,
        GEMMA_WEIGHT=True,
    )
    return out
