"""Fused ReLU-squared activation on Ascend vector cores."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties

_ELEM_BLOCK_SIZE = 2048


@triton.jit
def _relu2_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE

    for offset in tl.range(block_start, n_elements, num_programs * BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        value = tl.where(x < 0.0, 0.0, x)
        tl.store(out_ptr + idx, (value * value).to(x_ptr.dtype.element_ty), mask=mask)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """Apply ReLU-squared after normalizing the input to contiguous storage.

    The 2048-element grid-stride tiling follows the other Triton activation
    kernels; one launch covers the whole tensor across the vector cores.
    """
    n = x.numel()
    if n == 0:
        return torch.empty_like(x)

    x = x.contiguous()
    out = torch.empty_like(x)
    _, num_vectorcore = get_device_properties()
    num_blocks = min(triton.cdiv(n, _ELEM_BLOCK_SIZE), num_vectorcore)
    num_blocks = max(num_blocks, 1)

    _relu2_kernel[(num_blocks,)](
        x,
        out,
        n,
        BLOCK_SIZE=_ELEM_BLOCK_SIZE,
    )
    return out
