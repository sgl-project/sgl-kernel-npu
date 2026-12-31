# SPDX-License-Identifier: Apache-2.0

"""Validation for contiguous NPU buffers with signed 32-bit indexing."""

import torch

# RoPE and RMSNorm stage complete rows in unified buffer.
_MAX_ROW_WIDTH = 1024
# Source and destination offsets in the Triton kernels are signed int32.
INDEX_LIMIT = 1 << 31


def check_tensor(name, tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous {dtype} with shape {tuple(shape)} on {device}"
        )


def check_disjoint(outputs, *inputs, allow_inplace=False):
    """Check validated contiguous buffers on one device, including slice offsets."""
    # Read-only inputs can alias each other. Each output must be disjoint
    # from the inputs and all preceding outputs, even across different dtypes.
    regions = [(t.data_ptr(), t.nbytes) for t in inputs]
    if allow_inplace and regions[0] == (outputs[0].data_ptr(), outputs[0].nbytes):
        # The residual represents x in all subsequent overlap checks.
        regions = regions[1:]
    for out in outputs:
        start = out.data_ptr()
        size = out.nbytes
        end = start + size
        for base, length in regions:
            if start < base + length and base < end:
                raise ValueError("output buffers must not overlap inputs or each other")
        regions.append((start, size))


def check_input(x, *, ndim=2, dtype=torch.bfloat16):
    if (
        x.device.type != "npu"
        or x.dtype != dtype
        or x.ndim != ndim
        or not x.is_contiguous()
    ):
        raise ValueError(f"expected a contiguous {ndim}D {dtype} tensor on NPU")
    if not 0 < x.numel() < INDEX_LIMIT:
        raise ValueError("expected a nonempty tensor with fewer than 2**31 elements")


def check_row_width(width):
    if width > _MAX_ROW_WIDTH or width & (width - 1):
        raise ValueError(f"row width must be a power of two up to {_MAX_ROW_WIDTH}")
