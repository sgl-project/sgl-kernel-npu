"""Row-wise sigmoid gating on Ascend vector cores."""

import torch
import triton
import triton.language as tl

from ...utils.device_utils import device_index_of, get_npu_core_counts
from ..utils.triton_utils import get_device_properties


@triton.jit
def _fused_sigmoid_mul_broadcast_kernel(
    out_ptr,
    gate_ptr,
    x_ptr,
    num_rows,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    for row in tl.range(pid, num_rows, num_programs):
        g = tl.load(gate_ptr + row).to(tl.float32)
        g = tl.sigmoid(g)

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < hidden_dim
        x = tl.load(x_ptr + row * hidden_dim + offs, mask=mask).to(tl.float32)
        out = x * g
        tl.store(
            out_ptr + row * hidden_dim + offs,
            out.to(x_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_sigmoid_mul_broadcast(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute x * sigmoid(gate) where gate broadcasts over the last dim.

    Args:
        x: 2-D tensor of shape (N, D).
        gate: tensor of shape (N,) or (N, 1).

    Returns:
        A tensor with the same shape as x.
    """
    bs, hidden_dim = x.shape

    x = x.contiguous()
    gate = gate.contiguous()
    # Allocate after contiguous() so a transposed/strided x still yields a
    # contiguous output matching the kernel's row-major writes.
    out = torch.empty_like(x)

    BLOCK_SIZE = triton.next_power_of_2(hidden_dim)
    _, num_vectorcore = get_device_properties()
    n_rows = min(bs, num_vectorcore)

    _fused_sigmoid_mul_broadcast_kernel[(n_rows,)](
        out,
        gate,
        x,
        bs,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


_MAX_SINGLE_PASS_GATE_DIM = 4096


@triton.jit(do_not_specialize=["num_rows"])
def _fused_gate_sigmoid_mul_add_kernel(
    h_ptr,
    w_ptr,
    s_ptr,
    r_ptr,
    num_rows,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < hidden_dim
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    for row in tl.range(pid, num_rows, num_programs):
        base = row.to(tl.int64) * hidden_dim + offs
        h = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(tl.sum(h * w, axis=0))
        s = tl.load(s_ptr + base, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + base, mask=mask, other=0.0).to(tl.float32)
        tl.store(r_ptr + base, (r + s * g).to(r_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["num_rows"])
def _fused_gate_sigmoid_mul_add_tiled_kernel(
    h_ptr,
    w_ptr,
    s_ptr,
    r_ptr,
    num_rows,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)

    for row in tl.range(pid, num_rows, num_programs):
        row_base = row.to(tl.int64) * hidden_dim
        acc = tl.full((), 0.0, tl.float32)
        for c0 in range(0, hidden_dim, BLOCK_SIZE):
            cols = c0 + offs
            mask = cols < hidden_dim
            h = tl.load(h_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(h * w, axis=0)
        g = tl.sigmoid(acc)
        for c0 in range(0, hidden_dim, BLOCK_SIZE):
            cols = c0 + offs
            mask = cols < hidden_dim
            s = tl.load(s_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                r_ptr + row_base + cols,
                (r + s * g).to(r_ptr.dtype.element_ty),
                mask=mask,
            )


def fused_gate_sigmoid_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> None:
    """In-place final_hidden_states += shared_output * sigmoid(hidden_states @ gate_weight)."""
    if hidden_states.device.type != "npu":
        raise ValueError(
            f"hidden_states must be on an NPU device, got {hidden_states.device}"
        )
    if (
        gate_weight.device != hidden_states.device
        or shared_output.device != hidden_states.device
        or final_hidden_states.device != hidden_states.device
    ):
        raise ValueError("All input tensors must be on the same NPU device")
    if hidden_states.ndim != 2:
        raise ValueError(
            f"hidden_states must be 2D [M, D], got shape {tuple(hidden_states.shape)}"
        )
    if (
        shared_output.shape != hidden_states.shape
        or final_hidden_states.shape != hidden_states.shape
    ):
        raise ValueError(
            "shared_output and final_hidden_states must match hidden_states shape"
        )
    allowed_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    for name, tensor in (
        ("hidden_states", hidden_states),
        ("gate_weight", gate_weight),
        ("shared_output", shared_output),
        ("final_hidden_states", final_hidden_states),
    ):
        if tensor.dtype not in allowed_dtypes:
            raise ValueError(f"Unsupported {name} dtype {tensor.dtype}")
    num_rows, hidden_dim = hidden_states.shape
    if gate_weight.numel() != hidden_dim:
        raise ValueError(
            f"gate_weight must have {hidden_dim} elements, got {gate_weight.numel()}"
        )
    if num_rows == 0 or hidden_dim == 0:
        return
    h = hidden_states.contiguous()
    w = gate_weight.reshape(hidden_dim).contiguous()
    s = shared_output.contiguous()
    r = (
        final_hidden_states
        if final_hidden_states.is_contiguous()
        else final_hidden_states.contiguous()
    )

    _, num_vectorcore = get_npu_core_counts(device_index_of(hidden_states))
    grid = (min(num_rows, num_vectorcore),)
    if hidden_dim <= _MAX_SINGLE_PASS_GATE_DIM:
        block = max(16, triton.next_power_of_2(hidden_dim))
        _fused_gate_sigmoid_mul_add_kernel[grid](
            h, w, s, r, num_rows, hidden_dim=hidden_dim, BLOCK_SIZE=block
        )
    else:
        _fused_gate_sigmoid_mul_add_tiled_kernel[grid](
            h,
            w,
            s,
            r,
            num_rows,
            hidden_dim=hidden_dim,
            BLOCK_SIZE=_MAX_SINGLE_PASS_GATE_DIM,
        )
    if r is not final_hidden_states:
        final_hidden_states.copy_(r)
