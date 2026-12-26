"""Public fused_hc_head operator with explicit implementation selection."""

import torch

from ...implementation.triton.hyper_conn.common import MAX_HC_MULT
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .hyper_conn_utils import require_contiguous, require_float, require_tensor

_OP_NAME = "hyper_conn.fused_hc_head"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "triton")
def _triton_impl(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.hyper_conn.fused_hc_head import fused_hc_head

        _triton_fn = fused_hc_head
    return _triton_fn(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.fused_hc_head import (
            fused_hc_head,
        )

        _torch_native_fn = fused_hc_head
    return _torch_native_fn(
        x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt
    )


def _validate_inputs(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt):
    require_tensor("x", x)
    if x.dim() != 3:
        raise ValueError(
            "x must be a 3D Tensor of shape [T, M, D], " f"got shape {tuple(x.shape)}."
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"x must have dtype torch.bfloat16 or torch.float16, got {x.dtype}."
        )
    if x.device.type != "npu":
        raise ValueError(f"x must be an NPU tensor, got device {x.device}.")
    require_contiguous("x", x)

    num_tokens, hc_mult, hidden = x.shape
    if hc_mult < 1 or hc_mult > MAX_HC_MULT or hidden < 1:
        raise ValueError(
            "x must have 1 <= M <= "
            f"{MAX_HC_MULT} and D >= 1, got shape {tuple(x.shape)}."
        )

    require_tensor("hc_fn", hc_fn)
    if hc_fn.dtype != torch.float32:
        raise ValueError(f"hc_fn must have dtype torch.float32, got {hc_fn.dtype}.")
    if hc_fn.dim() != 2:
        raise ValueError(
            "hc_fn must be 2D with shape [M, M * D], "
            f"got shape {tuple(hc_fn.shape)}."
        )
    if tuple(hc_fn.shape) != (hc_mult, hc_mult * hidden):
        raise ValueError(
            "hc_fn must have shape [M, M * D] = "
            f"({hc_mult}, {hc_mult * hidden}), got {tuple(hc_fn.shape)}."
        )
    require_contiguous("hc_fn", hc_fn)

    require_tensor("hc_scale", hc_scale)
    if hc_scale.dtype != torch.float32:
        raise ValueError(
            f"hc_scale must have dtype torch.float32, got {hc_scale.dtype}."
        )
    if tuple(hc_scale.shape) != (1,):
        raise ValueError(f"hc_scale must have shape (1,), got {tuple(hc_scale.shape)}.")
    require_contiguous("hc_scale", hc_scale)

    require_tensor("hc_base", hc_base)
    if hc_base.dtype != torch.float32:
        raise ValueError(f"hc_base must have dtype torch.float32, got {hc_base.dtype}.")
    if tuple(hc_base.shape) != (hc_mult,):
        raise ValueError(
            f"hc_base must have shape ({hc_mult},), got {tuple(hc_base.shape)}."
        )
    require_contiguous("hc_base", hc_base)

    for name, value in (
        ("hc_fn", hc_fn),
        ("hc_scale", hc_scale),
        ("hc_base", hc_base),
    ):
        if value.device != x.device:
            raise ValueError(f"{name} must be on the same device as x.")

    norm_eps = require_float("norm_eps", norm_eps, positive=True)
    hc_eps = require_float("hc_eps", hc_eps, nonnegative=True)
    if not isinstance(eps_outside_sqrt, bool):
        raise TypeError("eps_outside_sqrt must be a bool.")
    return norm_eps, hc_eps


@register_operator(_OP_NAME)
def fused_hc_head(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    eps_outside_sqrt: bool = False,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Fuse RMS statistics, HC projection, sigmoid gate, and stream reduction.

    ``impl`` defaults to ``"auto"``, which selects ``triton``. Inputs are
    validated before dispatch and are not modified; ``T == 0`` returns an
    empty ``[0, D]`` tensor.

    Args:
        x (torch.Tensor): Contiguous BF16 or FP16 residual streams of shape
            [T, M, D] on an NPU, with 1 <= M <= 64 and D >= 1.
        hc_fn (torch.Tensor): Contiguous FP32 projection matrix of shape
            [M, M * D] on the same device.
        hc_scale (torch.Tensor): Contiguous FP32 tensor of shape [1] (shared
            gate scale) on the same device.
        hc_base (torch.Tensor): Contiguous FP32 [M] per-stream gate bias on
            the same device.
        norm_eps (float): Finite positive RMS stability term. With
            ``eps_outside_sqrt=True`` the flattened [T, M * D] row uses
            ``1 / (sqrt(mean_sq) + norm_eps)``; otherwise
            ``rsqrt(mean_sq + norm_eps)``.
        hc_eps (float): Finite non-negative offset added after the sigmoid
            gate.
        eps_outside_sqrt (bool): True places the RMS epsilon outside the
            square root (ERNIE 5.5 Flash); False puts it inside
            (DeepSeek V4).
        impl (str): "auto", "triton", or "torch_native".

    Returns:
        torch.Tensor: Newly allocated contiguous [T, D] tensor in ``x.dtype``
        on ``x.device``. Projection, RMS statistics, gates, and the weighted
        stream reduction are computed in FP32 over the original ``x`` values.
    """
    norm_eps, hc_eps = _validate_inputs(
        x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt
    )
    return get_impl_by_name(_OP_NAME, impl)(
        x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt
    )
