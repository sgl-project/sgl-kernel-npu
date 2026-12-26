"""Public mHC pre-mix, Sinkhorn and optional fused input RMSNorm operator."""

import torch

from ...implementation.triton.hyper_conn.common import MAX_HC_MULT
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .hyper_conn_utils import require_contiguous, require_float, require_tensor

_OP_NAME = "hyper_conn.mhc_pre"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "triton")
def _triton_impl(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight,
    norm_eps,
    eps_outside_sqrt,
):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.hyper_conn.mhc_pre import (
            mhc_pre as triton_mhc_pre,
        )

        _triton_fn = triton_mhc_pre
    return _triton_fn(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        eps_outside_sqrt=eps_outside_sqrt,
    )


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight,
    norm_eps,
    eps_outside_sqrt,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_pre import mhc_pre as ref

        _torch_native_fn = ref
    return _torch_native_fn(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        eps_outside_sqrt=eps_outside_sqrt,
    )


def _validate_inputs(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight,
    norm_eps,
    eps_outside_sqrt,
):
    require_tensor("residual", residual)
    if residual.dim() != 3:
        raise ValueError(
            "residual must be a 3D Tensor of shape [T, hc_mult, hidden], "
            f"got shape {tuple(residual.shape)}."
        )
    if residual.dtype != torch.bfloat16:
        raise ValueError(
            f"residual must have dtype torch.bfloat16, got {residual.dtype}."
        )
    if residual.device.type != "npu":
        raise ValueError(
            f"residual must be an NPU tensor, got device {residual.device}."
        )
    require_contiguous("residual", residual)
    num_tokens, hc_mult, hidden = residual.shape
    if hc_mult < 1 or hc_mult > MAX_HC_MULT or hidden < 1:
        raise ValueError(
            "residual must have 1 <= hc_mult <= "
            f"{MAX_HC_MULT} and hidden >= 1, got shape {tuple(residual.shape)}."
        )
    m = hc_mult * (2 + hc_mult)

    require_tensor("fn", fn)
    if fn.dim() != 2:
        raise ValueError(
            "fn must be a 2D Tensor of shape [hc_mult * (2 + hc_mult), "
            f"hc_mult * hidden], got shape {tuple(fn.shape)}."
        )
    if fn.dtype != torch.float32:
        raise ValueError(f"fn must have dtype torch.float32, got {fn.dtype}.")
    if tuple(fn.shape) != (m, hc_mult * hidden):
        raise ValueError(
            f"fn must have shape ({m}, {hc_mult * hidden}), " f"got {tuple(fn.shape)}."
        )
    require_contiguous("fn", fn)

    require_tensor("hc_scale", hc_scale)
    if hc_scale.dtype != torch.float32:
        raise ValueError(
            f"hc_scale must have dtype torch.float32, got {hc_scale.dtype}."
        )
    if tuple(hc_scale.shape) != (3,):
        raise ValueError(f"hc_scale must have shape (3,), got {tuple(hc_scale.shape)}.")
    require_contiguous("hc_scale", hc_scale)

    require_tensor("hc_base", hc_base)
    if hc_base.dtype != torch.float32:
        raise ValueError(f"hc_base must have dtype torch.float32, got {hc_base.dtype}.")
    if tuple(hc_base.shape) != (m,):
        raise ValueError(f"hc_base must have shape ({m},), got {tuple(hc_base.shape)}.")
    require_contiguous("hc_base", hc_base)

    for name, tensor in (("fn", fn), ("hc_scale", hc_scale), ("hc_base", hc_base)):
        if tensor.device != residual.device:
            raise ValueError(f"{name} must be on the same device as residual.")

    rms_eps = require_float("rms_eps", rms_eps, positive=True)
    hc_pre_eps = require_float("hc_pre_eps", hc_pre_eps, nonnegative=True)
    hc_sinkhorn_eps = require_float(
        "hc_sinkhorn_eps", hc_sinkhorn_eps, nonnegative=True
    )
    hc_post_mult_value = require_float("hc_post_mult_value", hc_post_mult_value)

    if isinstance(sinkhorn_repeat, bool) or not isinstance(sinkhorn_repeat, int):
        raise TypeError("sinkhorn_repeat must be a positive integer.")
    if sinkhorn_repeat < 1:
        raise ValueError(
            f"sinkhorn_repeat must be a positive integer, got {sinkhorn_repeat}."
        )

    if not isinstance(eps_outside_sqrt, bool):
        raise TypeError("eps_outside_sqrt must be a bool.")

    if norm_weight is not None:
        require_tensor("norm_weight", norm_weight)
        if norm_weight.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                "norm_weight must have dtype torch.float32 or torch.bfloat16, "
                f"got {norm_weight.dtype}."
            )
        if tuple(norm_weight.shape) != (hidden,):
            raise ValueError(
                f"norm_weight must have shape ({hidden},), "
                f"got {tuple(norm_weight.shape)}."
            )
        require_contiguous("norm_weight", norm_weight)
        if norm_weight.device != residual.device:
            raise ValueError("norm_weight must be on the same device as residual.")
        if norm_eps is None:
            raise ValueError("norm_eps is required when norm_weight is provided.")
        norm_eps = require_float("norm_eps", norm_eps, positive=True)
    elif norm_eps is not None:
        norm_eps = require_float("norm_eps", norm_eps, positive=True)

    return (
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    )


@register_operator(_OP_NAME)
def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    eps_outside_sqrt: bool = False,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project mHC residual streams, Sinkhorn-normalize mixing, and mix streams.

    ``impl`` defaults to ``"auto"``, which selects ``triton``. All tensor
    metadata and scalars are validated before dispatch; inputs are not
    modified. ``T == 0`` returns empty tensors with matching shapes, dtypes,
    and device.

    Args:
        residual (torch.Tensor): Contiguous BF16 residual streams of shape
            [T, hc_mult, hidden] on an NPU, with 1 <= hc_mult <= 64 and
            hidden >= 1.
        fn (torch.Tensor): Contiguous FP32 projection matrix of shape
            [hc_mult * (2 + hc_mult), hc_mult * hidden] on the same device.
        hc_scale (torch.Tensor): Contiguous FP32 [3] scales for the pre, post,
            and comb projections on the same device.
        hc_base (torch.Tensor): Contiguous FP32 [hc_mult * (2 + hc_mult)]
            biases for the pre, post, and comb projections on the same
            device.
        rms_eps (float): Finite positive stability term for the projection
            RMS. With ``eps_outside_sqrt=True`` the flattened residual row is
            scaled by ``1 / (sqrt(mean_sq) + rms_eps)``; otherwise by
            ``rsqrt(mean_sq + rms_eps)``.
        hc_pre_eps (float): Finite non-negative offset added after the pre-gate
            sigmoid.
        hc_sinkhorn_eps (float): Finite non-negative stability term added after
            the comb softmax and to the Sinkhorn row/column denominators.
        hc_post_mult_value (float): Finite multiplier applied after the post
            sigmoid before storing ``post_mix``.
        sinkhorn_repeat (int): Positive integer number of Sinkhorn
            normalization rounds over the comb matrix.
        norm_weight (torch.Tensor | None): Optional contiguous FP32 or BF16
            [hidden] RMSNorm weight on the same device. When supplied, the
            BF16-rounded weighted stream sum is normalized by its BF16-rounded
            RMS using ``norm_eps`` and this weight.
        norm_eps (float | None): Finite positive RMS epsilon for the fused
            input RMSNorm. Required when ``norm_weight`` is supplied; validated
            if supplied without a weight.
        eps_outside_sqrt (bool): True places the RMS epsilon outside the
            square root (ERNIE 5.5 Flash); False uses ``rsqrt(mean_sq + eps)``
            (DeepSeek V4).
        impl (str): "auto", "triton", or "torch_native".

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Newly allocated
        contiguous tensors on the input device: ``post_mix`` of shape
        [T, hc_mult, 1] in FP32 (post-stream gate), ``comb_mix`` of shape
        [T, hc_mult, hc_mult] in FP32 (softmax plus Sinkhorn-normalized
        residual mixing matrix), and ``layer_input`` of shape [T, hidden] in
        BF16 (pre-weighted stream sum, optionally fused-RMSNormed). All
        arithmetic intermediates are FP32.
    """
    (
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    ) = _validate_inputs(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        eps_outside_sqrt,
    )
    return get_impl_by_name(_OP_NAME, impl)(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        eps_outside_sqrt,
    )
