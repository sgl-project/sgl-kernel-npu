"""Public multi_router_topk operator with registered implementations.

ERNIE 5.5 Flash scores the same routed experts with several routers: the
per-router sigmoid probabilities add, the correction bias only steers expert
selection, and the selected original scores are optionally renormalized and
scaled per expert. The complete contract, constraints, and backend notes live
in ``docs/api/en/operators/moe/multi_router_topk.md`` (Chinese counterpart under
``docs/api/zh``).
"""

import torch

from ...implementation.triton.moe.multi_router_topk_config import (
    MAX_EXPERTS_BY_UB_BUDGET,
)
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("moe.multi_router_topk", "auto")
@register_impl("moe.multi_router_topk", "triton")
def _triton_impl(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    renormalize,
    *,
    num_routers,
):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.moe.multi_router_topk import (
            multi_router_topk as _impl,
        )

        _triton_fn = _impl
    return _triton_fn(
        logits,
        correction_bias,
        per_expert_scale,
        topk,
        renormalize,
        num_routers=num_routers,
    )


@register_impl("moe.multi_router_topk", "torch_native")
def _torch_native_impl(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    renormalize,
    *,
    num_routers,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.moe.multi_router_topk import (
            multi_router_topk as _impl,
        )

        _torch_native_fn = _impl
    return _torch_native_fn(
        logits,
        correction_bias,
        per_expert_scale,
        topk,
        renormalize,
        num_routers=num_routers,
    )


def _validate_arguments(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    renormalize,
    num_routers,
):
    """Check the public contract before either backend runs."""
    if not isinstance(topk, int) or isinstance(topk, bool):
        raise TypeError(f"topk must be an int, got {type(topk).__name__}")
    if not isinstance(renormalize, bool):
        raise TypeError(f"renormalize must be a bool, got {type(renormalize).__name__}")
    if not isinstance(num_routers, int) or isinstance(num_routers, bool):
        raise TypeError(f"num_routers must be an int, got {type(num_routers).__name__}")
    if num_routers < 1:
        raise ValueError(f"num_routers must be positive, got {num_routers}")

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.dim() != 2:
        raise ValueError(
            "logits must be 2-D [tokens, num_routers * experts], "
            f"got {tuple(logits.shape)}"
        )
    if logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"logits must be torch.float32 or torch.bfloat16, got {logits.dtype}"
        )
    if logits.device.type != "npu":
        raise ValueError(f"logits must be on an NPU, got {logits.device}")
    if logits.stride(1) != 1:
        raise ValueError(
            f"logits must have unit inner stride, got stride {logits.stride()}"
        )

    width = logits.shape[1]
    if width % num_routers:
        raise ValueError(
            f"logits width {width} is not divisible by num_routers {num_routers}"
        )
    num_experts = width // num_routers
    if num_experts < 1:
        raise ValueError("logits must expose at least one expert per router")
    if num_experts > MAX_EXPERTS_BY_UB_BUDGET:
        raise ValueError(
            f"num_experts must be <= {MAX_EXPERTS_BY_UB_BUDGET} to fit the on-chip "
            f"expert tiles, got {num_experts}"
        )
    if not 1 <= topk <= num_experts:
        raise ValueError(f"topk must be in [1, {num_experts}], got {topk}")

    for name, tensor in (
        ("correction_bias", correction_bias),
        ("per_expert_scale", per_expert_scale),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dim() != 1 or tensor.numel() != num_experts:
            raise ValueError(
                f"{name} must be a 1-D tensor with {num_experts} experts, "
                f"got shape {tuple(tensor.shape)}"
            )
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be torch.float32, got {tensor.dtype}")
        if tensor.device != logits.device:
            raise ValueError(
                f"{name} must be on the same NPU as logits "
                f"({tensor.device} vs {logits.device})"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


@register_operator("moe.multi_router_topk")
def multi_router_topk(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    num_routers: int,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused multi-router top-k routing for latent MoE.

    ``logits`` is the row-major ``[tokens, num_routers * experts]`` fused
    router GEMM output (FP32, or BF16 converted to FP32) with unit inner
    stride. Each router's logits for an expert are passed through FP32
    sigmoid and summed. ``correction_bias`` is added only for expert
    selection; ``topk`` experts with the highest biased scores are chosen,
    each expert at most once, lower expert ids winning ties. ``±inf``
    ``correction_bias`` values (for example ``-inf`` to mask an expert) follow
    the same ordering, and ties at ``-inf`` still pick the lowest unused ids.
    NaN inputs are unsupported.
    Weights are the original (unbiased) scores of the chosen experts,
    optionally renormalized so they sum to one (a zero denominator is replaced
    by one), then multiplied by ``per_expert_scale``. Inputs are not modified.

    Args:
        logits (Tensor): ``[tokens, num_routers * experts]`` FP32 or BF16
            on an NPU; inner stride must be 1 (padded row strides are accepted;
            ``tokens == 0`` returns empty tensors of the documented shapes).
        correction_bias (Tensor): contiguous FP32 ``[experts]`` added to the
            selection scores only.
        per_expert_scale (Tensor): contiguous FP32 ``[experts]`` multiplied
            into the final weights after optional renormalization.
        topk (int): Number of experts per token, ``1 <= topk <= experts``.
            ``experts`` is ``num_routers``-normalized width and must not
            exceed 4096 (UB tile budget of the triton backend).
        renormalize (bool): When True, divide the selected unbiased scores by
            their row sum (a zero denominator is replaced by 1.0) before
            applying ``per_expert_scale``; when False, weights are the raw
            selected scores multiplied by ``per_expert_scale``.
        num_routers (int): Positive number of routers folded into the logits width.
        impl (str): ``auto`` selects triton; ``triton`` or ``torch_native``
            select a backend explicitly. Default: ``'auto'``.

    Returns:
        tuple: ``(weights, ids)`` where ``weights`` is FP32
        ``[tokens, topk]`` holding the selected original scores (renormalized
        only when ``renormalize=True`` and multiplied by ``per_expert_scale``),
        and ``ids`` is INT32 ``[tokens, topk]`` ordered by non-increasing
        biased scores per row.
    """
    _validate_arguments(
        logits,
        correction_bias,
        per_expert_scale,
        topk,
        renormalize,
        num_routers,
    )
    return get_impl_by_name("moe.multi_router_topk", impl)(
        logits,
        correction_bias,
        per_expert_scale,
        topk,
        renormalize,
        num_routers=num_routers,
    )
