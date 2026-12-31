"""Public patch-embedding operator for non-overlapping conv stems."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "multimodal.patch_embed"
_torch_native_fn = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(x, weight, bias):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.multimodal.patch_embed import (
            patch_embed as torch_native_patch_embed,
        )

        _torch_native_fn = torch_native_patch_embed
    return _torch_native_fn(x, weight, bias)


@register_operator(_OP_NAME)
def patch_embed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    impl="auto",
) -> torch.Tensor:
    """Embed non-overlapping patches as [N, H//K, W//K, O].

    Equivalent to a conv stem with kernel == stride == K and no padding, returned
    in channel-last order without a separate transpose. ``auto`` selects
    ``torch_native``.

    Args:
        x (torch.Tensor): Input images of shape [N, C, H, W] on NPU; dtype FP32,
            FP16, or BF16. H and W must be divisible by K. Noncontiguous inputs
            are copied.
        weight (torch.Tensor): Conv weight of shape [O, C, K, K] on the same NPU
            device with square kernel K (channel count C matches ``x``); cast to
            ``x.dtype``.
        bias (torch.Tensor | None): Optional bias of shape [O] on the same device;
            cast to ``x.dtype``. None disables bias. Defaults to None.
        impl (str): Keyword-only implementation name, ``"auto"`` or
            ``"torch_native"``; ``"auto"`` selects ``"torch_native"``.
            Defaults to ``"auto"``.

    Returns:
        torch.Tensor: Embedded patches of shape [N, H//K, W//K, O] (contiguous,
            channel-last) on the same device and with the same dtype as ``x``.
    """
    return get_impl_by_name(_OP_NAME, impl)(x, weight, bias)
