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

    ``x`` is [N, C, H, W] with H and W divisible by K, ``weight`` is
    [O, C, K, K], and ``bias`` is optional [O]. The stem must be
    kernel == stride with no padding. auto selects torch native.
    """
    return get_impl_by_name(_OP_NAME, impl)(x, weight, bias)
