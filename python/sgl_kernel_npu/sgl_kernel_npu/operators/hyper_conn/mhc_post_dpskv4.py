"""Public mhc_post operator with registered implementations."""

import torch

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation, get_hardware
from ..utils.grad import detach_tensors
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_cann_930_fn = None
_cann_920_fn = None
_cann_910_fn = None
_torch_native_fn = None


@register_impl("hyper_conn.mhc_post_dpskv4", "auto")
def _auto_mhc_post(x, residual, post, comb):
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        return _cann_9_1_mhc_post(x, residual, post, comb)
    if cann_version.startswith("9.2."):
        return _cann_mhc_post(x, residual, post, comb)
    if cann_version.startswith("9.3."):
        return _cann_9_3_mhc_post(x, residual, post, comb)
    raise RuntimeError(
        f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
    )


@register_impl("hyper_conn.mhc_post_dpskv4", "cann_ops_transformers_cann920")
def _cann_mhc_post(x, residual, post, comb):
    global _cann_920_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.2."):
        raise RuntimeError(
            f"This implementation requires CANN 9.2.x, got {cann_version}"
        )
    if _cann_920_fn is None:
        from ..._third_party.sgl_ops_transformer_dsv4 import ops

        _cann_920_fn = ops.mhc_post

    return _cann_920_fn(residual, comb, x, post)


@register_impl("hyper_conn.mhc_post_dpskv4", "cann_ops_transformers_cann930")
def _cann_9_3_mhc_post(x, residual, post, comb):
    global _cann_930_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.3."):
        raise RuntimeError(
            f"This implementation requires CANN 9.3.x, got {cann_version}"
        )
    if _cann_930_fn is None:
        from cann_ops_transformer.ops import mhc_post

        _cann_930_fn = mhc_post

    return _cann_930_fn(residual, comb, x, post)


@register_impl("hyper_conn.mhc_post_dpskv4", "cann_recipes_infer_cann910")
def _cann_9_1_mhc_post(x, residual, post, comb):
    global _cann_910_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.1."):
        raise RuntimeError(
            f"This implementation requires CANN 9.1.x, got {cann_version}"
        )
    if _cann_910_fn is None:
        from ..._third_party.sgl_cann_recipes_infer import npu_hc_post

        _cann_910_fn = npu_hc_post

    if get_hardware().generation == Generation.ARCH35:
        return _cann_910_fn(
            x.unsqueeze(0), residual.unsqueeze(0), post.unsqueeze(0), comb.unsqueeze(0)
        ).squeeze(0)
    return _cann_910_fn(x, residual, post, comb)


@register_impl(
    "hyper_conn.mhc_post_dpskv4", "cce", supported_generations=[Generation.ARCH22, Generation.ARCH35]
)
def _cce_mhc_post(x, residual, post, comb):
    return torch.ops.cce.mhc_post(x, residual, post, comb)


@register_impl("hyper_conn.mhc_post_dpskv4", "torch_native")
def _torch_mhc_post(x, residual, post, comb):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_post_dpskv4 import (
            mhc_post_dpskv4,
        )

        _torch_native_fn = mhc_post_dpskv4
    return _torch_native_fn(x, residual, post, comb)


@register_operator("hyper_conn.mhc_post_dpskv4")
def mhc_post_dpskv4(x, residual, post, comb, *, impl="auto"):
    """Mix the layer output and residual streams, preserving the output dtype.

    impl: auto (SDK-selected), cce (four streams), cann_recipes_infer_cann910, cann_ops_transformers_cann920, cann_ops_transformers_cann930, or torch_native.
    torch_native is an eager correctness reference, not a graph fallback.
    Inputs requiring gradients are detached before backend dispatch, even when
    gradients are enabled. This inference-only operator does not propagate gradients.
    """
    x, residual, post, comb = detach_tensors(x, residual, post, comb)
    return get_impl_by_name("hyper_conn.mhc_post_dpskv4", impl)(x, residual, post, comb)
