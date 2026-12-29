"""Public quant_lightning_indexer operator with registered implementations."""

import torch

from ..utils.a3_int8 import A3_INT8_IMPL, get_a3_int8_indexer_ops
from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .indexer_utils import _cann_9_1_indexer_kwargs, get_quant_indexer_backend

_cann_910_fn = None
_torch_native_fn = None


@register_impl("indexer.quant_lightning_indexer", "auto")
def _auto_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        return _cann_9_1_quant_lightning_indexer(
            q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
        )
    if cann_version.startswith(("9.2.", "9.3.")):
        return _cann_quant_lightning_indexer(
            q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
        )
    raise RuntimeError(
        f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
    )


@register_impl("indexer.quant_lightning_indexer", "cann_ops_transformers_cann920")
def _cann_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    backend = get_quant_indexer_backend(detect_cann_version(), kwargs)
    return backend.quant_lightning_indexer(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )


@register_impl(
    "indexer.quant_lightning_indexer",
    A3_INT8_IMPL,
    supported_generations={Generation.ARCH22},
)
def _a3_int8_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    backend = get_a3_int8_indexer_ops(quant_mode)
    return backend.quant_lightning_indexer(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )


@register_impl("indexer.quant_lightning_indexer", "ops_transformers_cann910")
def _cann_9_1_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    global _cann_910_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.1."):
        raise RuntimeError(
            f"This implementation requires CANN 9.1.x, got {cann_version}"
        )
    if _cann_910_fn is None:
        from ...implementation.cann.recipes import npu_quant_lightning_indexer

        _cann_910_fn = npu_quant_lightning_indexer

    if quant_mode not in (1, 2):
        raise RuntimeError("cann_9_1 indexer supports the migrated FP8/INT8 modes only")
    return _cann_910_fn(
        query=q,
        key=k,
        weights=weights,
        query_dequant_scale=q_scale,
        key_dequant_scale=k_scale,
        sparse_count=topk,
        **_cann_9_1_indexer_kwargs(kwargs),
    )


@register_impl("indexer.quant_lightning_indexer", "torch_native")
def _torch_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.quant_lightning_indexer import (
            quant_lightning_indexer,
        )

        _torch_native_fn = quant_lightning_indexer
    return _torch_native_fn(q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs)


@register_operator("indexer.quant_lightning_indexer")
def quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, *, impl="auto", **kwargs
):
    """Return logical compressed-KV top-k indices and optional values.

    With cann_ops_transformer_a3_int8, passing candidate_topk_blocks and
    candidate_block_size also returns candidate indices and lengths.
    Other impls: auto (SDK-selected), ops_transformers_cann910, cann_ops_transformers_cann920, or torch_native.
    torch_native is an eager correctness reference, not a graph fallback.
    """
    result = get_impl_by_name("indexer.quant_lightning_indexer", impl)(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )
    if impl == A3_INT8_IMPL:
        # The upstream Python entry selects V2 (pair) or V3 (pair + blocks and lengths).
        return result
    indices, values = result
    return indices.to(torch.int32), (
        values
        if kwargs.get("return_value", 0)
        else torch.empty(0, dtype=torch.float32, device=q.device)
    )
