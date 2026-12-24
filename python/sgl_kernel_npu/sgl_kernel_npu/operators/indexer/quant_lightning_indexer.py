"""Public quant_lightning_indexer operator with registered implementations."""

import torch

from ..utils.cann import detect_cann_version
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .indexer_utils import _cann_9_1_indexer_kwargs

_cann_920_fn = None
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
    global _cann_920_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith(("9.2.", "9.3.")):
        raise RuntimeError(
            f"This implementation requires CANN 9.2.x or 9.3.x, got {cann_version}"
        )
    if supports_candidate_indexer():
        from ..._third_party.sgl_ops_transformer_experimental import ops  # noqa: F401

        return _arch22_quant_lightning_indexer(
            torch.ops.cann_ops_transformer,
            q,
            k,
            weights,
            q_scale,
            k_scale,
            topk,
            quant_mode,
            **kwargs,
        )
    if "candidate_mode" in kwargs:
        raise RuntimeError("Candidate indexing needs the 910B CANN 9.2 candidate wheel")
    if _cann_920_fn is None:
        from ..._third_party.sgl_ops_transformer_dsv4 import ops

        _cann_920_fn = ops.quant_lightning_indexer

    return _cann_920_fn(q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs)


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
    if "candidate_mode" in kwargs:
        raise RuntimeError("Candidate indexing requires CANN 9.2")
    if _cann_910_fn is None:
        from ..._third_party.sgl_cann_recipes_infer import npu_quant_lightning_indexer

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

    With candidate_mode omitted, return (indices, values), as before.
    Native 910B + CANN 9.2 also accepts candidate_mode=1 (source), 2 (consumer), or
    3 (ordinary), returning (indices, values, candidate_blocks). Consumer
    passes INT32 candidate_topk_index. Only source produces candidate_blocks.
    The upstream candidate operators require 2048 candidate blocks of size 8.

    impl: auto (SDK-selected), ops_transformers_cann910, cann_ops_transformers_cann920, or torch_native.
    torch_native is an eager correctness reference, not a graph fallback.
    """
    result = get_impl_by_name("indexer.quant_lightning_indexer", impl)(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )
    indices, values = result[:2]
    if "candidate_mode" in kwargs:
        return indices.to(torch.int32), values, result[2]
    return indices.to(torch.int32), (
        values
        if kwargs.get("return_value", 0)
        else torch.empty(0, dtype=torch.float32, device=q.device)
    )


def _arch22_quant_lightning_indexer(
    ops, q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    explicit_mode = "candidate_mode" in kwargs
    if explicit_mode:
        from .indexer_utils import validate_quant_indexer_candidates

        validate_quant_indexer_candidates(
            q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
        )
    mode = kwargs.pop("candidate_mode", 3)
    blocks = kwargs.pop("candidate_topk_blocks", 2048)
    block_size = kwargs.pop("candidate_block_size", 8)
    candidates = kwargs.pop("candidate_topk_index", None)
    args = (q, k, weights, q_scale, k_scale, topk, quant_mode)
    if mode == 1:
        if kwargs.pop("return_value", 0):
            raise ValueError("Candidate modes do not return scores")
        return ops.quant_lightning_indexer_candidate(
            *args,
            **kwargs,
            candidate_topk_blocks=blocks,
            candidate_block_size=block_size,
        )
    if mode == 2:
        if kwargs.pop("return_value", 0):
            raise ValueError("Candidate modes do not return scores")
        result = ops.quant_sparse_lightning_indexer(
            *args,
            **kwargs,
            candidate_topk_index=candidates,
            candidate_block_size=block_size,
        )
    else:
        result = ops.quant_lightning_indexer(*args, **kwargs)
    return (
        (*result, torch.empty(0, dtype=torch.int32, device=q.device))
        if explicit_mode
        else result
    )


def supports_candidate_indexer():
    """Check the installed wheel before touching the runtime device."""
    import sgl_kernel_npu

    required = {
        "quant_lightning_indexer_v2",
        "quant_lightning_indexer_v2_metadata",
        "quant_sparse_lightning_indexer",
    }
    deps = getattr(sgl_kernel_npu, "_manifest", {}).get("third_party", [])
    if not any(
        item.get("name") == "sgl_ops_transformer_experimental"
        and item.get("soc") == "ascend910b"
        and item.get("a3_indexer_bindings")
        and required.issubset(item.get("ops", ()))
        for item in deps
    ):
        return False
    import torch_npu

    return detect_cann_version().startswith(
        "9.2."
    ) and torch_npu.npu.get_device_name().lower().startswith("ascend910b")
