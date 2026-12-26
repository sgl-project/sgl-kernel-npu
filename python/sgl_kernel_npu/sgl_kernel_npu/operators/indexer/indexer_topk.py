# SPDX-License-Identifier: Apache-2.0
"""Select ordered logical columns from ragged indexer scores."""

from functools import cache

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.indexer_topk"


@cache
def _load_topk():
    try:
        from deep_select import topk
    except (ImportError, OSError) as exc:
        raise ImportError(
            "indexer_topk requires DeepSelect with deep_select.topk"
        ) from exc
    return topk


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "deepselect", supported_generations={Generation.ARCH35})
def _deepselect(logits, lengths, k):
    width = min(k, logits.size(1))
    _, ids = _load_topk()(
        logits,
        width,
        sorted=False,
        end=lengths,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    if width < k:
        ids = torch.nn.functional.pad(ids, (0, k - width), value=-1)
    return ids


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native(logits, lengths, k):
    from ...implementation.torch_native.indexer.indexer_topk import indexer_topk

    return indexer_topk(logits, lengths, k)


@register_operator(_OP)
def indexer_topk(logits, lengths, k, *, impl="auto"):
    """Return int32 [R,k] column IDs in ascending order, padded with -1.

    Only logits[r, :lengths[r]] may participate. Logits are BF16 [R,W]
    with contiguous columns and DeepSelect-aligned rows. lengths is
    contiguous int32 [R]. Ties at the selection boundary are unspecified.
    """
    if (
        k <= 0
        or logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or logits.stride(1) != 1
    ):
        raise ValueError("expected k > 0 and BF16 logits[R,W] with contiguous columns")
    if (
        lengths.device != logits.device
        or lengths.dtype != torch.int32
        or lengths.shape != (logits.size(0),)
        or not lengths.is_contiguous()
    ):
        raise ValueError("expected contiguous int32 lengths[R] on logits.device")
    select = get_impl_by_name(_OP, impl)
    if not logits.numel():
        return logits.new_full((logits.size(0), k), -1, dtype=torch.int32)
    return select(logits, lengths, k)
