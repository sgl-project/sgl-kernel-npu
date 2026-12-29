# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.prepare_paged_mqa_rows"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
def _triton(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.prepare_paged_mqa_rows import (
            prepare_paged_mqa_rows,
        )

        _triton_fn = prepare_paged_mqa_rows
    return _triton_fn(*args)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.prepare_paged_mqa_rows import (
            prepare_paged_mqa_rows,
        )

        _torch_native_fn = prepare_paged_mqa_rows
    return _torch_native_fn(*args)


@register_operator(_OP)
def prepare_paged_mqa_rows(
    final_lens, cu_query_lens, page_table, rows, compress_ratio, *, impl="auto"
):
    """Expand a batch into causal [R,1] lengths, [R] request IDs and [R,P] pages.

    The query prefix sum includes the leading zero. Padded rows belong to
    request B with zero visible keys. Page tables may have strided columns.
    """
    if not isinstance(rows, int) or rows < 0 or compress_ratio not in (1, 2):
        raise ValueError("expected rows >= 0 and compression ratio 1 or 2")
    if final_lens.device.type != "npu" or final_lens.ndim != 1:
        raise ValueError("expected final_lens[B] on NPU")
    batch = final_lens.numel()
    if (
        cu_query_lens.shape != (batch + 1,)
        or page_table.ndim != 2
        or page_table.size(0) < batch
    ):
        raise ValueError(
            "expected cu_query_lens[B+1] and page_table with at least B rows"
        )
    for x in (final_lens, cu_query_lens, page_table):
        if x.device != final_lens.device or x.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected integer inputs on the same NPU")
    if not final_lens.is_contiguous() or not cu_query_lens.is_contiguous():
        raise ValueError("length vectors must be contiguous")
    return get_impl_by_name(_OP, impl)(
        final_lens, cu_query_lens, page_table, rows, compress_ratio
    )
