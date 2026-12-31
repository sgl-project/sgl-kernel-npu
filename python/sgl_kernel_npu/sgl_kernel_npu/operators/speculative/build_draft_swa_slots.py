"""Public build_draft_swa_slots operator and backend registration."""

from ...implementation.utils.draft_swa_args import DraftSWAReplay
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "speculative.build_draft_swa_slots"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.draft_swa_indices import (
            build_draft_swa_slots,
        )

        _triton_fn = build_draft_swa_slots
    return _triton_fn(**kwargs)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.draft_swa_indices import (
            build_draft_swa_slots,
        )

        _torch_native_fn = build_draft_swa_slots
    return _torch_native_fn(**kwargs)


@register_operator(_OP)
def build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    *,
    window,
    draft_width,
    page_size,
    ring_size=0,
    replay=None,
    impl="auto",
):
    """Fill physical FlashMLA slots for a block-noncausal DSpark window.

    The graph bucket owns both output buffers. The live sequence lengths exclude
    request padding. Extra query rows get zero length and only -1 slots.
    With a direct ring the page table is unused. Otherwise the kernel reads
    the per-request physical pages.
    The SWA-only replay can also refresh the bucket's KV lengths, write
    locations and optional cycle bank in the same launch. In that case
    ``seq_lens`` and ``req_pool_indices`` cover the full bucket, and
    ``replay.live_requests`` records the live prefix consumed by the
    physical-slot lookup. If ``replay.final_seq_lens`` is ``None``, final
    lengths are derived from the raw sequence lengths and ``draft_width``,
    masking padded requests.

    Args:
        seq_lens (torch.Tensor): Contiguous 1D int32/int64 per-request prefix
            lengths on NPU.
        req_pool_indices (torch.Tensor): Contiguous 1D int32/int64 per-request
            state slot indices on NPU.
        valid_from (torch.Tensor | None): Optional contiguous 1D int32/int64
            indexed by state slot, giving the first valid ring position.
        page_table (torch.Tensor): 2D int32/int64 logical-to-physical page table
            whose columns have stride 1; unused when ``ring_size > 0``.
        slots_out (torch.Tensor): Contiguous int32/int64
            ``[queries, 1, sparse_width]`` output slots, updated in place.
        lengths_out (torch.Tensor): Contiguous int32/int64 ``[queries, 1]``
            output lengths, updated in place.
        window (int): Nonnegative SWA window length.
        draft_width (int): Positive number of draft queries per request.
        page_size (int): Positive page size.
        ring_size (int): Nonnegative direct SWA ring size; ``0`` selects paged
            addressing. Must be positive when ``replay`` is provided.
        replay (DraftSWAReplay | None): Optional replay tensors refreshed in the
            same launch.
        impl (str): Implementation name: ``"auto"``, ``"triton"``, or
            ``"torch_native"``. Defaults to ``"auto"``, which selects Triton.
            All implementations are registered for arch35 (A5) only; arch22
            raises ``UnsupportedGenerationError``.

    Returns:
        None. Updates ``slots_out``, ``lengths_out`` and any replay buffers in
        place.
    """
    return get_impl_by_name(_OP, impl)(
        seq_lens=seq_lens,
        req_pool_indices=req_pool_indices,
        valid_from=valid_from,
        page_table=page_table,
        slots_out=slots_out,
        lengths_out=lengths_out,
        window=window,
        draft_width=draft_width,
        page_size=page_size,
        ring_size=ring_size,
        replay=replay,
    )


__all__ = ["DraftSWAReplay", "build_draft_swa_slots"]
