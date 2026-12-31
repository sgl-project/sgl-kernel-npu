"""Public dspark_static_accept_tail operator and backend registration."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "speculative.dspark_static_accept_tail",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "speculative.dspark_static_accept_tail",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.dspark_static_accept_tail import (
            dspark_static_accept_tail,
        )

        _triton_fn = dspark_static_accept_tail
    return _triton_fn(**kwargs)


@register_impl(
    "speculative.dspark_static_accept_tail",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.dspark_static_accept_tail import (
            dspark_static_accept_tail,
        )

        _torch_native_fn = dspark_static_accept_tail
    return _torch_native_fn(**kwargs)


@register_operator("speculative.dspark_static_accept_tail")
def dspark_static_accept_tail(
    *,
    candidates,
    target_predict,
    seq_lens,
    verify_lens,
    gate,
    correct_len_out,
    bonus_out,
    cap_trim_lens_out,
    commit_lens_out,
    new_seq_lens_out,
    out_tokens_out,
    simulated_correct_len=None,
    bonus_parts=None,
    gated_commit_lens_out=None,
    block_accept_lens_out=None,
    req_pool_indices=None,
    future_seq_lens_out=None,
    future_tokens_out=None,
    impl="auto",
):
    """The default impl="auto" selects Triton.

    Fused DSpark static greedy verify accept tail in a single launch (one
    program per request row). Computes leading draft matches, bonus token
    selection (from ``target_predict`` or ``bonus_parts``), optional simulated
    acceptance length override, commit/new sequence lengths, zero cap trim,
    output tokens, optional gated commit lengths, optional block accept
    lengths, and optional unconditional FutureMap relay writes in-place into
    preallocated buffers (rows ``[:bs]``).

    Args:
        candidates (torch.Tensor): Anchor + draft token IDs of shape ``[bs, T]``
            (int32 or int64) with unit inner stride.
        target_predict (torch.Tensor): Contiguous 1D flattened target argmax IDs
            of shape ``[bs * T]`` (int32 or int64).
        seq_lens (torch.Tensor): Contiguous 1D current sequence lengths of shape
            ``[>= bs]`` (int32 or int64).
        verify_lens (torch.Tensor): Contiguous 1D per-request verify lengths of
            shape ``[>= bs]`` (int32 or int64).
        gate (torch.Tensor): 1-element int32 gate tensor (``0`` or ``1``).
        correct_len_out (torch.Tensor): Contiguous 1D output buffer of shape
            ``[>= bs]`` (int32 or int64) for accepted draft counts (rows ``[:bs]``).
        bonus_out (torch.Tensor): Contiguous 1D output buffer of shape ``[>= bs]``
            (int64) for bonus token IDs (rows ``[:bs]``).
        cap_trim_lens_out (torch.Tensor): Contiguous 1D output buffer of shape
            ``[>= bs]`` (int32) for cap-trim lengths (zero-filled for rows ``[:bs]``).
        commit_lens_out (torch.Tensor): Contiguous 1D output buffer of shape
            ``[>= bs]`` (int32) for commit lengths (``correct + 1``, rows ``[:bs]``).
        new_seq_lens_out (torch.Tensor): Contiguous 1D output buffer of shape
            ``[>= bs]`` (int64) for updated sequence lengths (rows ``[:bs]``).
        out_tokens_out (torch.Tensor): 2D output buffer of shape ``[>= bs, T]``
            (int64) with unit inner stride for committed tokens.
        simulated_correct_len (torch.Tensor, optional): 1-element tensor
            (int32 or int64) overriding the per-row accepted draft count.
        bonus_parts (tuple[torch.Tensor, torch.Tensor, int], optional):
            ``(part_val [bs, NSPLIT] floating, part_idx [bs, NSPLIT] int32/int64, vocab)``
            with contiguous 2D tensors and power-of-2 ``NSPLIT`` for in-graph
            simulated bonus reduction.
        gated_commit_lens_out (torch.Tensor, optional): Contiguous 1D output
            buffer of shape ``[>= bs]`` (int32) for
            ``min(commit, verify_len) * gate`` (rows ``[:bs]``).
        block_accept_lens_out (torch.Tensor, optional): Contiguous 1D output
            buffer of shape ``[>= bs]`` (int32) for block accept lengths
            (equals ``commit``, rows ``[:bs]``).
        req_pool_indices (torch.Tensor, optional): Contiguous 1D request pool
            slots of shape ``[>= bs]`` (int32 or int64; all-or-none with
            ``future_seq_lens_out`` and ``future_tokens_out``).
        future_seq_lens_out (torch.Tensor, optional): Contiguous 1D FutureMap
            sequence length relay table of shape ``[M]`` (int32 or int64).
        future_tokens_out (torch.Tensor, optional): Contiguous 1D FutureMap
            bonus token relay table of shape ``[M]`` (int32 or int64).
        impl (str): Implementation name: ``"auto"``, ``"triton"``, or
            ``"torch_native"``. Defaults to ``"auto"``.
    """
    return get_impl_by_name("speculative.dspark_static_accept_tail", impl)(
        candidates=candidates,
        target_predict=target_predict,
        seq_lens=seq_lens,
        verify_lens=verify_lens,
        gate=gate,
        correct_len_out=correct_len_out,
        bonus_out=bonus_out,
        cap_trim_lens_out=cap_trim_lens_out,
        commit_lens_out=commit_lens_out,
        new_seq_lens_out=new_seq_lens_out,
        out_tokens_out=out_tokens_out,
        simulated_correct_len=simulated_correct_len,
        bonus_parts=bonus_parts,
        gated_commit_lens_out=gated_commit_lens_out,
        block_accept_lens_out=block_accept_lens_out,
        req_pool_indices=req_pool_indices,
        future_seq_lens_out=future_seq_lens_out,
        future_tokens_out=future_tokens_out,
    )
