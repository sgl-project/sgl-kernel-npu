"""Public logical-window builder for block-noncausal draft attention."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("speculative.build_draft_window", "auto")
@register_impl("speculative.build_draft_window", "triton")
def _triton_impl(seq_lens, window_size, block_size, *, valid_from=None):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.build_draft_window import (
            build_draft_window,
        )

        _triton_fn = build_draft_window
    return _triton_fn(seq_lens, window_size, block_size, valid_from=valid_from)


@register_impl("speculative.build_draft_window", "torch_native")
def _torch_native_impl(seq_lens, window_size, block_size, *, valid_from=None):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.build_draft_window import (
            build_draft_window,
        )

        _torch_native_fn = build_draft_window
    return _torch_native_fn(seq_lens, window_size, block_size, valid_from=valid_from)


@register_operator("speculative.build_draft_window")
def build_draft_window(
    seq_lens, window_size, block_size, *, valid_from=None, impl="auto"
):
    """Build logical KV positions and row lengths for a DSpark draft block.

    Every query in a request sees the same trailing prefix and whole block.
    A lower bound beyond the prefix removes only the prefix, not the block.
    A zero prefix still writes the block positions but reports length zero.

    Args:
        seq_lens (torch.Tensor): Contiguous int32/int64 [batch] prefix lengths.
        window_size (int): Maximum visible prefix, nonnegative.
        block_size (int): Positive draft width; window_size + block_size <= 512.
        valid_from (torch.Tensor | None): Optional first readable logical
            position per request, contiguous int32/int64 [batch] on the same
            device. Positions must be nonnegative and fit in int32.
        impl (str): "auto" (Triton on NPU), "triton" or "torch_native".

    Returns:
        Two int32 tensors: positions [batch * block_size, width] padded with
        -1 and lengths [batch * block_size]. Width is window_size + block_size
        rounded up to a multiple of 128. No address translation is performed.
    """
    if type(window_size) is not int or window_size < 0:
        raise ValueError("window_size must be a nonnegative integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if window_size + block_size > 512:
        raise ValueError("window_size + block_size must not exceed 512")
    if seq_lens.ndim != 1 or not seq_lens.is_contiguous():
        raise ValueError("seq_lens must be a contiguous vector")
    if seq_lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("seq_lens must be int32 or int64")
    if valid_from is not None:
        if valid_from.shape != seq_lens.shape or not valid_from.is_contiguous():
            raise ValueError("valid_from must be contiguous and match seq_lens.shape")
        if valid_from.device != seq_lens.device:
            raise ValueError("valid_from and seq_lens must be on the same device")
        if valid_from.dtype not in (torch.int32, torch.int64):
            raise TypeError("valid_from must be int32 or int64")
    impl_fn = get_impl_by_name("speculative.build_draft_window", impl)
    return impl_fn(seq_lens, window_size, block_size, valid_from=valid_from)
