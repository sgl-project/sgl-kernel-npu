"""Read-only Engram hash IDs for fixed-width speculative verification."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl("embedding.engram_verify_hash", "auto")
@register_impl("embedding.engram_verify_hash", "triton")
def _triton_impl(*args):
    from ...implementation.triton.embedding.engram_verify_hash import engram_verify_hash

    return engram_verify_hash(*args)


@register_impl("embedding.engram_verify_hash", "torch_native")
def _torch_native_impl(*args):
    from ...implementation.torch_native.embedding.engram_verify_hash import (
        engram_verify_hash,
    )

    return engram_verify_hash(*args)


@register_operator("embedding.engram_verify_hash")
def engram_verify_hash(
    input_ids,
    positions,
    req_slots,
    history,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    *,
    image_token_id=None,
    mm_pad_shift=None,
    impl="auto",
):
    """Hash equal-width target-verify blocks without committing any history.

    input_ids and positions are flat int32/int64 vectors in request order.
    Positions and slot indices must fit int32. req_slots indexes oldest-first
    int32 history rows of length three. Each
    request has 4 to 8 tokens. token_map maps vocabulary IDs to compressed
    IDs; pad_id is already compressed. An image or a sequence boundary blocks
    that lookback and all older tokens. If image_token_id is set, scheduler
    IDs >= mm_pad_shift are images too. Products must fit in signed int64.

    Returns int64 [tokens, 2, 24] table indices for two layers, with eight
    heads per n-gram (2, 3, 4). auto selects Triton; torch_native is the
    reference. Inputs must be contiguous and on the same device.
    """
    for name, vector in (
        ("input_ids", input_ids),
        ("positions", positions),
        ("req_slots", req_slots),
    ):
        if vector.ndim != 1:
            raise ValueError(f"{name} must be a vector")
        if vector.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must be int32 or int64")
    batch = req_slots.numel()
    tokens = input_ids.numel()
    if positions.shape != input_ids.shape:
        raise ValueError("positions must have the same shape as input_ids")
    if not 4 * batch <= tokens <= 8 * batch or (batch and tokens % batch):
        raise ValueError("expected 4 to 8 tokens per request in equal-width blocks")
    if history.ndim != 2 or history.shape[1] != 3 or (batch and not history.numel()):
        raise ValueError("history must have shape [rows, 3] with valid request slots")
    if history.dtype != torch.int32:
        raise TypeError("history must be int32")
    if token_map.ndim != 1 or not token_map.numel():
        raise ValueError("token_map must be a nonempty vector")
    if (
        multipliers.shape != (2, 4)
        or primes.shape != (2, 3, 8)
        or offsets.shape != (2, 24)
    ):
        raise ValueError(
            "expected [2, 4] multipliers, [2, 3, 8] primes and [2, 24] offsets"
        )
    tables = (token_map, multipliers, primes, offsets)
    if any(table.dtype != torch.int64 for table in tables):
        raise TypeError("token_map, multipliers, primes and offsets must be int64")
    tensors = (input_ids, positions, req_slots, history, *tables)
    if any(
        not tensor.is_contiguous() or tensor.device != input_ids.device
        for tensor in tensors
    ):
        raise ValueError("all inputs must be contiguous and on the same device")
    if type(pad_id) is not int or not 0 <= pad_id < token_map.numel():
        raise ValueError("pad_id must be a compressed token ID")
    if image_token_id is not None and not (
        type(image_token_id) is int
        and 0 <= image_token_id < token_map.numel()
        and type(mm_pad_shift) is int
        and token_map.numel() <= mm_pad_shift <= 2**31 - 1
    ):
        raise ValueError(
            "expected an image token in the vocabulary and mm_pad_shift outside it"
        )
    impl_fn = get_impl_by_name("embedding.engram_verify_hash", impl)
    if not batch:
        return input_ids.new_empty((0, 2, 24), dtype=torch.int64)
    return impl_fn(*tensors, pad_id, image_token_id, mm_pad_shift)
