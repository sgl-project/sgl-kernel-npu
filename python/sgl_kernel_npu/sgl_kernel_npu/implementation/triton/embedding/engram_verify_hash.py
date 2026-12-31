"""Request-local 4-gram verification on Ascend vector cores."""

import torch
import triton
import triton.language as tl


@triton.jit
def _engram_verify_hash_kernel(
    input_ids,
    positions,
    req_slots,
    history,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    history_rows,
    vocab_size,
    pad_id,
    image_token_id,
    mm_pad_shift,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    HAS_IMAGE: tl.constexpr,
):
    request = tl.program_id(0)
    column = tl.arange(0, TILE)
    token = request * WIDTH + column
    live = column < WIDTH
    slot = tl.load(req_slots + request).to(tl.int32)
    position = tl.load(positions + token, mask=live, other=0).to(tl.int32)
    blocked = tl.full((TILE,), 0, tl.int32)
    first = tl.full((TILE,), 0, tl.int64)
    second = tl.full((TILE,), 0, tl.int64)
    heads = tl.arange(0, 8)
    for shift in tl.static_range(4):
        current = tl.load(
            input_ids + token - shift, mask=live & (column >= shift), other=0
        )
        if HAS_IMAGE:
            current = tl.where(current >= mm_pad_shift, image_token_id, current)
        raw = current.to(tl.int32)
        if shift > 0:
            prior = tl.load(
                history + slot * 3 + 3 + column - shift,
                mask=(column < shift) & (slot >= 0) & (slot < history_rows),
                other=0,
            )
            raw = tl.where(column < shift, prior, raw)
        blocked = tl.where(position < shift, 1, blocked)
        if HAS_IMAGE:
            raw = tl.where(raw >= mm_pad_shift, image_token_id, raw)
            blocked = tl.where(raw == image_token_id, 1, blocked)
        index = tl.where(raw < 0, raw + vocab_size, raw)
        mapped = tl.load(
            token_map + index, mask=(index >= 0) & (index < vocab_size), other=0
        )
        key = tl.where(blocked != 0, pad_id, mapped).to(tl.int64)
        first = first ^ (key * tl.load(multipliers + shift))
        second = second ^ (key * tl.load(multipliers + 4 + shift))
        if shift > 0:
            for layer in tl.static_range(2):
                rolling = first if layer == 0 else second
                cols = layer * 24 + (shift - 1) * 8 + heads
                buckets = tl.load(primes + cols)
                base = tl.load(offsets + cols)
                values = rolling[:, None] % buckets[None, :] + base[None, :]
                tl.store(
                    output + token[:, None] * 48 + cols[None, :],
                    values,
                    mask=live[:, None],
                )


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
    image_token_id,
    mm_pad_shift,
):
    if input_ids.device.type != "npu":
        raise ValueError("Triton Engram verification requires an NPU")
    if max(input_ids.numel() * 48, history.numel(), token_map.numel()) > 2**31 - 1:
        raise ValueError("Engram buffers exceed int32 addressing")
    width = input_ids.numel() // req_slots.numel()
    output = input_ids.new_empty((input_ids.numel(), 2, 24), dtype=torch.int64)
    with torch.npu.device(input_ids.device):
        _engram_verify_hash_kernel[(req_slots.numel(),)](
            input_ids,
            positions,
            req_slots,
            history,
            token_map,
            multipliers,
            primes,
            offsets,
            output,
            history.shape[0],
            token_map.numel(),
            pad_id,
            image_token_id if image_token_id is not None else -1,
            mm_pad_shift if image_token_id is not None else 0,
            WIDTH=width,
            TILE=triton.next_power_of_2(width),
            HAS_IMAGE=image_token_id is not None,
        )
    return output
