"""Tensor reference for fixed-width Engram target verification."""

import torch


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
    prefix = history[req_slots.long()].long()
    current = input_ids.view(req_slots.numel(), -1).long()
    runs = torch.cat((prefix, current), dim=1)
    windows = runs.unfold(1, 4, 1).reshape(-1, 4).flip(-1)
    blocked = positions[:, None] < torch.arange(4, device=positions.device)
    if image_token_id is not None:
        windows = windows.masked_fill(windows >= mm_pad_shift, image_token_id)
        blocked = (blocked | (windows == image_token_id)).int().cummax(-1).values.bool()
    mapped = torch.where(blocked, pad_id, token_map[windows])
    products = mapped[:, None, :] * multipliers
    rolling = products[..., 0]
    hashes = []
    for shift in range(1, 4):
        rolling = torch.bitwise_xor(rolling, products[..., shift])
        hashes.append(rolling[..., None] % primes[:, shift - 1])
    return torch.cat(hashes, dim=-1) + offsets
