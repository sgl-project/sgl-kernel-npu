# SPDX-License-Identifier: Apache-2.0
import torch


def candidate_block_max(logits, lengths, block_size):
    """Reference reduction with the same row pitch and newest-block rule as TileLang."""
    rows, width = logits.shape
    full, tail = width // block_size, width % block_size
    if tail:
        # Reduce the short block directly instead of padding all R x W logits.
        prefix, suffix = logits.split((full * block_size, tail), dim=1)
        last = suffix.amax(-1, keepdim=True)
        if full:
            maxima = torch.cat(
                (prefix.view(rows, full, block_size).amax(-1), last), dim=1
            )
        else:
            maxima = last
    else:
        maxima = logits.view(rows, full, block_size).amax(-1)
    # DeepSelect takes an exclusive end per row. Only the newest live block
    # can include masked logits; it always wins, even at an exact block end.
    # Avoid overflowing int32 lengths on unusually wide rows.
    if width > 2**31 - block_size:
        counts = torch.div(lengths - 1, block_size, rounding_mode="floor").add_(1)
    else:
        counts = torch.div(
            lengths + (block_size - 1), block_size, rounding_mode="floor"
        )
    cols = torch.arange(
        1, maxima.shape[1] + 1, device=logits.device, dtype=counts.dtype
    )
    maxima.clamp_max_(torch.finfo(logits.dtype).max)
    maxima.masked_fill_(cols == counts[:, None], torch.inf)
    alignment = 1024 // logits.element_size()
    pad = -maxima.shape[1] % alignment
    if pad:
        maxima = torch.nn.functional.pad(maxima, (0, pad))
    return maxima, counts
