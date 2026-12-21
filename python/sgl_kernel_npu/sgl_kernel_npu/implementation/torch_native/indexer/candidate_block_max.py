# SPDX-License-Identifier: Apache-2.0
import torch


def candidate_block_max(logits, lengths, block_size):
    """Reference reduction with the same row pitch and newest-block rule as TileLang."""
    rows, width = logits.shape
    tail = -width % block_size
    if tail:
        logits = torch.nn.functional.pad(logits, (0, tail), value=-torch.inf)
    maxima = logits.reshape(rows, (width + tail) // block_size, block_size).amax(-1)
    # DeepSelect takes an exclusive end per row. Only the newest live block
    # can include masked logits; it always wins, even at an exact block end.
    counts = torch.div(lengths + block_size - 1, block_size, rounding_mode="floor")
    cols = torch.arange(maxima.shape[1], device=logits.device, dtype=counts.dtype)
    maxima.clamp_max_(torch.finfo(logits.dtype).max)
    maxima.masked_fill_(cols == counts[:, None] - 1, torch.inf)
    alignment = 1024 // logits.element_size()
    return torch.nn.functional.pad(maxima, (0, -maxima.shape[1] % alignment)), counts
