"""Shared prefill metadata checks for the indexer implementations."""

import torch


def checked_prefill_max_blocks(
    cu_seqlens: torch.Tensor, seq_lens: torch.Tensor, page_size: int
) -> int:
    """Size the score tensor and reject requests with a negative prefix length."""
    q_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    invalid = q_lens > seq_lens
    # Read the flag with the score width to avoid a second sync on valid inputs.
    max_len, has_invalid = torch.stack(
        (seq_lens.max(), invalid.any().to(seq_lens.dtype))
    ).tolist()
    if has_invalid:
        i = invalid.tolist().index(True)
        raise ValueError(
            f"request {i}: q_len={q_lens[i].item()} exceeds seq_len={seq_lens[i].item()}"
        )
    return (max_len + page_size - 1) // page_size
