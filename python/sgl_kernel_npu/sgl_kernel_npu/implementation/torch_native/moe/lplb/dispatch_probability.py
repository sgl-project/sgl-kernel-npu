"""Independent torch reference for the LPLB physical-expert dispatch."""

import torch


def dispatch_probability(topk_ids, log2phy_prob, log2phy_map, random_vals=None):
    """Sample one physical expert per ``(token, slot)``.

    Inverse-CDF sampling over valid replicas only, falling back to a uniform
    choice among them when their probabilities sum to zero. Equivalent to
    the Triton kernel modulo float32 rounding in the cumulative sum.
    """
    original_shape = topk_ids.shape
    flat_ids = topk_ids.reshape(-1).long()
    n = flat_ids.numel()
    num_logical, max_copies = log2phy_prob.shape
    if random_vals is None:
        random_vals = torch.rand(n, dtype=torch.float32, device=log2phy_prob.device)

    probs = log2phy_prob.index_select(0, flat_ids)  # (N, max_copies)
    maps = log2phy_map.index_select(0, flat_ids)  # (N, max_copies)

    valid = maps >= 0
    probs.masked_fill_(~valid, 0.0)
    row_sum = probs.sum(dim=-1, keepdim=True)
    probs = torch.where(row_sum > 0, probs, valid.to(torch.float32))

    # Inverse CDF: count the slots whose prefix sum is still <= u. Equal keys
    # advance the choice, matching the kernel's ``u >= cum`` comparison.
    # Use the scanned total, as in Triton. A separately rounded sum can
    # put the largest draw past the last valid copy and into trailing padding.
    cumulative = probs.cumsum(dim=-1)
    threshold = (random_vals * cumulative[:, -1]).unsqueeze(-1)
    chosen = (cumulative <= threshold).sum(dim=-1).clamp(max=max_copies - 1)

    out = maps.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
    return out.reshape(original_shape).to(topk_ids.dtype)
