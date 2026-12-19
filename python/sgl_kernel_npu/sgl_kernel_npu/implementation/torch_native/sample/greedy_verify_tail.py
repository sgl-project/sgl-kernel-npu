"""Reference for fixed-width greedy verification without cutoff or simulation."""

import torch


def greedy_verify_tail(candidates, target_predict, draft_tokens, prefix_lens):
    matches = candidates[:, 1:] == target_predict[:, :-1]
    correct = matches.int().cumprod(dim=1).sum(dim=1).int()
    index = correct.long()[:, None]
    bonus = target_predict.gather(1, index).squeeze(1)
    accepted = correct + 1
    tokens = torch.zeros_like(candidates)
    columns = torch.arange(draft_tokens.shape[1], device=draft_tokens.device)
    tokens[:, :-1] = torch.where(columns < index, draft_tokens, 0)
    tokens.scatter_(1, index, bonus[:, None])
    return (
        correct,
        bonus,
        torch.zeros_like(correct),
        accepted,
        prefix_lens + accepted.to(prefix_lens.dtype),
        tokens,
    )
