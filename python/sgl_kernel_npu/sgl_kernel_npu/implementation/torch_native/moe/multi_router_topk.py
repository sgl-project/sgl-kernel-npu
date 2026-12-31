"""Independent tensorized PyTorch reference for multi_router_topk."""

import torch


def multi_router_topk(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    num_routers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 selected weights and INT32 ids for fused router logits.

    Implements the public contract documented in
    ``docs/api/en/operators/moe/multi_router_topk.md``: sum per-router sigmoid
    scores in FP32, rank ``scores + correction_bias`` with a stable descending
    sort so the lower expert id wins ties (including ``-inf`` bias tiers),
    gather the unbiased scores, optionally renormalize (zero denominator
    becomes one), then apply the per-expert scale. The computation is fully
    tensorized and stays on the input device.
    """
    num_tokens, width = logits.shape
    num_experts = width // num_routers

    scores = torch.sigmoid(logits.float().reshape(num_tokens, num_routers, num_experts))
    scores = scores.sum(dim=1)
    biased_scores = scores + correction_bias.float()

    ids = torch.argsort(biased_scores, dim=-1, descending=True, stable=True)[:, :topk]
    weights = torch.gather(scores, 1, ids)

    if renormalize:
        denominator = weights.sum(dim=-1, keepdim=True)
        denominator = torch.where(
            denominator != 0,
            denominator,
            torch.ones_like(denominator),
        )
        weights = weights / denominator

    weights = weights * per_expert_scale.float()[ids]
    return weights.float(), ids.int().contiguous()
