# SPDX-License-Identifier: Apache-2.0
"""Independent eager reference for routed experts."""

import torch
import torch.nn.functional as F


def bf16_mega_gate(
    x,
    weight,
    topk,
    *,
    bias,
    routed_scaling_factor,
    mask,
    image_bias,
    image_token_mask,
    fix_routing_mask,
    unmapped_topk_idx,
    to_physical_map,
    logical_count,
    ep_rank,
    out,
):
    scores = F.softplus(x.float() @ weight.float().T).sqrt()
    ranking = scores if bias is None else scores + bias
    if image_token_mask is not None:
        ranking = torch.where(image_token_mask[:, None], scores + image_bias, ranking)
    ids = ranking.argsort(dim=-1, descending=True, stable=True)[:, :topk].contiguous()
    if fix_routing_mask is not None:
        fixed = fix_routing_mask if mask is None else fix_routing_mask & mask
        ids = torch.where(fixed[:, None], unmapped_topk_idx, ids)
    selected = scores.gather(1, ids)
    weights = selected / (selected.sum(dim=1, keepdim=True) + 1e-20)
    weights = weights * routed_scaling_factor

    if unmapped_topk_idx is not None:
        logical = ids if mask is None else ids.masked_fill(~mask[:, None], -1)
        unmapped_topk_idx.copy_(logical)
    if to_physical_map is not None:
        # DeepGEMM chooses the replica before applying the padding sentinel.
        row = torch.arange(x.size(0), device=x.device)[:, None]
        # Keep 23333 in sync with the DeepGEMM-Ascend replica selection in mega_gate.hpp.
        replica = (row * 23333 + ep_rank) % logical_count[ids]
        ids = to_physical_map[ids, replica].long()
    if mask is not None:
        ids.masked_fill_(~mask[:, None], -1)
        weights.masked_fill_(~mask[:, None], 0)
    if out is None:
        return ids, weights
    out[0].copy_(ids)
    out[1].copy_(weights)
    return out
