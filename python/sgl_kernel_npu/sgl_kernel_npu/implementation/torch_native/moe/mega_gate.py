import torch.nn.functional as F


def bf16_mega_gate(x, weight, topk, bias, routed_scaling_factor):
    logits = x.cpu().float() @ weight.cpu().float().T
    scores = F.softplus(logits).sqrt()
    ranking = scores if bias is None else scores + bias.cpu()
    ids = ranking.topk(topk, dim=-1).indices
    selected = scores.gather(1, ids)
    weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
    return ids.to(x.device), (weights * routed_scaling_factor).to(x.device)
