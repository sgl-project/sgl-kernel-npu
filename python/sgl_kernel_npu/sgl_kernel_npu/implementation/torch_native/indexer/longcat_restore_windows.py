"""Tensor reference for the LongCat 2.0 fixed attention windows."""

import torch


def longcat_restore_windows(indices, scores, visible):
    ids = indices[:, 0]
    end = visible[:, None]
    columns = torch.arange(2048, dtype=torch.int32, device=ids.device)
    short = torch.where(columns < end, columns, -1)
    local_start = end.clamp_min(1040) - 1024
    valid = (ids >= 16) & (ids < local_start)
    masked = scores[:, 0].masked_fill(~valid, -torch.inf)
    order = masked.argsort(dim=-1, descending=True, stable=True)[:, :1008]
    history = ids.masked_fill(~valid, -1).gather(1, order)
    sink = columns[:16].expand(ids.shape[0], -1)
    recent = local_start + columns[:1024]
    return torch.where(end <= 1040, short, torch.cat((sink, recent, history), dim=1))
