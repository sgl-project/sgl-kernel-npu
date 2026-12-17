"""Independent distributed PyTorch definitions of DCP Q and output collectives."""

import torch
import torch.distributed as dist


def _all_gather(value, context):
    value = value.contiguous()
    buffers = [torch.empty_like(value) for _ in range(context.world_size)]
    dist.all_gather(buffers, value, group=context.process_group)
    return buffers


def gather_q(q_nope, q_rope, context):
    if not q_nope.shape[0]:
        return (
            q_nope.new_empty((0, q_nope.size(1) * context.world_size, 512)),
            q_rope.new_empty((0, q_nope.size(1) * context.world_size, 64)),
        )
    nope = _all_gather(q_nope, context)
    rope = _all_gather(q_rope, context)
    return torch.cat(nope, dim=1), torch.cat(rope, dim=1)


def output_reduce(output, maxima, sums, context):
    heads = output.size(1) // context.world_size
    if not output.shape[0]:
        return output.new_empty((0, heads, 512))
    partials = _all_gather(output, context)
    stats = _all_gather(maxima + torch.log(sums), context)
    weights = torch.softmax(torch.stack(stats), dim=0)
    merged = (torch.stack(partials).float() * weights.unsqueeze(-1)).sum(dim=0)
    start = context.rank * heads
    return merged[:, start : start + heads].to(output.dtype).contiguous()
