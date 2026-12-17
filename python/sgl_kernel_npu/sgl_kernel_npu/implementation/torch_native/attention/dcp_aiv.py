"""Independent distributed PyTorch definitions of DCP Q and output collectives."""

import torch
import torch.distributed as dist


def gather_q(q_nope, q_rope, context):
    if not q_nope.shape[0]:
        return (
            q_nope.new_empty((0, q_nope.size(1) * context.world_size, 512)),
            q_rope.new_empty((0, q_nope.size(1) * context.world_size, 64)),
        )
    nope = [
        torch.empty_like(q_nope, memory_format=torch.contiguous_format)
        for _ in range(context.world_size)
    ]
    rope = [
        torch.empty_like(q_rope, memory_format=torch.contiguous_format)
        for _ in range(context.world_size)
    ]
    dist.all_gather(nope, q_nope.contiguous(), group=context.process_group)
    dist.all_gather(rope, q_rope.contiguous(), group=context.process_group)
    return torch.cat(nope, dim=1), torch.cat(rope, dim=1)


def output_reduce(output, maxima, sums, context):
    heads = output.size(1) // context.world_size
    if not output.shape[0]:
        return output.new_empty((0, heads, 512))
    partials = [torch.empty_like(output) for _ in range(context.world_size)]
    stats = [torch.empty_like(maxima) for _ in range(context.world_size)]
    dist.all_gather(partials, output, group=context.process_group)
    dist.all_gather(stats, maxima + torch.log(sums), group=context.process_group)
    weights = torch.softmax(torch.stack(stats), dim=0)
    merged = (torch.stack(partials).float() * weights.unsqueeze(-1)).sum(dim=0)
    start = context.rank * heads
    return merged[:, start : start + heads].to(output.dtype).contiguous()
