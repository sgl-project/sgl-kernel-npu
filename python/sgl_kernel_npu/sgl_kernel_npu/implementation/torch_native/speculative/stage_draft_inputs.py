def stage_draft_inputs(sources, destinations, counts):
    for src, dst in zip(sources, destinations):
        dst.view(-1)[: src.numel()].copy_(src.flatten())
    for count in counts:
        count.fill_(sources[0].numel())
