import torch


def ple_window_ids(
    contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos
):
    # Each request row begins with two history tokens carried from the previous chunk.
    windows = contexts.unfold(1, 3, 1)[request_rows.long(), offsets.long()].long()
    oldest, previous, current = windows.unbind(1)
    oldest = torch.where(previous == eos, eos, oldest)
    bigram = current * multipliers[0] ^ previous * multipliers[1]
    trigram = bigram ^ oldest * multipliers[2]
    hashes = torch.stack((bigram, trigram), dim=1).repeat_interleave(8, dim=1)
    return hashes.remainder(sizes) + head_offsets
