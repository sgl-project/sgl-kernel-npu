"""PyTorch reference for split CKV and KPE byte copy descriptors."""

import torch


def copy_rows_metadata(sources, destinations, source_rows, destination_rows, valid):
    source_rows = torch.where(valid, source_rows, 0).long()
    destination_rows = torch.where(valid, destination_rows, 0).long()
    source_addresses, destination_addresses, lengths = [], [], []
    for source, destination in zip(sources, destinations, strict=True):
        width = source.shape[-1] * source.element_size()
        source_addresses.append(source.data_ptr() + source_rows * width)
        destination_addresses.append(destination.data_ptr() + destination_rows * width)
        lengths.append(valid.to(torch.int32) * width)
    count = torch.full((1,), 2 * valid.numel(), dtype=torch.int32, device=valid.device)
    return (
        torch.cat(source_addresses),
        torch.cat(destination_addresses),
        torch.cat(lengths),
        count,
    )
