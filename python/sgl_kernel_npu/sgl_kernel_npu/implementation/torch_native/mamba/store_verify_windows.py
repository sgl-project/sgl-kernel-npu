import torch


def store_verify_windows(
    source, valid, cache, width, destinations, *, skip_slot_zero=False
):
    rows = source.shape[0]
    state = source.shape[-1] - width
    windows = source.unfold(-1, state, 1)[:, :, 1:].transpose(1, 2)
    windows = torch.where(valid.view(rows, width, 1, 1), windows, 0).to(cache.dtype)
    if destinations is None:
        cache[:rows, :width].copy_(windows)
    else:
        if skip_slot_zero:
            keep = destinations != 0
            destinations = destinations[keep]
            windows = windows[keep]
        cache[destinations.long(), :width] = windows
