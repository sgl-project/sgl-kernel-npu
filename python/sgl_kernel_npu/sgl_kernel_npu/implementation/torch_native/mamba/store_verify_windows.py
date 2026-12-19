import torch


def store_verify_windows(source, valid, cache, width, destinations):
    rows = source.shape[0]
    state = source.shape[-1] - width
    windows = source.unfold(-1, state, 1)[:, :, 1:].transpose(1, 2)
    windows = torch.where(valid.view(rows, width, 1, 1), windows, 0).to(cache.dtype)
    if destinations is None:
        cache[:rows, :width].copy_(windows)
    else:
        cache[destinations.long(), :width] = windows
