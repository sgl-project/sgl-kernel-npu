"""PyTorch reference for SSD preprocessing operator."""

import torch.nn.functional as F


def chunk_cumsum(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    batch, seqlen, nheads = dt.shape
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt.clamp(*dt_limit)
    dt = F.pad(dt.transpose(1, 2), (0, nchunks * chunk_size - seqlen))
    dt = dt.reshape(batch, nheads, nchunks, chunk_size)
    return (dt * A.float()[None, :, None, None]).cumsum(-1), dt
