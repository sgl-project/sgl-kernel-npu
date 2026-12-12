"""PyTorch reference for SSD preprocessing operator."""

import torch
import torch.nn.functional as F


def chunk_bmm(a, b, chunk_size, seq_idx, output_dtype):
    batch, seqlen = a.shape[:2]
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    grouped = a.ndim == 4
    if not grouped:
        a = a.unsqueeze(2)
        b = b.unsqueeze(2)
    ngroups, width = a.shape[2:]
    dot_dtype = a.dtype
    if torch.bfloat16 in (a.dtype, b.dtype):
        dot_dtype = torch.bfloat16
    elif torch.float16 in (a.dtype, b.dtype):
        dot_dtype = torch.float16

    pad = nchunks * chunk_size - seqlen
    a_blocks = F.pad(a.to(dot_dtype), (0, 0, 0, 0, 0, pad))
    b_blocks = F.pad(b.to(dot_dtype), (0, 0, 0, 0, 0, pad))
    shape = (batch, nchunks, chunk_size, ngroups, width)
    a_blocks = a_blocks.reshape(shape).transpose(2, 3).float()
    b_blocks = b_blocks.reshape(shape).transpose(2, 3).float()
    out = a_blocks @ b_blocks.transpose(-1, -2)

    if seq_idx is not None:
        # torch-npu equality does not support unsigned integers wider than 8 bits.
        # Converting uint64 to int64 preserves equality, including high-bit values.
        if seq_idx.dtype in (torch.uint16, torch.uint32, torch.uint64):
            seq_idx = seq_idx.to(torch.int64)
        seq = F.pad(seq_idx, (0, pad)).reshape(batch, nchunks, chunk_size)
        valid = torch.arange(nchunks * chunk_size, device=a.device) < seqlen
        valid = valid.reshape(nchunks, chunk_size)
        same = (
            (seq[..., :, None] == seq[..., None, :])
            & valid[..., :, None]
            & valid[..., None, :]
        )
        out = out.masked_fill(~same.unsqueeze(2), 0)

    out = out.to(output_dtype or a.dtype)
    return out if grouped else out.squeeze(2)
