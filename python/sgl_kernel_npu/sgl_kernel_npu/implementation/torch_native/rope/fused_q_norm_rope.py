"""Independent PyTorch reference for fused per-head RMSNorm + partial RoPE."""

import torch


def fused_q_norm_rope(q_input, q_output, eps, freqs_cis, positions):
    """Write optional weightless RMSNorm and tail RoPE into ``q_output``."""
    batch, num_heads, head_dim = q_input.shape
    if batch == 0 or num_heads == 0:
        return q_output

    if freqs_cis.dtype == torch.complex64:
        freqs = torch.view_as_real(freqs_cis).flatten(-2)
    else:
        freqs = freqs_cis
    rope_dim = freqs.shape[-1]
    nope_dim = head_dim - rope_dim

    values = q_input.to(torch.float32)
    if eps is not None:
        factor = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + float(eps))
        # The CUDA kernel rounds normalized values to the input dtype before RoPE.
        values = (values * factor).to(q_input.dtype).to(torch.float32)

    if nope_dim > 0:
        q_output[..., :nope_dim].copy_(values[..., :nope_dim])

    row = freqs.index_select(0, positions.to(torch.int64))
    cos = row[:, 0::2].unsqueeze(1)
    sin = row[:, 1::2].unsqueeze(1)
    tail = values[..., nope_dim:]
    even = tail[..., 0::2]
    odd = tail[..., 1::2]
    rotated = torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)
    q_output[..., nope_dim:].copy_(rotated)
    return q_output
