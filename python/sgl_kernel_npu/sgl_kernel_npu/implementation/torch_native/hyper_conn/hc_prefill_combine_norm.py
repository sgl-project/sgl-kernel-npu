import torch


def hc_prefill_combine_norm(
    residual, block_output, injection_logits, norm_weight, eps, hc_count
):
    rows, hidden = block_output.shape
    gates = 2 * torch.sigmoid(injection_logits.float() / hc_count)
    streams = residual.float().view(rows, hc_count, hidden)
    combined = (streams + block_output.float()[:, None] * gates[:, :, None]).to(
        residual.dtype
    )
    x = combined.float()
    inv_rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    normalized = x * inv_rms * (1 + norm_weight.float().view(-1, hidden))
    return combined.flatten(1), normalized.to(residual.dtype).flatten(1)
