"""Independent PyTorch reference for packed index Q/K normalization and RoPE."""

import torch

_HEAD_DIM = 128
_ROPE_DIM = 64
_HALF_ROPE_DIM = _ROPE_DIM // 2


def split_qk_gemma_rmsnorm_rope_pos_cache(
    input_tensor: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
):
    """Return an FP32-math oracle with the production BF16 cast boundaries."""
    values = input_tensor.reshape(-1, 2, _HEAD_DIM).float()
    reciprocal_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    weights = torch.stack((q_weight, k_weight)).float()
    normalized = (values * reciprocal_rms * weights).to(torch.bfloat16)

    indices = positions.to(torch.int32).long().clamp(0, cos_sin_cache.shape[0] - 1)
    cache = cos_sin_cache.index_select(0, indices).float()
    cos, sin = cache.split(_HALF_ROPE_DIM, dim=-1)

    outputs = []
    for head in normalized.unbind(dim=1):
        first, second = head[:, :_ROPE_DIM].float().chunk(2, dim=-1)
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin), dim=-1
        ).to(torch.bfloat16)
        outputs.append(torch.cat((rotated, head[:, _ROPE_DIM:]), dim=-1))
    return outputs[0].contiguous(), outputs[1].contiguous()
