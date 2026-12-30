"""Unfused DSV4.1 reference using TorchNPU primitives."""

import torch
import torch_npu


def _rotate(tensor, cos, sin):
    tail = tensor[..., 448:].float()
    pairs = tail.unflatten(-1, (32, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return torch.cat(
        (tensor[..., :448], (tail * cos + rotated * sin).to(tensor.dtype)), dim=-1
    )


def _store_kv(swa_cache, slots, current):
    cache = swa_cache.view(-1, 512)
    indices = slots.long().flatten().clamp_min(0)
    # Keep the scatter shape fixed. Redirect out-of-range slots to row zero
    # and preserve its old value unless a padding token clears it.
    padding = torch.where((indices == 0).any(), 0, cache[0])
    indices = indices.masked_fill(indices >= cache.size(0), 0)
    values = torch.where((indices == 0)[:, None], padding, current)
    cache.index_copy_(0, indices, values)


def dsv41_mla_prolog(
    x,
    wqa,
    wqb,
    wkv,
    q_norm_weight,
    kv_norm_weight,
    cos,
    sin,
    slots,
    swa_cache,
    eps,
    wqb_scale=None,
    return_kv=True,
    dynamic_tiling=True,
):
    """Use the same logical [K, N] weights and slot convention as the Ascend C kernel."""
    rows = x.shape[0]
    if not rows:
        return (
            x.new_empty((0, wqb.shape[1] // 512, 512)),
            x.new_empty((0, 1280)),
            x.new_empty((0, 512)),
        )
    if wkv is None:
        qa, kv = (x @ wqa).split((1280, 512), dim=-1)
    else:
        qa, kv = x @ wqa, x @ wkv
    latent = torch_npu.npu_rms_norm(qa.contiguous(), q_norm_weight, epsilon=eps)[0]
    kv = torch_npu.npu_rms_norm(kv.contiguous(), kv_norm_weight, epsilon=eps)[0]
    if wqb_scale is None:
        query = latent @ wqb
    else:
        quantized, row_scale = torch_npu.npu_dynamic_quant(latent)
        query = torch_npu.npu_quant_matmul(
            quantized,
            wqb,
            wqb_scale.flatten(),
            pertoken_scale=row_scale.flatten(),
            output_dtype=x.dtype,
        )
    cos = cos.reshape(rows, 1, 64).float()
    sin = sin.reshape(rows, 1, 64).float()
    query = _rotate(query.view(rows, -1, 512), cos, sin)
    current = _rotate(kv[:, None], cos, sin)[:, 0]
    _store_kv(swa_cache, slots, current)
    return query, latent, current if return_kv else current[:0]
