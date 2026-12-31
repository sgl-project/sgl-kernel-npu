"""Independent CPU reference for sparse paged decode and per-32 quantization."""

import torch


def _gather(cache, indices, lengths):
    # Gather only selected rows. Keep holes and padded columns out of softmax.
    width = cache.size(-1)
    slots = indices.cpu().long()
    valid = (slots >= 0) & (
        torch.arange(slots.size(1), device="cpu") < lengths.cpu()[:, None]
    )
    slots = slots.masked_fill(~valid, 0)
    rows = cache.view(torch.uint8).reshape(-1, width)[slots.to(cache.device)].cpu()
    # Padding aliases slot zero. Mask before unpacking: zero probability times NaN
    # still contaminates the value reduction.
    rows.masked_fill_(~valid[..., None], 0)
    if width == 528:
        payload = rows[..., :512].view(torch.float8_e4m3fn).float()
        # FlashMLA caps UE8M0 at 0xe0 and copies it into BF16 exponent bits.
        scales = (rows[..., 512:].clamp_max(224).int() << 23).view(torch.float32)
        return payload * scales.repeat_interleave(32, -1), valid

    # E2M1 stores even channels in the low nibble, followed by E4M3 scales.
    data = rows[..., :256]
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cpu")
    values = levels[(codes & 7).long()]
    scales = rows[..., 256:].view(torch.float8_e4m3fn).float()
    return (
        torch.where(codes >= 8, -values, values) * scales.repeat_interleave(16, -1),
        valid,
    )


def _rotate(x, cos, sin):
    a, b = x[..., -64:].unflatten(-1, (32, 2)).unbind(-1)
    tail = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1)
    return torch.cat((x[..., :-64], tail.flatten(-2)), dim=-1)


def fused_flash_mla_decode(
    q,
    k_cache,
    indices,
    topk_length,
    positions,
    cos_sin_cache,
    *,
    softmax_scale,
    sinks,
    extra_k_cache,
    extra_indices,
    extra_topk_length,
    live_rows,
    enable_q_norm,
    rms_norm_eps,
    n_wv_group
):
    kv, valid = _gather(k_cache, indices, topk_length)
    if extra_k_cache is not None:
        extra, mask = _gather(extra_k_cache, extra_indices, extra_topk_length)
        kv = torch.cat((kv, extra), dim=1)
        valid = torch.cat((valid, mask), dim=1)
    cos, sin = cos_sin_cache[positions.long()].cpu()[:, None].chunk(2, dim=-1)
    query = q.cpu().float()
    rotated = _rotate(query, cos, sin).bfloat16().float()
    logits = torch.bmm(rotated, kv.transpose(1, 2)) * softmax_scale
    if enable_q_norm:
        # The fused kernel folds the reciprocal RMS of the raw Q into QK.
        logits *= torch.rsqrt(query.square().mean(-1, keepdim=True) + rms_norm_eps)
    logits.masked_fill_(~valid[:, None], -torch.inf)
    if sinks is not None:
        logits = torch.cat(
            (logits, sinks.cpu()[None, :, None].expand(q.size(0), -1, 1)), dim=-1
        )
    prob = logits.softmax(-1)[..., : kv.size(1)].nan_to_num()
    output = _rotate(torch.bmm(prob, kv), cos, -sin)
    groups = output.reshape(q.size(0), n_wv_group, -1, 32)
    exponent = torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 448))
    quant = (
        (groups / torch.exp2(exponent[..., None]))
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    packed = (exponent + 127).to(torch.uint8).view(torch.int16)
    payload = quant.flatten(-2).view(torch.uint8)
    dead = ~valid.any(dim=-1)
    if live_rows is not None:
        dead = dead | ~live_rows.cpu()
    payload.masked_fill_(dead[:, None, None], 0)
    packed.masked_fill_(dead[:, None, None], 0)
    # Match the Ascend provider's MN-major allocation with a 32-byte leading alignment.
    rows, num_groups, cols = packed.shape
    pitch = (rows + 15) // 16 * 16
    sf = torch.empty_strided(
        (rows, num_groups, cols),
        (1, pitch * cols, pitch),
        device=q.device,
        dtype=torch.int16,
    )
    sf.copy_(packed)
    payload = payload.to(q.device).view(torch.float8_e4m3fn)
    return payload, sf
