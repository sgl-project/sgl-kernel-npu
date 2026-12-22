"""Independent Torch reference for gathered-KV sparse prefill and MXFP8 output."""

import torch


def _rotate(x, cos, sin):
    even, odd = x[..., -64:].unflatten(-1, (32, 2)).unbind(-1)
    tail = torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)
    return torch.cat((x[..., :-64], tail), dim=-1)


def fused_flash_mla_prefill(
    q,
    kv,
    indices,
    positions,
    cos_sin_cache,
    *,
    softmax_scale,
    sinks,
    topk_length,
    dead_rows,
    enable_q_norm,
    rms_norm_eps,
    n_wv_group,
):
    # Compute on CPU, including the E4M3 cast and UE8M0 bit packing.
    rows, heads, head_dim = q.shape
    group_width = heads * head_dim // n_wv_group
    query = q.cpu().float()
    shared_kv = kv.cpu()[:, 0]
    slots = indices.cpu()[:, 0].long()
    cos, sin = cos_sin_cache.cpu()[positions.cpu().long(), None].chunk(2, dim=-1)
    valid = (slots >= 0) & (slots < shared_kv.size(0))
    if topk_length is not None:
        columns = torch.arange(slots.size(1), device="cpu")
        valid &= columns < topk_length.cpu()[:, None]
    dead = ~valid.any(-1)
    if dead_rows is not None:
        dead |= dead_rows.cpu()
    slots.masked_fill_(~valid, 0)

    payload = torch.empty(
        (rows, n_wv_group, group_width), dtype=torch.uint8, device="cpu"
    )
    packed = torch.empty(
        (rows, n_wv_group, group_width // 64), dtype=torch.int16, device="cpu"
    )
    sink_logits = None if sinks is None else sinks.cpu()[None, :, None]

    # Bound the temporary gathered-KV storage for long prefill batches.
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        raw_q = query[start:end]
        cos_block, sin_block = cos[start:end], sin[start:end]
        keys = shared_kv[slots[start:end]].float()
        mask = valid[start:end]
        keys.masked_fill_(~mask[..., None], 0)
        rotated_q = _rotate(raw_q, cos_block, sin_block).bfloat16().float()
        logits = torch.bmm(rotated_q, keys.transpose(1, 2)) * softmax_scale
        if enable_q_norm:
            # FlashMLA folds the reciprocal RMS of raw Q into the logits.
            logits *= torch.rsqrt(raw_q.square().mean(-1, keepdim=True) + rms_norm_eps)
        logits.masked_fill_(~mask[:, None], -torch.inf)
        if sink_logits is not None:
            logits = torch.cat(
                (logits, sink_logits.expand(end - start, -1, -1)), dim=-1
            )
        prob = logits.softmax(-1)[..., : keys.size(1)].nan_to_num()
        output = _rotate(torch.bmm(prob, keys), cos_block, -sin_block)

        groups = output.reshape(end - start, n_wv_group, -1, 32)
        exponent = torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 448))
        quant = (
            (groups / torch.exp2(exponent[..., None]))
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        values = quant.flatten(-2).view(torch.uint8)
        scales = (exponent + 127).to(torch.uint8).view(torch.int16)
        empty = dead[start:end, None, None]
        payload[start:end] = values.masked_fill_(empty, 0)
        packed[start:end] = scales.masked_fill_(empty, 0)

    # The Ascend provider stores MN-major int16 words with a 32-byte
    # aligned token pitch and two UE8M0 exponent bytes per word.
    pitch = (rows + 15) // 16 * 16
    cols = packed.size(-1)
    out_sf = torch.empty_strided(
        packed.shape,
        (1, pitch * cols, pitch),
        dtype=torch.int16,
        device=q.device,
    )
    out_sf.copy_(packed)
    out_fp8 = payload.to(q.device).view(torch.float8_e4m3fn)
    return out_fp8, out_sf
