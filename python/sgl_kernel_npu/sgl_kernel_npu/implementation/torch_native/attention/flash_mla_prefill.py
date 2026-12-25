"""Independent Torch reference for FlashMLA sparse and fused prefill."""

from typing import Optional

import torch


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x[..., -64:].unflatten(-1, (32, 2)).unbind(-1)
    tail = torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)
    return torch.cat((x[..., :-64], tail), dim=-1)


def flash_mla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    *,
    softmax_scale: float,
    sinks: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    head_dim_v: int = 512,
) -> torch.Tensor:
    rows, heads, _ = q.shape
    query = q.cpu().float()
    shared_kv = kv.cpu()[:, 0]
    slots = indices.cpu()[:, 0].long()
    valid = (slots >= 0) & (slots < shared_kv.size(0))
    if topk_length is not None:
        cols = torch.arange(slots.size(1), device="cpu")
        valid &= cols < topk_length.cpu().reshape(-1, 1)
    slots = slots.masked_fill(~valid, 0)
    sink_logits = None if sinks is None else sinks.cpu().float()[None, :, None]

    out = torch.zeros((rows, heads, head_dim_v), dtype=torch.bfloat16, device="cpu")
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        keys = shared_kv[slots[start:end]].float()
        mask = valid[start:end]
        keys.masked_fill_(~mask[..., None], 0)
        logits = torch.bmm(query[start:end], keys.transpose(1, 2)) * softmax_scale
        logits.masked_fill_(~mask[:, None], -torch.inf)
        if sink_logits is not None:
            logits = torch.cat(
                (logits, sink_logits.expand(end - start, -1, -1)), dim=-1
            )
        prob = logits.softmax(-1)[..., : keys.size(1)].nan_to_num()
        out[start:end] = torch.bmm(prob, keys[..., :head_dim_v]).to(torch.bfloat16)
    return out.to(q.device)


def fused_flash_mla_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    softmax_scale: float,
    sinks: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    dead_rows: Optional[torch.Tensor] = None,
    enable_q_norm: bool = False,
    rms_norm_eps: float = 0.0,
    n_wv_group: int = 8,
    head_dim_v: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, heads, head_dim = q.shape
    group_width = heads * head_dim_v // n_wv_group
    query = q.cpu().float()
    shared_kv = kv.cpu()[:, 0]
    slots = indices.cpu()[:, 0].long()
    cos, sin = cos_sin_cache.cpu()[positions.cpu().long(), None].chunk(2, dim=-1)
    valid = (slots >= 0) & (slots < shared_kv.size(0))
    if topk_length is not None:
        cols = torch.arange(slots.size(1), device="cpu")
        valid &= cols < topk_length.cpu().reshape(-1, 1)
    dead = ~valid.any(-1)
    if dead_rows is not None:
        dead |= dead_rows.cpu().reshape(-1)
    slots = slots.masked_fill(~valid, 0)

    payload = torch.empty(
        (rows, n_wv_group, group_width), dtype=torch.uint8, device="cpu"
    )
    packed = torch.empty(
        (rows, n_wv_group, group_width // 64), dtype=torch.int16, device="cpu"
    )
    sink_logits = None if sinks is None else sinks.cpu().float()[None, :, None]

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
            logits *= torch.rsqrt(raw_q.square().mean(-1, keepdim=True) + rms_norm_eps)
        logits.masked_fill_(~mask[:, None], -torch.inf)
        if sink_logits is not None:
            logits = torch.cat(
                (logits, sink_logits.expand(end - start, -1, -1)), dim=-1
            )
        prob = logits.softmax(-1)[..., : keys.size(1)].nan_to_num()
        output = _rotate(torch.bmm(prob, keys[..., :head_dim_v]), cos_block, -sin_block)

        groups = output.reshape(end - start, n_wv_group, -1, 32)
        exponent = torch.ceil(
            torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 448.0)
        )
        quant = (
            (groups / torch.exp2(exponent[..., None]))
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        values = quant.flatten(-2).view(torch.uint8)
        scales = (exponent + 127).to(torch.uint8).view(torch.int16)
        empty = dead[start:end, None, None]
        payload[start:end] = values.masked_fill(empty, 0)
        packed[start:end] = scales.masked_fill(empty, 0)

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
