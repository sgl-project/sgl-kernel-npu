"""CPU reference using three independent WKV projections and byte-level stores."""

import torch


def _quantize_activation(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(-1, keepdim=True)
    # CANN MX algorithm 0 uses the shared exponent minus E4M3's max exponent.
    scale = torch.exp2((torch.frexp(amax).exponent - 1 - 8).clamp(-127, 127).float())
    return (
        (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    ).flatten(-2)


def _pack(kv, gamma, cos, sin, dead, eps):
    inv = torch.rsqrt(kv.square().mean(-1, keepdim=True) + eps)
    norm = (kv * inv * gamma).bfloat16().float()
    pairs = norm[:, 448:].reshape(-1, 32, 2)
    partner = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    rope = (norm[:, 448:] * cos + partner * sin).bfloat16()
    rope[dead] = 0
    nope = norm[:, :448].reshape(-1, 7, 64)
    nope[dead] = 0
    scales = torch.exp2(
        torch.ceil(torch.log2((nope.abs().amax(-1) / 448).clamp_min(2**-22)))
    )
    fp8 = (nope / scales[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return torch.cat(
        (
            rope.view(torch.uint8),
            fp8.flatten(1).view(torch.uint8),
            scales.bfloat16().view(torch.uint8),
        ),
        dim=1,
    )


def dspark_commit_kv(x, weight, weight_scale, gamma, cos, sin, slots, caches, eps):
    if not x.size(0):
        return slots.to(torch.int32).clone()
    activations = _quantize_activation(x.cpu())
    sink = caches[0].size(0) - 1
    locations = slots.cpu().long().clone()
    dead = (locations < 0) | (locations >= sink)
    locations[dead] = sink
    for stage, cache in enumerate(caches):
        start = stage * 512
        w = (
            weight[start : start + 512]
            .view(torch.uint8)
            .cpu()
            .view(torch.float8_e4m3fn)
            .float()
        )
        exp = weight_scale[start : start + 512].view(torch.uint8).cpu().flatten(1)
        w = w * torch.exp2(exp.float() - 127).repeat_interleave(32, dim=1)
        kv = (activations @ w.T).bfloat16().float()
        encoded = _pack(
            kv,
            gamma[stage].cpu().float(),
            (cos if cos.ndim == 2 else cos[stage]).cpu().float(),
            (sin if sin.ndim == 2 else sin[stage]).cpu().float(),
            dead,
            eps,
        )
        # Scatter only the defined prefix. All invalid rows encode the same sink.
        ring = cache.cpu().clone()
        ring[locations, :590] = encoded
        cache.copy_(ring)
    return locations.to(device=x.device, dtype=torch.int32)
