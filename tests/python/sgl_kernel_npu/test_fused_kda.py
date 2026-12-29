"""End-to-end checks against independent CPU operations, including cache writes."""

import pytest
import torch
import torch.nn.functional as F

from sgl_kernel_npu.operators.attention.kda import fused_kda

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.cce, "fused_kda"), reason="requires arch35 cce_fused_kda"
)


def case(batch, heads, steps, bf16, kv, lower):
    torch.manual_seed(317 + batch + steps)
    t, p, slots = batch * steps, heads * 128, batch + 2
    dtype = torch.bfloat16 if bf16 else torch.float32

    def bf(*shape):
        return torch.randn(*shape).bfloat16()

    ids = torch.arange(batch, dtype=torch.int64).flip(0) + 1
    if batch > 2:
        ids[-1] = -1
    state = (torch.randn(slots, heads, 128, 128) * 0.02).to(dtype)
    kw = dict(
        qkv=bf(t, 3 * p), a=bf(t, p), beta=bf(t, heads), z=bf(t, p),
        conv_weight=bf(4, 3 * p), A_log=torch.randn(heads) * 0.1 - 1,
        dt_bias=torch.randn(p) * 0.1, norm_weight=bf(128),
        conv_state=bf(slots, steps + 2, 3 * p), state=state, indices=ids,
        steps=steps, lower_bound=lower, l2_eps=1e-6 if lower else 1e-12,
    )
    if steps > 1:
        dest = torch.arange(batch, dtype=torch.int32) + 1
        if batch > 2:
            dest[1] = -1
        kw.update(
            accepted=torch.linspace(steps, 0, batch).int(),
            dest=dest,
            snapshots=torch.full((slots, steps, heads, 128, 128), -3.0, dtype=dtype),
        )
    device = {k: v.npu() if torch.is_tensor(v) else v for k, v in kw.items()}
    # Row-packed views with nontrivial token stride.
    packed = torch.cat([device[k] for k in ("qkv", "beta", "a", "z")], dim=1)
    device.update(zip(("qkv", "beta", "a", "z"), packed.split([3 * p, heads, p, p], 1)))
    if kv:
        device["state"] = state.transpose(-1, -2).contiguous().npu().transpose(-1, -2)
    return kw, device


def rounded_silu(x):
    # Evaluate in double before rounding to the FP32 accumulator. In the
    # replay fixture one value is within 1 FP32 ulp of a BF16 midpoint.
    return F.silu(x.double()).float()


def reference(kw, silu=F.silu):
    steps, ids = kw["steps"], kw["indices"]
    h = kw["A_log"].numel()
    out = torch.zeros(len(ids) * steps, h, 128, dtype=torch.bfloat16)
    for i, slot in enumerate(ids.tolist()):
        if slot < 0:
            continue
        start = max(0, int(kw["accepted"][i]) - 1) if "accepted" in kw else 0
        hist = kw["conv_state"][slot, start:start + 3]
        seq = torch.cat((hist, kw["qkv"][i * steps:(i + 1) * steps]))
        kw["conv_state"][slot].copy_(seq[1:])
        state = kw["state"][slot].float().clone()
        for s in range(steps):
            t = i * steps + s
            x = (seq[s:s + 4].float() * kw["conv_weight"].float()).sum(0)
            q, k, v = silu(x).bfloat16().float().view(3, h, 128)
            q = q * torch.rsqrt(q.square().sum(-1, True) + kw["l2_eps"]) * 128**-0.5
            k = k * torch.rsqrt(k.square().sum(-1, True) + kw["l2_eps"])
            a = (kw["a"][t].float() + kw["dt_bias"]).view(h, 128)
            w = kw["A_log"].exp()[:, None]
            lower = kw["lower_bound"]
            g = lower * (w * a).sigmoid() if lower else -w * F.softplus(a)
            state = state * g.exp()[:, None, :]
            delta = (v - (state * k[:, None, :]).sum(-1)) * kw["beta"][t].float().sigmoid()[:, None]
            state = state + delta[..., None] * k[:, None, :]
            r = (state * q[:, None, :]).sum(-1).bfloat16().float()
            r = r * torch.rsqrt(r.square().mean(-1, True) + 1e-5)
            out[t] = r * kw["norm_weight"].float() * kw["z"][t].float().view(h, 128).sigmoid()
            if "dest" not in kw:
                kw["state"][slot].copy_(state)
            elif kw["dest"][i] >= 0:
                kw["snapshots"][kw["dest"][i], s].copy_(state)
    return out


def check(kw, device, result, silu=F.silu):
    ref = reference(kw, silu)
    torch.testing.assert_close(result.cpu(), ref, rtol=0.015, atol=0.008)
    torch.testing.assert_close(device["conv_state"].cpu(), kw["conv_state"], rtol=0, atol=0)
    for name in ("state", "snapshots"):
        if name not in kw:
            continue
        exact = name == "state" and "snapshots" in kw
        bf = kw[name].dtype == torch.bfloat16
        torch.testing.assert_close(
            device[name].cpu(), kw[name],
            rtol=0 if exact else (0.01 if bf else 1e-4),
            atol=0 if exact else (1e-3 if bf else 1e-5),
        )


@pytest.mark.parametrize("bf16", [True, False])
@pytest.mark.parametrize("kv", [False, True])
@pytest.mark.parametrize("batch,heads,steps,lower", [(1, 16, 1, None), (6, 12, 1, -5.0),
                                                    (4, 16, 4, None), (3, 6, 8, -5.0)])
def test_complete_kda(bf16, kv, batch, heads, steps, lower):
    kw, device = case(batch, heads, steps, bf16, kv, lower)
    check(kw, device, fused_kda(**device))


@pytest.mark.parametrize("bf16,kv,lower", [(True, False, -5.0), (True, True, -5.0),
                                           (False, True, None)])
def test_replay(bf16, kv, lower):
    kw, device = case(4, 16, 1, bf16, kv, lower)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        fused_kda(**device)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            out = fused_kda(**device)
        for key in ("state", "conv_state"):
            device[key].copy_(kw[key])
        for _ in range(3):
            kw["indices"] = kw["indices"].roll(1)
            device["indices"].copy_(kw["indices"])
            graph.replay()
            stream.synchronize()
            check(kw, device, out)


def test_invalid():
    _, kw = case(1, 16, 1, True, False, None)
    with pytest.raises(RuntimeError, match="history"):
        fused_kda(**{**kw, "conv_state": kw["conv_state"][:, :2]})
    with pytest.raises(RuntimeError, match="verify"):
        fused_kda(**kw, dest=torch.zeros(1, dtype=torch.int32, device="npu"))
    with pytest.raises(ValueError):
        fused_kda(**{**kw, "lower_bound": 1.0})


@pytest.mark.parametrize("bf16,kv_snapshots", [(True, False), (True, True), (False, True), (False, False)])
def test_verify_replay_refreshes_metadata(bf16, kv_snapshots):
    kw, device = case(4, 12, 4, bf16, True, -5.0)
    if kv_snapshots:
        device["snapshots"] = device["snapshots"].transpose(-1, -2)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        fused_kda(**device)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            out = fused_kda(**device)
        device["conv_state"].copy_(kw["conv_state"])
        for n in range(3):
            kw["accepted"] = torch.tensor([n, 4 - n, 1, 0], dtype=torch.int32)
            kw["dest"] = kw["dest"].roll(1)
            kw["snapshots"].fill_(-3.0)
            for key in ("accepted", "dest", "snapshots"):
                device[key].copy_(kw[key])
            graph.replay()
            stream.synchronize()
            check(kw, device, out, silu=F.silu if bf16 else rounded_silu)


@pytest.mark.parametrize("bf16", [True, False])
@pytest.mark.parametrize("steps", [1, 2, 6, 8])
def test_kv_snapshots(bf16, steps):
    kw, device = case(6, 12, steps, bf16, True, None)
    if steps == 1:
        kw.update(accepted=torch.ones(6, dtype=torch.int32),
                  dest=torch.arange(6, dtype=torch.int32),
                  snapshots=torch.full((8, 1, 12, 128, 128), -3., dtype=kw["state"].dtype))
        for name in ("accepted", "dest", "snapshots"):
            device[name] = kw[name].npu()
    device["snapshots"] = device["snapshots"].transpose(-1, -2)
    check(kw, device, fused_kda(**device))


def test_reject_mixed_snapshot_layout():
    _, device = case(2, 12, 4, True, False, None)
    device["snapshots"] = device["snapshots"].transpose(-1, -2)
    with pytest.raises(RuntimeError, match="snapshots"):
        fused_kda(**device)
