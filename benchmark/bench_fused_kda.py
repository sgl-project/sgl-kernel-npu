"""Compare equal-work KDA NPU graphs. The split path uses three Triton kernels."""

import statistics

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention.kda import fused_kda, kda_target_verify


@triton.jit
def _conv(x, w, hist, ids, y, C: tl.constexpr, S: tl.constexpr):
    batch = tl.program_id(0)
    c = tl.program_id(1) * 256 + tl.arange(0, 256)
    mask = c < C
    slot = tl.load(ids + batch)
    base = hist + slot * (S + 2) * C + c
    h0 = tl.load(base, mask, 0).to(tl.float32)
    h1 = tl.load(base + C, mask, 0).to(tl.float32)
    h2 = tl.load(base + 2 * C, mask, 0).to(tl.float32)
    w0 = tl.load(w + c, mask, 0).to(tl.float32)
    w1 = tl.load(w + C + c, mask, 0).to(tl.float32)
    w2 = tl.load(w + 2 * C + c, mask, 0).to(tl.float32)
    w3 = tl.load(w + 3 * C + c, mask, 0).to(tl.float32)
    tl.store(base, h1, mask)
    tl.store(base + C, h2, mask)
    for t in range(S):
        off = (batch * S + t) * C + c
        x3 = tl.load(x + off, mask, 0).to(tl.float32)
        act = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3
        tl.store(y + off, act * tl.sigmoid(act), mask)
        tl.store(base + (2 + t) * C, x3, mask)
        h0, h1, h2 = h1, h2, x3


@triton.jit
def _norm(x, z, gamma, y):
    d = tl.arange(0, 128)
    i = tl.program_id(0) * 128 + d
    r = tl.load(x + i).to(tl.float32)
    g = tl.load(gamma + d).to(tl.float32)
    gate = tl.sigmoid(tl.load(z + i).to(tl.float32))
    tl.store(y + i, r * tl.rsqrt(tl.sum(r * r, 0) / 128.0 + 1e-5) * g * gate)


def run(batch, heads, steps, dtype, stream, kv=False):
    t, p = batch * steps, 128 * heads

    def bf(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    qkv, a, b, z = bf(t, 3 * p), bf(t, p), bf(t, heads), bf(t, p)
    weight, gamma = bf(4, 3 * p), bf(128)
    alog = torch.randn(heads, device="npu") * 0.1 - 1
    bias = torch.randn(heads, 128, device="npu") * 0.1
    ids = torch.arange(batch, dtype=torch.int32, device="npu")
    initial = torch.randn(batch, heads, 128, 128, device="npu").mul_(0.02).to(dtype)
    if kv:
        initial = initial.transpose(-1, -2)
    ssm = initial.clone()
    hist = bf(batch, steps + 2, 3 * p)
    conv = hist.clone()
    scratch = torch.empty(batch, steps, heads, 128, 128, device="npu", dtype=dtype)
    args = {}
    if steps > 1:
        args = dict(accepted=torch.ones_like(ids), dest=ids, snapshots=scratch)

    def fused():
        return fused_kda(qkv, a, b, z, weight, alog, bias, gamma, conv, ssm, ids,
                         steps=steps, **args)

    def split():
        y = torch.empty_like(qkv)
        _conv[(batch, triton.cdiv(3 * p, 256))](qkv, weight, conv, ids, y, 3 * p, steps)
        q, k, v = (x.view(1, t, heads, 128) for x in y.chunk(3, -1))
        raw = kda_target_verify(
            q=q, k=k, v=v, a=a.view(t, heads, 128), b=b, A_log=alog, dt_bias=bias,
            initial_state_source=ssm, initial_state_indices=ids,
            intermediate_states_buffer=scratch, intermediate_state_indices=ids,
            cache_steps=steps, gates_are_preactivated=False, impl="triton",
        )
        if steps == 1:
            ssm.copy_(scratch[:, 0])
        out = torch.empty_like(z)
        _norm[(t * heads,)](raw, z, gamma, out)
        return out.view(t, heads, 128)

    # Warm Triton autotune separately. Compare all mutated state after a single step.
    split()
    results = []
    for fn in (split, fused):
        ssm.copy_(initial)
        conv.copy_(hist)
        scratch.fill_(float("nan"))
        result = fn()
        results.append([result.cpu(), conv.cpu(), ssm.cpu(), scratch.cpu() if args else None])
    for i, (x, y) in enumerate(zip(*results)):
        if x is not None:
            tol = (0.008, 0, 0.001, 0.001)[i]
            torch.testing.assert_close(x.float(), y.float(), rtol=0.015 if tol else 0, atol=tol)

    repeats = 32
    graphs = []
    for fn in (split, fused):
        conv.copy_(hist)
        ssm.copy_(initial)
        graphs.append(capture(fn, stream, repeats))
    samples = [[], []]
    for i in range(17):
        for j in [i % 2, 1 - i % 2]:
            conv.copy_(hist)
            ssm.copy_(initial)
            us = measure(graphs[j][0], repeats)
            if i >= 2:
                samples[j].append(us)
    base, full = map(statistics.median, samples)
    layout = "KV" if kv else "VK"
    print(f"{batch},{heads},{steps},{dtype},{layout},{base:.3f},{full:.3f},{base/full:.3f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(812)
    print("B,H,S,state,layout,split_us,fused_us,speedup", flush=True)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for dt in (torch.bfloat16, torch.float32):
            for b, h, s in [(1, 16, 1), (4, 16, 1), (1, 16, 4), (4, 16, 4), (8, 12, 8)]:
                run(b, h, s, dt, stream)
            run(1, 16, 1, dt, stream, kv=True)
            run(1, 16, 4, dt, stream, kv=True)
