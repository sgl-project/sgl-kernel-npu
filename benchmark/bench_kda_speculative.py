"""Paired dense KV verification and all-layer commit benchmarks on 950DT."""

import csv
import statistics
import sys

import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention.kda import commit_kda
from sgl_kernel_npu.operators.mamba import conv_state_rollback, move_intermediate_cache_kda
from test_fused_kda import case, reference


def paired(row, calls, reset, stream, writer, repeats=16):
    graphs, samples = [], [[], []]
    for fn in calls:
        reset()
        graphs.append(capture(fn, stream, repeats))
    for i in range(17):
        for j in (i % 2, 1 - i % 2):
            reset()
            us = measure(graphs[j][0], repeats)
            if i >= 2:
                samples[j].append(us)
    for i, pair in enumerate(zip(*samples)):
        writer.writerow((*row, i, *pair))
    old, new = map(statistics.median, samples)
    print(*row, f"{old:.3f}", f"{new:.3f}", f"{old/new:.3f}", sep=",", flush=True)


def bench(batch, heads, steps, bf, stream, writer, audit):
    cpu, d = case(batch, heads, steps, bf, True, -5.)
    cpu["indices"].copy_(torch.arange(batch).flip(0) + 1)
    cpu["dest"].copy_(torch.arange(batch))
    cpu["accepted"].fill_(steps)
    for k in ("indices", "dest", "accepted"):
        d[k].copy_(cpu[k])
    keys = ("qkv", "a", "beta", "z", "conv_weight", "A_log", "dt_bias", "norm_weight",
            "conv_state", "state", "indices", "accepted")
    args = tuple(d[k] for k in keys)
    hist = d["conv_state"].clone()
    vk = d["snapshots"]
    kv = torch.empty_like(vk).transpose(-1, -2)
    kv.fill_(-3.)
    meta = (d["dest"], steps, 128**-0.5, -5., 1e-6, 1e-5)

    def baseline():
        return torch.ops.kda_base.fused_kda(*args, vk, *meta)

    def candidate():
        return torch.ops.cce.fused_kda(*args, kv, *meta)

    def reset():
        d["conv_state"].copy_(hist)

    row = (batch, heads, steps, "BF16" if bf else "FP32")
    # Keep the pure CPU reference and an independent cross-check that uses
    # separate NPU primitives only at the SiLU rounding boundary.
    def device_silu(x):
        xu = x.npu()
        return (xu / (1.0 + torch.exp(-xu))).cpu()

    cross = {**cpu, "conv_state": cpu["conv_state"].clone(),
             "snapshots": cpu["snapshots"].clone()}
    reference(cross, silu=device_silu)
    ref = reference(cpu)
    results = []
    for fn, buf in ((baseline, vk), (candidate, kv)):
        reset()
        out = fn().cpu()
        snap_cpu = buf.cpu()
        torch.testing.assert_close(out, ref, rtol=0.015, atol=0.008)
        torch.testing.assert_close(d["conv_state"].cpu(), cpu["conv_state"], rtol=0, atol=0)
        torch.testing.assert_close(d["state"].cpu(), cpu["state"], rtol=0, atol=0)
        results.append((out, snap_cpu))
    # Compare layouts directly and record CPU differences independently.
    # Near BF16 SiLU midpoints the original and candidate can both differ
    # from the CPU reference. Do not discard those samples.
    rtol, atol = (0.01, 1e-3) if bf else (1e-4, 1e-5)
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0.015, atol=0.008)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=rtol, atol=atol)
    for tag, (out, snap_cpu) in zip(("baseline", "candidate"), results):
        mismatch = ~torch.isclose(snap_cpu, cpu["snapshots"], rtol=rtol, atol=atol)
        if tag == "baseline":
            original_mask = mismatch
        elif (mismatch & ~original_mask).any():
            raise AssertionError("candidate introduced new CPU outliers")
        torch.testing.assert_close(snap_cpu, cross["snapshots"], rtol=rtol, atol=atol)
        audit.writerow((*row, tag, (out.float() - ref.float()).abs().max().item(),
                        (snap_cpu.float() - cpu["snapshots"].float()).abs().max().item(),
                        mismatch.sum().item(), mismatch.numel()))
    paired(("verify", 1, *row), (baseline, candidate), reset, stream, writer)

    # SGLang's all-layer commit uses zero-based accepted positions. Keep
    # snapshot data identical across layouts, independent of recurrence error.
    layers = 4
    dst, src = d["indices"].int(), d["dest"]
    last = torch.arange(batch, device="npu", dtype=torch.int32) % steps
    snap = vk.unsqueeze(0).repeat(layers, 1, 1, 1, 1, 1)
    trans = snap.transpose(-1, -2).contiguous().transpose(-1, -2)
    state = d["state"].unsqueeze(0).repeat(layers, 1, 1, 1, 1).transpose(-1, -2)
    h0 = hist.unsqueeze(0).repeat(layers, 1, 1, 1)
    h = h0.clone()
    marker = torch.empty(1, device="npu")

    def split():
        move_intermediate_cache_kda(state, snap, dst, src, last)
        conv_state_rollback(h, dst, last, steps)
        return marker

    def fused():
        commit_kda(h, state, trans, dst, src, last)
        return marker

    def restore():
        h.copy_(h0)
        state.zero_()

    restore()
    split()
    expected = h.cpu(), state.cpu()
    restore()
    fused()
    torch.testing.assert_close((h.cpu(), state.cpu()), expected, rtol=0, atol=0)
    paired(("commit", layers, *row), (split, fused), restore, stream, writer, repeats=8)


if __name__ == "__main__":
    torch.ops.load_library(sys.argv[1])
    stream = torch.npu.Stream()
    fields = "stage,layers,B,H,S,state"
    print(fields + ",base_us,new_us,speedup", flush=True)
    with torch.npu.stream(stream), open(sys.argv[2], "w", newline="") as f, open(
        sys.argv[3], "w", newline=""
    ) as log:
        audit = csv.writer(log, lineterminator="\n")
        audit.writerow("B,H,S,state,version,max_out_abs,max_snap_abs,snap_outside_tol,elements".split(","))
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow((fields + ",round,base_us,new_us").split(","))
        for bf in (True, False):
            for b, heads, steps in ((1, 16, 4), (4, 16, 4), (4, 12, 6), (8, 12, 8)):
                bench(b, heads, steps, bf, stream, writer, audit)
