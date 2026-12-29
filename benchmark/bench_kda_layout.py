"""Paired device-graph decode benchmark. See build_cce_compare.sh for base.so."""

import csv
import statistics
import sys

import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from test_fused_kda import case, check


def bench(batch, heads, bf16, kv, lower, stream, writer, repeats=32):
    cpu, dev = case(batch, heads, 1, bf16, kv, lower)
    # Keep all slots active, including the padding slot used by the tests.
    cpu["indices"].copy_(torch.arange(batch).flip(0) + 1)
    dev["indices"].copy_(cpu["indices"])
    keys = ("qkv", "a", "beta", "z", "conv_weight", "A_log", "dt_bias", "norm_weight",
            "conv_state", "state", "indices")
    args = tuple(dev[k] for k in keys) + (None, None, None, 1, 128**-0.5, lower or 0.,
                                          dev["l2_eps"], 1e-5)
    initial = {k: dev[k].clone() for k in ("state", "conv_state")}

    def reset():
        for k, v in initial.items():
            dev[k].copy_(v)

    graphs = []
    for namespace in (torch.ops.kda_base, torch.ops.cce):
        reset()
        out = namespace.fused_kda(*args)
        check({**cpu, **{k: cpu[k].clone() for k in initial}}, dev, out)
        reset()
        graphs.append(capture(lambda: namespace.fused_kda(*args), stream, repeats))
    samples = [[], []]
    for i in range(17):
        for j in (i % 2, 1 - i % 2):
            reset()
            us = measure(graphs[j][0], repeats)
            if i >= 2:
                samples[j].append(us)
    old, new = map(statistics.median, samples)
    row = (batch, heads, "BF16" if bf16 else "FP32", "KV" if kv else "VK", lower or 0.)
    for i, pair in enumerate(zip(*samples)):
        writer.writerow((*row, i, *pair))
    print(*row, f"{old:.3f}", f"{new:.3f}", f"{old/new:.3f}", sep=",", flush=True)


if __name__ == "__main__":
    torch.ops.load_library(sys.argv[1])
    stream = torch.npu.Stream()
    print("B,H,state,physical,lower,base_us,new_us,speedup", flush=True)
    with torch.npu.stream(stream), open(sys.argv[2], "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("B,H,state,physical,lower,round,base_us,new_us".split(","))
        for bf in (True, False):
            for b, h, lo in [(1, 16, None), (4, 16, None), (8, 12, -5.), (1, 12, -5.)]:
                for kv in (True, False):
                    bench(b, h, bf, kv, lo, stream, writer)
