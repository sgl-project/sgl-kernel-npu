"""Interleave independently linked KDA device objects on the same stream.

Use kernel-only shared libraries, without the torch adapter. Inputs and
strides come from test_fused_kda. The launch ABI is fused_kda.h.
"""
import argparse
import csv
import ctypes as ct
import sys

import torch
import torch_npu  # noqa: F401

from bench_kda_verify import measure
from bench_mhc_post import capture
from test_fused_kda import case


class Config(ct.Structure):
    _fields_ = [("flags", ct.c_int32 * 8), ("sizes", ct.c_int64 * 9), ("params", ct.c_float * 4)]


def load(path):
    fn = ct.CDLL(path).cce_launch_fused_kda
    fn.argtypes = [ct.c_void_p] * 15 + [Config, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def compare(stream, old, new, batch, heads, writer):
    _, x = case(batch, heads, 1, True, True, -5.)
    x["indices"] = torch.arange(batch, dtype=torch.int32, device="npu")
    slots = batch + 2
    shared = [x[k] for k in ("qkv", "a", "beta", "z", "conv_weight", "A_log", "dt_bias", "norm_weight")]
    strides = [t.stride(0) for t in shared[:4]]
    # Keep the tensor storage alive across all timed graph replays.
    keep, graphs = [], []
    for fn, mode in ((old, "lane"), (new, "full"), (new, "narrow"), (new, "bf16"), (new, "fp32")):
        hist, state = x["conv_state"].clone(), x["state"].clone()
        if mode == "fp32":
            state = state.float()
        bits = mode not in ("bf16", "fp32")
        side = torch.zeros(slots, heads, 8192, dtype=torch.uint8, device="npu") if bits else None
        mask = None
        if mode in ("full", "narrow"):
            mask = torch.full((slots,), int(mode == "narrow"), device="npu", dtype=torch.int32)
        out = torch.empty(batch, heads, 128, device="npu", dtype=torch.bfloat16)
        assert state.stride(2) == 1 and state.stride(3) == 128
        cfg = Config((batch, heads, 1, int(mode != "fp32"), 1, 0, 0, 0),
                     (slots, 0, *strides, hist.stride(0), state.stride(0), 8192 if bits else 0),
                     (128**-0.5, -5., 1e-6, 1e-5))
        args = shared + [hist, state, x["indices"], None, side, mask, out]
        pointers = [t.data_ptr() if t is not None else None for t in args]

        def launch():
            status = fn(*pointers, cfg, stream.npu_stream)
            if status:
                raise RuntimeError(f"launch failed {status}")
            return out

        graph, _ = capture(launch, stream, 16)
        assert torch.isfinite(out).all()
        keep.append((hist, state, side, out, mask))
        graphs.append(graph)

    def check():
        for left, right in zip(keep[0][:4], keep[1][:4]):
            torch.testing.assert_close(left.cpu(), right.cpu(), rtol=0, atol=0)
        assert not torch.equal(keep[1][2].cpu(), keep[2][2].cpu())

    check()
    for i in range(55):
        values = [0.] * len(graphs)
        for j in range(len(graphs)):
            k = (i + j) % len(graphs)
            values[k] = measure(graphs[k], 16)
        if i >= 5:
            writer.writerow((batch, heads, i - 5, *values))
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lane")
    parser.add_argument("stage")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("batch", "heads", "round", "lane_us", "full_us", "narrow_us", "bf16_us", "fp32_us"))
    stream = torch.npu.Stream()
    old, new = load(args.lane), load(args.stage)
    with torch.npu.stream(stream):
        for batch in (1, 8):
            for heads in (64, 96):
                compare(stream, old, new, batch, heads, writer)
