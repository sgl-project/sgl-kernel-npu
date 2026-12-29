"""Isolated decode replay. Requires KDA_RESIDUAL=1 and test_fused_kda on PYTHONPATH."""
import csv
import argparse
import sys
import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from test_fused_kda import case
from sgl_kernel_npu.operators.attention.kda import fused_kda


def bench(stream, writer, batch, heads, variants, rounding=None):
    _, inputs = case(batch, heads, 1, True, True, -5.)
    inputs["indices"] = torch.arange(batch, device="npu", dtype=torch.int32)
    graphs = []
    for bits in variants:
        kw = dict(inputs, conv_state=inputs["conv_state"].clone(), state=inputs["state"].clone())
        if bits == 16:
            kw["state"] = kw["state"].float()
        elif bits == -2:
            kw["dither"] = True
        elif bits == -1:
            kw["state"] = kw["state"].half()
        elif bits:
            kw["residual"] = torch.zeros((batch + 2, heads, 2048 * bits), dtype=torch.uint8, device="npu")
            if bits == 4 and rounding:
                kw["narrow"] = torch.full((batch + 2,), int(rounding == "narrow"),
                                          dtype=torch.int32, device="npu")
        graph, out = capture(lambda: fused_kda(**kw, impl="cce"), stream, 16)
        assert torch.isfinite(out).all()
        graphs.append((graph, kw, out))
    for i in range(24):
        us = [0.] * len(graphs)
        for j in range(len(graphs)):
            k = (i + j) % len(graphs)
            us[k] = measure(graphs[k][0], 16)
        if i >= 4:
            writer.writerow((batch, heads, i - 4, *us))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-wave", action="store_true", help="Only measure B1 H64 BF16/R4/FP32")
    parser.add_argument("--rounding", choices=["full", "narrow"], help="Include graph-resident R4 slot flags")
    args = parser.parse_args()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        writer = csv.writer(sys.stdout, lineterminator="\n")
        names = {0: "bf16_us", 2: "r2_us", 4: "r4_us", 16: "fp32_us", -1: "fp16_us", -2: "dither_us"}
        experimental = "residual" in str(torch.ops.cce.fused_kda.default._schema)
        variants = tuple(names) if experimental else (0, 16)
        if args.single_wave:
            if not experimental:
                parser.error("--single-wave requires R4 support")
            variants = (0, 4, 16)
        writer.writerow(("batch", "heads", "round", *(names[k] for k in variants)))
        for batch in ((1,) if args.single_wave else (1, 8)):
            for heads in ((64,) if args.single_wave else (64, 96)):
                bench(stream, writer, batch, heads, variants, args.rounding)
