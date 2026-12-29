"""Compare experimental 950DT Cube-to-UB prefill with MM + CCE. B1, start 0."""

import argparse
import csv
import ctypes
import statistics

import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention import dsk_compressor


def load_launcher(path):
    launch = ctypes.CDLL(path).launch_prefill
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def select_path(length, stripe, narrow):
    # Only promote sizes with three independent sets of paired samples.
    if length == 512:
        return "narrow", narrow
    if length in range(1024, 8193, 1024):
        return "stripe", stripe
    return "mm_cce", None


def bench(length, launch, stream, writer, path=None):
    x = torch.randn(1, length, 5120, dtype=torch.bfloat16, device="npu")
    w = torch.randn(1024, 5120, dtype=torch.bfloat16, device="npu") * 0.01
    if args.pair:
        w_cube = w.view(2, 4, 128, 5120).transpose(0, 1).contiguous()
    elif args.packed:
        w_cube = w.view(1024, 40, 128).transpose(0, 1).contiguous()
    else:
        w_cube = w
    gamma = torch.randn(512, dtype=torch.bfloat16, device="npu")
    zero = torch.zeros(1, dtype=torch.int32, device="npu")
    cache = torch.zeros(1, 8, 1024, dtype=torch.float32, device="npu")
    y = torch.empty(1, length // 2, 512, dtype=torch.bfloat16, device="npu")

    def split():
        return dsk_compressor(x, w, cache, zero, zero, gamma)

    def fused():
        if launch is None:
            return split()
        status = launch(x.data_ptr(), w_cube.data_ptr(), gamma.data_ptr(), cache.data_ptr(),
                        y.data_ptr(), length, stream.npu_stream)
        if status:
            raise RuntimeError(f"launch failed {status}")
        return y

    out = split().cpu()
    expected = cache.cpu()
    cache.fill_(float("nan"))
    actual = fused().cpu()
    dy = (actual.float() - out.float()).abs().max().item()
    dc = (cache.cpu() - expected).abs().max().item()
    torch.testing.assert_close(cache.cpu(), expected, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(actual, out, rtol=0.02, atol=0.004)
    graphs, samples = [], [[], []]
    for fn in (split, fused):
        graph, result = capture(fn, stream, 4)
        cache.fill_(float("nan"))
        result.fill_(float("nan"))
        graph.replay()
        stream.synchronize()
        torch.testing.assert_close(result.cpu(), out, rtol=0.02, atol=0.004)
        torch.testing.assert_close(cache.cpu(), expected, rtol=1e-4, atol=2e-5)
        graphs.append(graph)
    for i in range(17):
        for j in (i % 2, 1 - i % 2):
            us = measure(graphs[j], 4)
            if i >= 2:
                samples[j].append(us)
    for i, pair in enumerate(zip(*samples)):
        writer.writerow((length, i, *pair))
    base, mix = map(statistics.median, samples)
    print(length, dy, dc, f"{base:.3f}", f"{mix:.3f}", f"{base/mix:.3f}",
          f"{2*length*5120*1024/(mix*1e6):.3f}", *([path] if path else []), sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("samples")
    parser.add_argument("--route", metavar="NARROW_SO",
                        help="With --stripe, use the measured shape allowlist and MM+CCE fallback")
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--lengths", type=int, nargs="+")
    modes = parser.add_mutually_exclusive_group()
    for name in ("packed", "reuse2", "reuse4", "m128", "overlap", "pair", "dual", "dual96", "dual64",
                 "balance", "chain", "wide", "stripe", "narrow"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.route and not args.stripe:
        parser.error("--route expects the --stripe library as the first argument")
    balanced = args.balance or args.chain or args.wide or args.stripe or args.narrow
    multiple = 128 if args.m128 or args.overlap or args.pair or args.dual or balanced else 64
    if args.dual96:
        multiple = 96
    if balanced and args.lengths is None:
        args.lengths = [2048, 4096, 6144, 8192]
    lengths = args.lengths or ((96, 3072, 6144) if args.dual96 else (multiple, 2048, 8192))
    if any(n < multiple or n > 8192 or n % multiple for n in lengths):
        parser.error(f"lengths must be multiples of {multiple} through 8192")
    torch.manual_seed(args.seed)
    stream = torch.npu.Stream()
    launch = load_launcher(args.library)
    narrow = load_launcher(args.route) if args.route else None
    print("S,max_output_abs,max_cache_abs,mm_cce_us,mix_us,speedup,projection_TF_s"
          + (",path" if args.route else ""), flush=True)
    with torch.npu.stream(stream), open(args.samples, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["S", "round", "mm_cce_us", "mix_us"])
        for length in lengths:
            path, fn = select_path(length, launch, narrow) if args.route else (None, launch)
            bench(length, fn, stream, writer, path)
