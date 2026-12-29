"""Compare experimental 950DT Cube-to-UB prefill with MM + CCE. B1, start 0."""

import argparse
import csv
import ctypes
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_kda_verify import measure
from bench_mhc_post import capture
from sgl_kernel_npu.operators.attention import dsk_compressor


def load_launcher(path):
    lib = ctypes.CDLL(path)
    if hasattr(lib, "launch_local"):
        launch = lib.launch_local
        launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p]
        launch.restype = ctypes.c_int
        # Retain one 4 KiB scratch per captured launcher, outside timing.
        partials = torch.empty(64, 16, dtype=torch.float32, device="npu")
        return lambda *params: launch(partials.data_ptr(), *params)
    launch = lib.launch_prefill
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


def single_tile(length):
    """Frozen from the seed-624 sweep. Always execute a single kernel, even on losses."""
    if length <= 1024:
        return ("tiny", "short", "mid", "joined", "tile80", "tile96", "tile112", "single")[length // 128 - 1]
    if length <= 1280:
        return "tile80"
    if length in (1408, 1536, 2176, 2304):
        return "tile96"
    if length in (1664, 1792, 2432, 2560, 2688, 3200, 3328, 3456, 3584,
                  4224, 4352, 4480, 5248, 5376, 6272):
        return "tile112"
    return "single"


def balanced_tile(length):
    # K64 allows M>128 in one L0A bank. Keep jobs near a multiple of
    # eight (four N fragments per job across 32 paired Cube groups).
    if length in (1152, 2176, 2304, 4608, 5760, 6528, 6656):
        return "tall144"
    if length in (1280, 2432, 2560, 6272, 6400, 7296, 7424, 7552, 7680):
        return "tall160"
    if length in (1408, 5504, 5632):
        return "tall176"
    if length in (1536, 1664, 3200, 3328):
        return "tall208"
    if length in (1920, 3712, 3840):
        return "tall240"
    return single_tile(length)


# Experimental 950DT fallback. Exclude tiles with <1.01x median speedup
# or fewer than 36/45 paired wins on either validation pass.
FALLBACK = frozenset((
    1152, 1280, 1408, 1920, 2176, 2304, 2432, 3200, 4608, 5504,
    5632, 5760, 6400, 6528, 6656, 7296, 7424, 7552, 7680,
))


def bench(length, launch, stream, writer, path=None):
    x = torch.randn(1, length, 5120, dtype=torch.bfloat16, device="npu")
    w = torch.randn(1024, 5120, dtype=torch.bfloat16, device="npu") * 0.01
    if args.nz_weight:
        w_cube = w.view(2, 4, 128, 20, 16, 16).permute(1, 3, 0, 4, 2, 5).contiguous()
    elif args.contiguous_weight:
        w_cube = w.view(2, 4, 128, 20, 256).permute(1, 3, 0, 2, 4).contiguous()
    elif args.pair:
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

    def fused(launch=launch):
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
    paths = [split, fused]
    if args.compare_tuned and length <= compare_limit:
        paths.append(lambda: fused(tiles[previous_tile(length)]))
        samples.append([])
    for fn in paths:
        graph, result = capture(fn, stream, 4)
        cache.fill_(float("nan"))
        result.fill_(float("nan"))
        graph.replay()
        stream.synchronize()
        torch.testing.assert_close(result.cpu(), out, rtol=0.02, atol=0.004)
        torch.testing.assert_close(cache.cpu(), expected, rtol=1e-4, atol=2e-5)
        if args.check_mutation:
            # The captured graph must consume new values at the same pointers.
            x.neg_()
            changed = split().cpu()
            updated = cache.cpu()
            result.fill_(float("nan"))
            cache.fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(result.cpu(), changed, rtol=0.02, atol=0.004)
            torch.testing.assert_close(cache.cpu(), updated, rtol=1e-4, atol=2e-5)
            x.neg_()
        graphs.append(graph)
    for i in range(17):
        for offset in range(len(paths)):
            j = (i + offset) % len(paths)
            us = measure(graphs[j], 4)
            if i >= 2:
                samples[j].append(us)
    for i, pair in enumerate(zip(*samples)):
        previous = (pair[-1],) if args.compare_tuned and len(pair) == 2 else ()
        writer.writerow((length, i, *pair, *previous))
    base, mix = map(statistics.median, samples[:2])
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
    parser.add_argument("--nz-weight", action="store_true")
    parser.add_argument("--contiguous-weight", action="store_true")
    parser.add_argument("--guarded", action="store_true", help="Keep MM+CCE on marginal or slower lengths")
    parser.add_argument("--check-mutation", action="store_true", help="Check a second replay with negated X")
    parser.add_argument("--compare-tuned", action="store_true",
                        help="Also time the previous short tiles. Reuse mix_us for unchanged lengths.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--local-rms", action="store_true", help="Keep short pools in UB and compare against --dma")
    modes.add_argument("--dma", action="store_true", help="Paired ND-to-NZ and MTE2 wait; compare against --mini")
    modes.add_argument("--mini", action="store_true", help="Specialize S128/256; compare against --compact")
    modes.add_argument("--compact", action="store_true", help="Use interleaved L1 panels for S <= 1024")
    modes.add_argument("--tuned", action="store_true",
                       help="Select single-launch variants including K64 tall tiles, no baseline fallback")
    modes.add_argument("--schedule", action="store_true",
                       help="Pass a directory containing v<mode>/mix.so instead of one library")
    for name in ("packed", "reuse2", "reuse4", "m128", "overlap", "pair", "dual", "dual96", "dual64",
                 "balance", "chain", "wide", "stripe", "narrow", "single", "single64", "joined", "short", "tiny",
                 "tile80", "tile96", "tile112", "mid"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if (args.nz_weight or args.contiguous_weight) and (not args.single or (args.nz_weight and args.contiguous_weight)):
        parser.error("choose one fixed weight layout with --single")
    choose = balanced_tile if args.tuned else single_tile

    def compact_tile(n):
        return f"zip{n}" if n <= 1024 else balanced_tile(n)

    def mini_tile(n):
        return f"mini{n}" if n <= 256 else compact_tile(n)

    compare_limit = 256 if args.mini or args.dma else 1024
    previous_tile = mini_tile if args.dma else (compact_tile if args.mini else balanced_tile)
    if args.local_rms:
        compare_limit = 256
        previous_tile = lambda n: f"dma{n}"
        choose = lambda n: f"local{n}" if n <= 256 else compact_tile(n)
        args.tuned = True
    elif args.dma or args.mini or args.compact:
        choose = mini_tile if args.mini else compact_tile
        if args.dma:
            choose = lambda n: f"dma{n}" if n <= 256 else compact_tile(n)
        args.tuned = True
    elif args.compare_tuned:
        parser.error("--compare-tuned requires --compact, --mini, --dma or --local-rms")
    if args.guarded and not args.schedule:
        parser.error("--guarded requires --schedule")
    args.schedule = args.schedule or args.tuned
    if args.route and not args.stripe:
        parser.error("--route expects the --stripe library as the first argument")
    if args.short or args.tiny:
        args.lengths = args.lengths or [128, 256, 384, 512]
        if any(n % 128 or n > 2048 for n in args.lengths):
            parser.error("short tiles require multiples of 128 through 2048")
    balanced = (args.schedule or args.balance or args.chain or args.wide or args.stripe or args.narrow
                or args.single or args.single64 or args.joined or args.mid
                or args.tile80 or args.tile96 or args.tile112)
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
    launch = None if args.schedule else load_launcher(args.library)
    tiles = {mode: load_launcher(str(Path(args.library) / ("v" + mode) / "mix.so"))
             for mode in sorted({choose(n) for n in lengths})} if args.schedule else {}
    if args.compare_tuned:
        for mode in sorted({previous_tile(n) for n in lengths if n <= compare_limit}):
            tiles[mode] = load_launcher(str(Path(args.library) / ("v" + mode) / "mix.so"))
    narrow = load_launcher(args.route) if args.route else None
    print("S,max_output_abs,max_cache_abs,mm_cce_us,mix_us,speedup,projection_TF_s"
          + (",path" if args.route or args.schedule else ""), flush=True)
    with torch.npu.stream(stream), open(args.samples, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["S", "round", "mm_cce_us", "mix_us"] + (["previous_us"] if args.compare_tuned else []))
        for length in lengths:
            path, fn = select_path(length, launch, narrow) if args.route else (None, launch)
            if args.schedule:
                path = choose(length)
                fn = tiles[path]
                if args.guarded and length in FALLBACK:
                    path, fn = "mm_cce", None
            bench(length, fn, stream, writer, path)
