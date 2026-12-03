#!/usr/bin/env python3
"""
Reproducible single-operator benchmark and accuracy verification for:
  - sgl_kernel_npu.operators.matmul.softfp8_w8a16_matmul         vs torch.matmul (BF16)
  - sgl_kernel_npu.operators.matmul.softfp8_w8a16_grouped_matmul vs torch_npu.npu_grouped_matmul (BF16)

Supports both warm-cache and L2-cold (--l2-cold, 256 MB flush between iterations) timing,
accuracy checks (atol=1e-2, rtol=1e-2 against FP32 golden reference), and JSON export.

Example usage:
  python3 benchmark/softfp8/bench_softfp8_ops.py --out-json results_warm.json
  python3 benchmark/softfp8/bench_softfp8_ops.py --l2-cold --out-json results_cold.json
"""

import argparse
import json
import math

import sgl_kernel_npu  # noqa: F401
import torch
import torch_npu
from sgl_kernel_npu.operators.matmul import (
    softfp8_w8a16_grouped_matmul,
    softfp8_w8a16_matmul,
)

BLOCK_SIZE = 128


def make_fp8_weight_and_scale(shape, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_f32 = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5
    w_fp8 = w_f32.to(torch.float8_e4m3fn)
    w_u8 = w_fp8.view(torch.uint8).to("npu").contiguous()
    if len(shape) == 2:
        k, n = shape
        sc = (
            torch.rand(
                (math.ceil(k / BLOCK_SIZE), math.ceil(n / BLOCK_SIZE)),
                generator=gen,
                dtype=torch.float32,
            )
            + 1e-3
        )
    else:
        g, k, n = shape
        sc = (
            torch.rand(
                (g, math.ceil(k / BLOCK_SIZE), math.ceil(n / BLOCK_SIZE)),
                generator=gen,
                dtype=torch.float32,
            )
            + 1e-3
        )
    return w_fp8, w_u8, sc.to("npu").contiguous()


def dequant_golden_2d(w_fp8, scale_cpu, k, n):
    w_f32 = w_fp8.float()
    sc_exp = scale_cpu.repeat_interleave(BLOCK_SIZE, dim=0).repeat_interleave(
        BLOCK_SIZE, dim=1
    )[:k, :n]
    return (w_f32 * sc_exp).to(torch.bfloat16)


def dequant_golden_3d(w_fp8, scale_cpu, k, n):
    w_f32 = w_fp8.float()
    sc_exp = scale_cpu.repeat_interleave(BLOCK_SIZE, dim=1).repeat_interleave(
        BLOCK_SIZE, dim=2
    )[:, :k, :n]
    return (w_f32 * sc_exp).to(torch.bfloat16)


def bench_npu(fn, warmup=10, iters=50, flush_buf=None):
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.fill_(1)
        fn()
    torch.npu.synchronize()

    if flush_buf is None:
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        times_us = []
        for _ in range(iters):
            start.record()
            fn()
            end.record()
            torch.npu.synchronize()
            times_us.append(start.elapsed_time(end) * 1000.0)
    else:
        times_us = []
        for _ in range(iters):
            flush_buf.fill_(1)
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.npu.synchronize()
            times_us.append(start.elapsed_time(end) * 1000.0)
    times_us.sort()
    return times_us[len(times_us) // 2]


def check_accuracy_mm(a_npu, w_fp8, sc_npu, out_npu):
    k, n = w_fp8.shape
    w_deq = dequant_golden_2d(w_fp8, sc_npu.cpu(), k, n).to("npu")
    ref = torch.matmul(a_npu, w_deq)
    ok = torch.allclose(out_npu.float(), ref.float(), atol=1e-2, rtol=1e-2)
    max_diff = (out_npu.float() - ref.float()).abs().max().item()
    return ok, max_diff


def check_accuracy_gmm(a_npu, w_fp8, sc_npu, group_sizes, out_npu):
    g, k, n = w_fp8.shape
    w_deq = dequant_golden_3d(w_fp8, sc_npu.cpu(), k, n).to("npu")
    gl = torch.cumsum(torch.tensor(group_sizes, dtype=torch.int64, device="npu"), 0)
    ref = torch_npu.npu_grouped_matmul(
        [a_npu], [w_deq], group_list=gl, split_item=2, group_type=0, group_list_type=0
    )[0]
    ok = torch.allclose(out_npu.float(), ref.float(), atol=1e-2, rtol=1e-2)
    max_diff = (out_npu.float() - ref.float()).abs().max().item()
    return ok, max_diff


MM_CASES = [
    ("decode_m1_4096", 1, 4096, 4096),
    ("decode_m1_7168", 1, 7168, 7168),
    ("decode_m4_7168", 4, 7168, 7168),
    ("decode_m8_14336_4096", 8, 14336, 4096),
    ("decode_m16_2112_7168", 16, 2112, 7168),
    ("decode_m16_14336_4096", 16, 14336, 4096),
    ("decode_m32_28672_7168", 32, 28672, 7168),
    ("decode_m64_4096_4096", 64, 4096, 4096),
    ("prefill_m128_4096", 128, 4096, 4096),
    ("prefill_m256_6144", 256, 6144, 6144),
    ("prefill_m512_7168", 512, 7168, 7168),
    ("prefill_m1024_2112_7168", 1024, 2112, 7168),
    ("prefill_m1024_7168_7168", 1024, 7168, 7168),
    ("prefill_m2048_18944_3584", 2048, 18944, 3584),
    ("prefill_m2048_3584_18944", 2048, 3584, 18944),
    ("prefill_m4096_6144_2112", 4096, 6144, 2112),
    ("prefill_m4096_4096_4096", 4096, 4096, 4096),
    ("tail_m333_2560_2560", 333, 2560, 2560),
]

GMM_CASES = [
    ("gmm_dec_g8_m4_4096", [4] * 8, 4096, 4096),
    ("gmm_dec_g16_m8_4096", [8] * 16, 4096, 4096),
    ("gmm_dec_g32_m8_4096_7168", [8] * 32, 4096, 7168),
    ("gmm_dec_g32_m16_2048_7168", [16] * 32, 2048, 7168),
    ("gmm_dec_qwen3_g128_m4_1536_2048", [4] * 128, 1536, 2048),
    ("gmm_dec_qwen3_g128_m4_2048_768", [4] * 128, 2048, 768),
    ("gmm_pre_g8_m256_4096", [256] * 8, 4096, 4096),
    ("gmm_pre_g16_m256_4096_2048", [256] * 16, 4096, 2048),
    ("gmm_pre_g32_m128_4096_7168", [128] * 32, 4096, 7168),
    ("gmm_pre_qwen3_g128_m64_1536_2048", [64] * 128, 1536, 2048),
    ("gmm_pre_qwen3_g128_m64_2048_768", [64] * 128, 2048, 768),
    ("gmm_skew_g16_m2048_4096", [768, 512, 256, 128] + [32] * 12, 4096, 4096),
    ("gmm_skew_g32_m4096_4096_7168", [1024, 1024, 512] + [54] * 28 + [48], 4096, 7168),
    ("gmm_skew_g32_m512_4096_7168", [128, 128, 64, 64] + [4] * 28 + [16], 4096, 7168),
    (
        "gmm_skew0_g32_m2048_4096",
        [512, 512, 256, 256, 128, 128, 128, 128] + [0] * 24,
        4096,
        4096,
    ),
    (
        "gmm_skew0_qwen3_g128_m2048",
        [256, 256, 128, 128, 64, 64, 64, 64] + [16] * 64 + [0] * 56,
        1536,
        2048,
    ),
]


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark softfp8_w8a16_matmul and softfp8_w8a16_grouped_matmul vs BF16"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--l2-cold",
        action="store_true",
        help="Flush 256 MB L2 cache buffer between iterations to measure HBM-cold latency",
    )
    parser.add_argument("--skip-acc", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(0)
    flush_buf = (
        torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device="npu")
        if args.l2_cold
        else None
    )
    iters = min(args.iters, 20) if args.l2_cold else args.iters
    warmup = min(args.warmup, 3) if args.l2_cold else args.warmup

    results = {
        "device": torch.npu.get_device_name(0),
        "l2_cold": args.l2_cold,
        "matmul": [],
        "grouped_matmul": [],
    }

    print(
        f"\nDevice: {results['device']} | mode: {'L2-cold (256MB flush)' if args.l2_cold else 'L2-warm'}"
    )
    print("=" * 118)
    print(
        f"{'MM Case':28s} {'(M,N,K)':20s} {'BF16(us)':>9s} {'FP8(us)':>9s} {'%BF16':>7s} {'BF16 TF':>8s} {'FP8 TF':>8s} {'FP8 BW':>8s} {'Acc':>8s}"
    )
    print("-" * 118)

    for name, m, n, k in MM_CASES:
        a = torch.randn((m, k), dtype=torch.bfloat16, device="npu")
        w_bf16 = torch.randn((k, n), dtype=torch.bfloat16, device="npu")
        w_fp8, w_u8, sc = make_fp8_weight_and_scale((k, n), seed=m + n + k)

        t_bf16 = bench_npu(
            lambda: torch.matmul(a, w_bf16),
            warmup=warmup,
            iters=iters,
            flush_buf=flush_buf,
        )
        t_fp8 = bench_npu(
            lambda: softfp8_w8a16_matmul(a, w_u8, sc, "bf16"),
            warmup=warmup,
            iters=iters,
            flush_buf=flush_buf,
        )

        acc_str = "skip"
        acc_ok = True
        if not args.skip_acc and m * n <= 32_000_000 and k * n <= 80_000_000:
            out = softfp8_w8a16_matmul(a, w_u8, sc, "bf16")
            acc_ok, max_diff = check_accuracy_mm(a, w_fp8, sc, out)
            acc_str = "PASS" if acc_ok else f"FAIL({max_diff:.2g})"

        flops = 2.0 * m * n * k
        bf16_tf = flops / (t_bf16 * 1e6)
        fp8_tf = flops / (t_fp8 * 1e6)
        fp8_bytes = (m * k * 2) + (k * n * 1) + (m * n * 2)
        fp8_bw = fp8_bytes / (t_fp8 * 1e3)
        pct = 100.0 * t_bf16 / t_fp8
        print(
            f"{name:28s} {f'({m},{n},{k})':20s} {t_bf16:9.1f} {t_fp8:9.1f} {pct:6.1f}% {bf16_tf:8.2f} {fp8_tf:8.2f} {fp8_bw:7.1f}G {acc_str:>8s}"
        )
        results["matmul"].append(
            {
                "name": name,
                "m": m,
                "n": n,
                "k": k,
                "bf16_us": round(t_bf16, 2),
                "fp8_us": round(t_fp8, 2),
                "pct_bf16": round(pct, 2),
                "bf16_tflops": round(bf16_tf, 2),
                "fp8_tflops": round(fp8_tf, 2),
                "fp8_bw_gbs": round(fp8_bw, 2),
                "acc_ok": acc_ok,
            }
        )
        del a, w_bf16, w_fp8, w_u8, sc
        torch.npu.empty_cache()

    print("\n" + "=" * 124)
    print(
        f"{'GMM Case':34s} {'(G,M,N,K)':22s} {'BF16(us)':>9s} {'FP8(us)':>9s} {'%BF16':>7s} {'BF16 TF':>8s} {'FP8 TF':>8s} {'FP8 BW':>8s} {'Acc':>8s}"
    )
    print("-" * 124)

    for name, gs, n, k in GMM_CASES:
        g = len(gs)
        m = sum(gs)
        a = torch.randn((m, k), dtype=torch.bfloat16, device="npu")
        gl = torch.cumsum(torch.tensor(gs, dtype=torch.int64, device="npu"), 0)
        w_bf16 = torch.randn((g, k, n), dtype=torch.bfloat16, device="npu")
        w_fp8, w_u8, sc = make_fp8_weight_and_scale((g, k, n), seed=g + m + n)

        t_bf16 = bench_npu(
            lambda: torch_npu.npu_grouped_matmul(
                [a],
                [w_bf16],
                group_list=gl,
                split_item=2,
                group_type=0,
                group_list_type=0,
            )[0],
            warmup=warmup,
            iters=iters,
            flush_buf=flush_buf,
        )
        t_fp8 = bench_npu(
            lambda: softfp8_w8a16_grouped_matmul(a, w_u8, sc, gl, "bf16"),
            warmup=warmup,
            iters=iters,
            flush_buf=flush_buf,
        )

        acc_str = "skip"
        acc_ok = True
        if not args.skip_acc and g * k * n <= 450_000_000:
            out = softfp8_w8a16_grouped_matmul(a, w_u8, sc, gl, "bf16")
            acc_ok, max_diff = check_accuracy_gmm(a, w_fp8, sc, gs, out)
            acc_str = "PASS" if acc_ok else f"FAIL({max_diff:.2g})"

        flops = 2.0 * m * n * k
        bf16_tf = flops / (t_bf16 * 1e6)
        fp8_tf = flops / (t_fp8 * 1e6)
        active_g = sum(1 for x in gs if x > 0)
        fp8_bytes = (m * k * 2) + (active_g * k * n * 1) + (m * n * 2)
        fp8_bw = fp8_bytes / (t_fp8 * 1e3)
        pct = 100.0 * t_bf16 / t_fp8
        print(
            f"{name:34s} {f'({g},{m},{n},{k})':22s} {t_bf16:9.1f} {t_fp8:9.1f} {pct:6.1f}% {bf16_tf:8.2f} {fp8_tf:8.2f} {fp8_bw:7.1f}G {acc_str:>8s}"
        )
        results["grouped_matmul"].append(
            {
                "name": name,
                "g": g,
                "m": m,
                "n": n,
                "k": k,
                "bf16_us": round(t_bf16, 2),
                "fp8_us": round(t_fp8, 2),
                "pct_bf16": round(pct, 2),
                "bf16_tflops": round(bf16_tf, 2),
                "fp8_tflops": round(fp8_tf, 2),
                "fp8_bw_gbs": round(fp8_bw, 2),
                "acc_ok": acc_ok,
            }
        )
        del a, gl, w_bf16, w_fp8, w_u8, sc
        torch.npu.empty_cache()

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.out_json}")


if __name__ == "__main__":
    main()
