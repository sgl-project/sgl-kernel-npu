#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare split TorchNPU MLA Prolog V3 with packed AscendC on a single NPU.

Example: python bench_ascendc_prolog.py --profile ds glm --modes 0 1 2 3 --csv prolog.csv
Times are median NPU event intervals per call. By default an ACL graph contains
multiple invocations to amortize host dispatch. Use --eager to include eager dispatch gaps.
"""

import argparse
import csv
import json
import statistics
import sys
import traceback
from functools import partial
from pathlib import Path

PROFILES = {"ds": (7168, 1536, 128), "glm": (6144, 2048, 192)}
PAGE, LATENT, ROTARY = 128, 512, 64
FILL = -37.0
LABELS = ("query", "rope", "norm", "norm_scale", "cache")
SCALES = (
    "dequant_scale_x",
    "dequant_scale_w_dq",
    "dequant_scale_w_uq_qr",
    "dequant_scale_w_dkv_kr",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", nargs="+", choices=PROFILES, default=["glm"])
    parser.add_argument(
        "--modes",
        nargs="+",
        type=int,
        choices=range(4),
        default=list(range(4)),
        help="0 BF16, 1 BF16 with INT8 UQ/QR, 2 INT8, 3 MXFP8",
    )
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64, 128]
    )
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--iters",
        "--loops",
        type=int,
        default=10,
        help="Graph replays or eager calls per round",
    )
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--unroll", type=int, default=16, help="Invocations in each ACL graph"
    )
    parser.add_argument("--csv", type=Path, default=Path("bench_ascendc_prolog.csv"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--baseline-only", action="store_true", help="Skip loading sgl_kernel_npu."
    )
    args = parser.parse_args()
    if (
        min(args.heads, args.rounds, args.iters, args.unroll, *args.tokens) < 1
        or min(args.warmup, args.device) < 0
    ):
        parser.error(
            "heads, rounds, iters, unroll and tokens must be positive; warmup and device must be nonnegative"
        )
    return args


def projection(matrix, mode, *, activation=False, exponent=0):
    if mode == 3:
        n, k = matrix.shape if activation else matrix.T.shape
        raw = torch.full((n, k // 32), 127 + exponent, dtype=torch.uint8)
        data, scale = (
            matrix.to(torch.float8_e4m3fn),
            raw.view(torch.float8_e8m0fnu).npu(),
        )
    else:
        if not activation:
            matrix.mul_(matrix.shape[0] ** -0.5)
        if mode:
            factor = (
                matrix.abs()
                .amax(1 if activation else 0, keepdim=True)
                .clamp_min_(1e-8)
                .div_(127)
            )
            data, scale = (
                matrix.div_(factor).round_().clamp_(-127, 127).to(torch.int8),
                factor.npu(),
            )
        else:
            data, scale = matrix.to(torch.bfloat16), None
    data = data.npu()
    return (data if activation else torch_npu.npu_format_cast(data, 29)), scale


def make_weights(profile, mode, heads, seed):
    hidden, rank, dim = PROFILES[profile]
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cpu")

    common_mode = mode if mode >= 2 else 0
    dq, sdq = projection(rand(hidden, rank), common_mode, exponent=-6)
    uq, suq = projection(rand(rank, heads * (dim + ROTARY)), mode, exponent=-5)
    kv, skv = projection(rand(hidden, LATENT + ROTARY), common_mode, exponent=-6)
    uk = rand(heads, dim, LATENT).mul_(dim**-0.5).to(torch.bfloat16).npu()
    cq = rand(rank).mul_(0.05).add_(1).to(torch.bfloat16).npu()
    ckv = rand(LATENT).mul_(0.05).add_(1).to(torch.bfloat16).npu()
    return (dq, uq, uk, kv, cq, ckv), (sdq, suq, skv)


def make_case(profile, mode, tokens, seed, weights, packed):
    pages = (tokens + PAGE - 1) // PAGE + 2
    edges = [PAGE - 1, PAGE, 0, pages * PAGE - 1]
    others = [i for i in range(pages * PAGE) if i not in edges]
    slots = (edges + list(reversed(others[::2])) + others[1::2])[:tokens]
    index = torch.tensor(slots, dtype=torch.int64, device="npu")
    rng = torch.Generator(device="cpu").manual_seed(seed + tokens)
    x = torch.randn((tokens, PROFILES[profile][0]), generator=rng, device="cpu")
    x, sx = projection(x, mode if mode >= 2 else 0, activation=True)
    phase = (17 + 3 * torch.arange(tokens, dtype=torch.float32))[:, None]
    phase = (phase * (10000.0 ** (-torch.arange(0, ROTARY, 2) / ROTARY))).repeat(1, 2)
    args = (x, *weights[0], phase.sin().bfloat16().npu(), phase.cos().bfloat16().npu())
    scales = (sx, *weights[1])

    def cache(width):
        return torch.full(
            (pages, PAGE, 1, width), FILL, dtype=torch.bfloat16, device="npu"
        )

    kv, kr = cache(LATENT), cache(ROTARY)
    split = partial(
        torch_npu.npu_mla_prolog_v3,
        *args,
        kv,
        kr,
        cache_index=index,
        cache_mode="PA_BSND",
        query_norm_flag=True,
        weight_quant_mode=mode,
        kv_cache_quant_mode=0,
        query_quant_mode=0,
        ckvkr_repo_mode=0,
        quant_scale_repo_mode=0,
        **{k: v for k, v in zip(SCALES, scales) if v is not None},
    )
    calls = {"split": split}
    merged = None
    if packed is not None:
        merged = cache(LATENT + ROTARY)
        calls["packed"] = partial(packed, *args, merged, index, *scales)
    return calls, (kv, kr, merged), slots


def check(calls, caches, slots, mode, row):
    kv, kr, merged = caches
    result = calls["split"]()
    ref = [
        result[0],
        result[1],
        result[3],
        result[4] if mode else None,
        torch.cat((kv.cpu(), kr.cpu()), dim=-1),
    ]
    active = torch.zeros(ref[-1].shape[0] * PAGE, dtype=torch.bool)
    active[slots] = True
    rows = ref[-1].reshape(-1, LATENT + ROTARY)
    if (rows[~active] != FILL).any() or (rows[active] == FILL).all(dim=-1).any():
        raise AssertionError(
            "split cache changed outside slots or missed an active slot"
        )
    actual = (*calls["packed"](), merged) if merged is not None else None
    bad = []
    for i, (name, expected) in enumerate(zip(LABELS, ref)):
        if name == "norm_scale" and mode == 0:
            continue
        a = expected.cpu().contiguous()
        row[name + "_spec"] = f"{a.dtype}{list(a.shape)}"
        if not torch.isfinite(a.float()).all():
            bad.append(f"nonfinite split {name}")
        if actual is None:
            continue
        b = actual[i].cpu().contiguous()
        if a.shape != b.shape or a.dtype != b.dtype:
            bad.append(f"{name}: split {a.shape}/{a.dtype}, packed {b.shape}/{b.dtype}")
            continue
        different = int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
        row[name + "_diff_bytes"] = different
        row[name + "_max_abs"] = float((a.float() - b.float()).abs().max())
        if different:
            bad.append(f"{name}: {different} differing bytes")
    if bad:
        raise AssertionError(", ".join(bad))


def capture(call, count):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(count):
            output = call()

    # The graph stores device addresses. Retain the partial and its tensor
    # arguments even if the caller keeps only the replay callback.
    def replay(_inputs=call):
        graph.replay()
        return output

    return replay


def measure(calls, args, row, caches, slots, mode):
    names = list(calls)
    samples = {name: [] for name in names}
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(args.warmup):
        for call in calls.values():
            call()
    torch.npu.synchronize()
    if not args.eager:
        calls = {name: capture(fn, args.unroll) for name, fn in calls.items()}
        for buf in caches:
            if buf is not None:
                buf.fill_(FILL)
        check(calls, caches, slots, mode, row)
        for _ in range(3):
            for call in calls.values():
                call()
    start.record()
    end.record()
    torch.npu.synchronize()
    for r in range(args.rounds):
        for name in names if r % 2 == 0 else names[::-1]:
            call = calls[name]
            start.record()
            for _ in range(args.iters):
                call()
            end.record()
            torch.npu.synchronize()
            count = args.iters if args.eager else args.iters * args.unroll
            samples[name].append(start.elapsed_time(end) * 1000 / count)
    for name, times in samples.items():
        row[name + "_us"] = round(statistics.median(times), 5)
        row[name + "_samples_us"] = json.dumps([round(x, 5) for x in times])
    if "packed" in samples:
        row["delta_us"] = round(row["packed_us"] - row["split_us"], 5)
        row["latency_reduction_pct"] = round(
            100 * (1 - row["packed_us"] / row["split_us"]), 3
        )


def run(args, packed, stream):
    params = (
        "device",
        "heads",
        "seed",
        "warmup",
        "rounds",
        "iters",
        "eager",
        "unroll",
        "check_only",
        "baseline_only",
    )
    fields = [
        "profile",
        "mode",
        "tokens",
        *params,
        "status",
        "split_us",
        "packed_us",
        "delta_us",
        "latency_reduction_pct",
        "split_samples_us",
        "packed_samples_us",
    ]
    fields.extend(
        name + suffix
        for name in LABELS
        for suffix in ("_spec", "_diff_bytes", "_max_abs")
    )
    writer = csv.DictWriter(stream, fieldnames=[*fields, "error"])
    writer.writeheader()
    failures = 0
    for profile in args.profile:
        for mode in args.modes:
            weights = None
            for tokens in args.tokens:
                row = dict(
                    profile=profile,
                    mode=mode,
                    tokens=tokens,
                    **{k: getattr(args, k) for k in params},
                )
                try:
                    if weights is None:
                        weights = make_weights(profile, mode, args.heads, args.seed)
                    calls, caches, slots = make_case(
                        profile, mode, tokens, args.seed, weights, packed
                    )
                    check(calls, caches, slots, mode, row)
                    if not args.check_only:
                        measure(calls, args, row, caches, slots, mode)
                    row["status"] = "BASELINE" if args.baseline_only else "PASS"
                except Exception as exc:
                    failures += 1
                    row.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
                    traceback.print_exc()
                writer.writerow(row)
                stream.flush()
                print(
                    f"{profile} mode={mode} H={args.heads} T={tokens} {row['status']} "
                    f"split={row.get('split_us', '-')}us packed={row.get('packed_us', '-')}us "
                    f"latency_reduction={row.get('latency_reduction_pct', '-')}%",
                    flush=True,
                )
    return int(bool(failures))


def main():
    global torch, torch_npu
    args = parse_args()
    packed = None
    if not args.baseline_only:
        import sgl_kernel_npu  # noqa: F401
        from sgl_kernel_npu.operators.attention import packed_mla_prolog

        packed = packed_mla_prolog
    import torch
    import torch_npu

    torch.set_num_threads(2)
    torch.npu.set_device(args.device)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.csv.open("w", newline="", encoding="utf-8") as stream,
        torch.inference_mode(),
    ):
        return run(args, packed, stream)


if __name__ == "__main__":
    sys.exit(main())
