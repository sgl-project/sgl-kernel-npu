"""torchrun worker: native A3 MegaMoE measured and judged against the provider.

Launched by ``test_mega_moe_a3.py`` or directly::

    torchrun --standalone --nproc-per-node=8 mega_moe_a3_worker.py \
        --hidden 4096 --inter 2048 --topk 8 --tokens 6 --iters 50

The provider (``cann_ops_transformer``, the path sglang uses today) is the
authority for both value and cost: it runs first on a pristine symmetric
window, the native kernel (``ascendc_a3``) runs second, and the report holds
provider-relative error plus both per-call durations.

Two classes of check are separated on purpose:

* Invariants asserted here, with no tolerance at all: output shape/dtype,
  finiteness, inactive rows exactly zero, and ``expert_token_nums`` equal both
  to the provider's counts and to a routing histogram computed from gathered
  ids (an oracle independent of both kernels).
* Tolerances live in ``test_mega_moe_a3.py``, which reads this worker's JSON.
  Keeping them in one place stops the worker and the test from drifting apart.

Every rank builds its local experts from per-expert seeds, so all ranks hold
identical weights for a given expert id. Latency is the mean over ``--iters``
calls after warm-up, reported as the maximum over ranks, because a collective
ends when its last rank ends.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings

import torch
import torch.distributed as dist
import torch_npu

torch_npu.npu.config.allow_internal_format = True
os.environ.setdefault("HCCL_BUFFSIZE", "512")
# Selecting ``ascendc_a3`` explicitly no longer depends on this variable; it is
# still set so ``impl="auto"`` means the same thing here as in production.
os.environ.setdefault("SGL_MEGA_MOE_A3_NATIVE", "auto")

from sgl_kernel_npu.operators.moe import (  # noqa: E402
    get_symm_buffer_for_mega_moe,
    mega_moe,
)

NATIVE = "ascendc_a3"
PROVIDER = "cann_ops_transformer"

SLOT_NAMES = [
    "aiv_entry",
    "aiv_counts",
    "aiv_rows",
    "aiv_gmm1_done",
    "aiv_a2_ready",
    "aiv_gmm2_done",
    "aiv_pushed",
    "aiv_d_ready",
    "aiv_done",
    "aic_entry",
    "aic_counts",
    "aic_rows",
    "aic_gmm1_done",
    "aic_a2_ready",
    "aic_gmm2_done",
    "unused",
]

FALLBACK_MESSAGE = ".*falling back to cann_ops_transformer.*"


def progress(message):
    """Stage marker, streamed through pytest by test_mega_moe_a3.py."""

    print(
        f"[mega_moe_a3_worker rank {os.environ.get('RANK', '?')}] {message}",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="native A3 MegaMoE vs provider")
    parser.add_argument(
        "--num-experts", type=int, default=None, help="default: 18 per rank"
    )
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--inter", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=6, help="active tokens per rank")
    parser.add_argument("--capacity", type=int, default=96)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--skew",
        type=float,
        default=0.0,
        help="fraction of tokens whose top-k lands on global experts 0..7",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("full", "spread", "none"),
        default="full",
        help="row placement of the active tokens inside the capacity",
    )
    parser.add_argument("--input-mode", choices=("normal", "zero"), default="normal")
    parser.add_argument("--activation", default="swiglu")
    parser.add_argument("--clamp", type=float, default=0.0)
    parser.add_argument(
        "--activation-params",
        default="",
        help='JSON object, e.g. \'{"beta": 4.0, "linear_beta": 25.0}\'',
    )
    parser.add_argument(
        "--zero-weight-pair",
        action="store_true",
        help="set topk weight [0, 0] to zero: counted by both paths, contributes nothing",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="also compare with the torch reference (diagnostic, not the authority)",
    )
    parser.add_argument(
        "--skip-provider",
        action="store_true",
        help="accuracy/timing without the provider",
    )
    parser.add_argument("--skip-native", action="store_true", help="provider only")
    parser.add_argument(
        "--expect-fallback",
        action="store_true",
        help="the native impl is expected to delegate to the provider for this call",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="elementwise tolerance of native vs provider; 0 disables the comparison",
    )
    parser.add_argument(
        "--atol-rms",
        type=float,
        default=0.0,
        help="absolute tolerance as a fraction of the provider RMS of this case",
    )
    parser.add_argument(
        "--timing", action="store_true", help="record kernel phase cycles"
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=0,
        help="diagnostic: stop the kernel after this stage (1 entry/epoch barrier, "
        "2 counts exchanged, 3 rows dispatched, 4 GMM1 done) and print the probe row",
    )
    parser.add_argument(
        "--label", default="", help="case label carried into the JSON report"
    )
    parser.add_argument("--json-out", default="")
    return parser.parse_args()


def make_expert_weights(expert: int, hidden: int, inter: int, device):
    """Per-expert int8 weights in both layouts plus the scales the API takes."""

    generator = torch.Generator(device="cpu").manual_seed(10_000 + expert)
    w13 = torch.randint(
        -128, 128, (2 * inter, hidden), dtype=torch.int8, generator=generator
    )
    w2 = torch.randint(
        -128, 128, (hidden, inter), dtype=torch.int8, generator=generator
    )
    s13 = (torch.rand(2 * inter, generator=generator) * 0.004 + 0.001).float()
    s2 = (torch.rand(hidden, generator=generator) * 0.004 + 0.001).float()
    # The kernel computes x @ W1 with W1 = [hidden, 2 * inter] in fractal NZ, and act @ W2 with W2 = [inter, hidden].
    w1 = torch_npu.npu_format_cast(w13.t().contiguous().to(device), 29)
    w2t = torch_npu.npu_format_cast(w2.t().contiguous().to(device), 29)

    def packed(scale):
        # CANN contract: one uint64 per channel with the fp32 bits in the low word.
        return (
            (scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF)
            .view(torch.uint64)
            .to(device)
        )

    return w1, w2t, packed(s13), packed(s2), w13, w2, s13, s2


def active_rows(args):
    """Row indices that carry an active token, in ascending order."""

    if args.mask_mode == "none" or args.tokens == 0:
        return torch.zeros(0, dtype=torch.long)
    if args.mask_mode == "spread":
        stride = max(1, args.capacity // args.tokens)
        if (args.tokens - 1) * stride >= args.capacity:
            raise SystemExit(
                "--mask-mode spread needs capacity >= (tokens - 1) * stride + 1"
            )
        return torch.arange(args.tokens, dtype=torch.long) * stride
    return torch.arange(args.tokens, dtype=torch.long)


def make_routing(args, rank, rows, device):
    """Returns (topk_ids int32 [cap, K], weights fp32 [cap, K], mask int8 [cap])."""

    num_experts = args.num_experts
    cap, topk = args.capacity, args.topk
    generator = torch.Generator(device="cpu").manual_seed(7 + rank)
    ids = torch.zeros(cap, topk, dtype=torch.int32)
    weights = torch.zeros(cap, topk, dtype=torch.float32)
    mask = torch.zeros(cap, dtype=torch.int8)
    hot = torch.arange(8)
    for row in rows.tolist():
        choice = torch.randperm(num_experts, generator=generator)[:topk]
        if args.skew > 0 and torch.rand(1, generator=generator).item() < args.skew:
            choice[: min(topk, 8)] = hot[: min(topk, 8)]
        ids[row] = choice.to(torch.int32)
        weights[row] = torch.rand(topk, generator=generator) + 0.1
        mask[row] = 1
    return ids.to(device), weights.to(device), mask.to(device)


def call(impl, x, ids, weights, mask, w, buffer, kwargs):
    return mega_moe(
        x=x,
        topk_ids=ids,
        topk_weights=weights,
        l1_weights=w["w1"],
        l2_weights=w["w2"],
        sym_buffer=buffer,
        l1_weights_sf=w["s13"],
        l2_weights_sf=w["s2"],
        l1_bias=None,
        l2_bias=None,
        x_active_mask=mask,
        impl=impl,
        **kwargs,
    )


PROBE_STUCK_BASE = 1000
PROBE_AIC_COLUMN = 64


def dump_probe(stamps):
    """Prints row 15 of the kernel's stamp tensor: one value per core.

    ``1..15`` is the last stage that core reached, ``>= PROBE_STUCK_BASE`` is a
    WaitFlags call that timed out, encoded group * 256 + slot * 16 + stage.
    """

    if stamps is None:
        print("[mega_moe_a3] probe: the wrapper recorded no stamp tensor", flush=True)
        return
    row = stamps.cpu().to(torch.int64)[15].tolist()
    aiv = {c: v for c, v in enumerate(row[:PROBE_AIC_COLUMN]) if v}
    aic = {c - PROBE_AIC_COLUMN: v for c, v in enumerate(row) if c >= PROBE_AIC_COLUMN and v}
    stages = sorted({v for v in list(aiv.values()) + list(aic.values()) if v < PROBE_STUCK_BASE})
    print(
        f"[mega_moe_a3] probe stages={stages} aiv={aiv} aic={aic}",
        flush=True,
    )


def latency_us(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    dist.barrier()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def max_over_ranks(value):
    tensor = torch.tensor([value], dtype=torch.float64, device="npu")
    dist.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return float(tensor.item())


def error_metrics(actual, expected, rows):
    """Absolute and relative error over the active rows only."""

    diff = (actual.float() - expected.float()).abs()[rows]
    base = expected.float().abs()[rows]
    if diff.numel() == 0:
        return {
            "max_abs": 0.0,
            "mean_abs": 0.0,
            "max_rel": 0.0,
            "mean_rel": 0.0,
            "rel_rms": 0.0,
            "reference_rms": 0.0,
            "elements": 0,
        }
    rel = diff / base.clamp_min(1e-2)
    # A zero reference row is legitimate (an all-zero input must give an all-zero
    # output), so the ratio needs its 0/0 case named instead of returning NaN:
    # no difference means 0, any difference is infinitely large relative to it.
    numerator = float(diff.square().mean().sqrt())
    denominator = float(base.square().mean().sqrt())
    if denominator == 0.0:
        rel_rms = 0.0 if numerator == 0.0 else float("inf")
    else:
        rel_rms = numerator / denominator
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "max_rel": float(rel.max().item()),
        "mean_rel": float(rel.mean().item()),
        # Scale invariant, so one bound covers every geometry in the matrix.
        "rel_rms": rel_rms,
        "reference_rms": denominator,
        "elements": int(diff.numel()),
    }


def routing_histogram(ids, mask, num_experts, world):
    """Host per-expert pair counts from gathered routing, independent of both kernels.

    The counted set is mask-active rows with a valid id, the same set the provider
    counts: a zero routing weight still occupies a slot. Counting happens on the
    host, where ``bincount`` exists for every dtype.
    """

    flat_ids = ids.to(torch.int64)
    flat_mask = mask.to(torch.int64)
    gathered_ids = [torch.empty_like(flat_ids) for _ in range(world)]
    gathered_mask = [torch.empty_like(flat_mask) for _ in range(world)]
    dist.all_gather(gathered_ids, flat_ids)
    dist.all_gather(gathered_mask, flat_mask)
    counts = torch.zeros(num_experts, dtype=torch.int64)
    for peer_ids, peer_mask in zip(gathered_ids, gathered_mask):
        peer_ids = peer_ids.cpu()
        counted = (
            peer_mask.cpu().to(torch.bool)[:, None]
            & (peer_ids >= 0)
            & (peer_ids < num_experts)
        )
        counts += torch.bincount(peer_ids[counted], minlength=num_experts)
    return counts


def run_native(args, payload, w, buffer, kwargs):
    """One native call. A fallback to the provider is an error unless it is expected."""

    if args.expect_fallback:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call(NATIVE, **payload, w=w, buffer=buffer, kwargs=kwargs)
        fell_back = [
            str(item.message) for item in caught if "falling back" in str(item.message)
        ]
        return result, fell_back
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=FALLBACK_MESSAGE)
        result = call(NATIVE, **payload, w=w, buffer=buffer, kwargs=kwargs)
    return result, []


def check_invariants(name, result, x, active, local_experts, local_counts):
    """Checks that hold exactly, so a failure here is a bug and not a tolerance call."""

    output, counts = result
    assert (
        output.shape == x.shape
    ), f"{name}: shape {tuple(output.shape)} != {tuple(x.shape)}"
    assert output.dtype == torch.bfloat16, f"{name}: dtype {output.dtype}"
    assert torch.isfinite(output.float()).all(), f"{name}: output has NaN/Inf"
    assert (
        counts.numel() == local_experts
    ), f"{name}: counts has {counts.numel()} entries"
    torch.testing.assert_close(
        counts.reshape(-1).to(torch.int32).cpu(),
        local_counts,
        rtol=0,
        atol=0,
        msg=lambda message: f"{name}: expert_token_nums disagrees with the routing histogram: {message}",
    )
    # Exact zero, not "small": the combine must add nothing for a padded row.
    inactive = output[~active].float()
    assert torch.equal(
        inactive, torch.zeros_like(inactive)
    ), f"{name}: inactive rows are not exactly zero"


def body(args, w, buffer, kwargs, summary, device):
    world = summary["world_size"]
    rank = int(os.environ["RANK"])
    local_experts = summary["config"]["local_experts"]

    rows = active_rows(args)
    summary["config"]["active_rows"] = int(rows.numel())
    ids, weights, mask = make_routing(args, rank, rows, device)
    if args.zero_weight_pair and rows.numel():
        weights[0, 0] = 0
    generator = torch.Generator(device="cpu").manual_seed(99 + rank)
    x = (torch.randn(args.capacity, args.hidden, generator=generator) * 0.5).to(
        torch.bfloat16
    )
    if args.input_mode == "zero":
        x = torch.zeros_like(x)
    # x is built on CPU; mask already lives on the NPU. Apply the row mask on
    # the CPU copy and only then move the result, otherwise this CPU x NPU
    # multiply raises "Expected all tensors to be on the same device".
    x = (x * mask.cpu().unsqueeze(1).to(torch.bfloat16)).to(device)
    active = mask.to(torch.bool)

    expected_counts = routing_histogram(ids, mask, args.num_experts, world)
    local_counts = expected_counts[
        rank * local_experts : (rank + 1) * local_experts
    ].to(torch.int32)

    payload = {"x": x, "ids": ids, "weights": weights, "mask": mask}
    provider = None
    if not args.skip_provider:
        progress("provider call start")
        provider = call(PROVIDER, **payload, w=w, buffer=buffer, kwargs=kwargs)
        torch.npu.synchronize()
        progress("provider call done")
    native, fell_back = None, []
    if not args.skip_native:
        progress("native call start")
        started = time.monotonic()
        native, fell_back = run_native(args, payload, w, buffer, kwargs)
        # Printed before the device sync on purpose: if this line never appears the
        # host side of the call is blocked, not the kernel.
        progress(f"native op returned after {time.monotonic() - started:.3f}s")
        torch.npu.synchronize()
        progress("native call done")
        if args.timing or args.stage:
            from sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3 import (
                last_phase_cycles,
            )

            dump_probe(last_phase_cycles())
        if args.stage:
            progress(f"stage {args.stage} completed; stopping the run")
            # SystemExit is caught by torchrun's error propagation, which then
            # reports the child as failed and keeps the agent alive until its
            # own timeout. The rung has already printed what it had to say.
            os._exit(0)

    for name, result in (("provider", provider), ("native", native)):
        if result is None:
            continue
        check_invariants(name, result, x, active, local_experts, local_counts)
        summary["invariants"][name] = {
            "counts_match_histogram": True,
            "inactive_rows_zero": True,
        }

    if provider is not None and native is not None:
        same = torch.equal(
            native[1].to(torch.int64).cpu(), provider[1].to(torch.int64).cpu()
        )
        assert same, (
            "native expert_token_nums differs from the provider:",
            native[1].cpu().tolist(),
            provider[1].cpu().tolist(),
        )
        summary["invariants"]["counts_match_provider"] = True
        metrics = error_metrics(native[0], provider[0], active)
        summary["accuracy"]["native_vs_provider"] = metrics
        if args.rtol > 0 and metrics["elements"]:
            # The test owns the numbers and passes them in, so one place defines
            # what "strictly aligned with the provider" means for every case.
            torch.testing.assert_close(
                native[0].float()[active],
                provider[0].float()[active],
                rtol=args.rtol,
                atol=args.atol_rms * metrics["reference_rms"],
                equal_nan=False,
                msg=lambda message: f"native vs provider on active rows: {message}",
            )
            summary["accuracy"]["within_tolerance"] = {
                "rtol": args.rtol,
                "atol_rms": args.atol_rms,
            }

    if fell_back:
        summary["invariants"]["fell_back"] = fell_back
        assert (
            provider is not None
        ), "--expect-fallback also needs the provider to compare against"
        # The delegation returns the provider's own result, so equality is exact.
        assert torch.equal(
            native[0], provider[0]
        ), "the fallback did not return the provider result"
        summary["accuracy"]["fallback_is_exact"] = True

    if args.reference:
        from mega_moe_a3_reference import moe_layer

        ref, ref_counts = moe_layer(
            x,
            ids,
            weights,
            mask,
            w["w13"],
            w["w2i"],
            w["s13f"],
            w["s2f"],
            world,
            rank,
            args.activation,
            args.clamp,
            kwargs.get("activation_params"),
        )
        assert torch.equal(
            ref_counts.to(torch.int64).cpu(), local_counts.to(torch.int64)
        ), (
            "the torch reference's counts disagree with the routing histogram",
            ref_counts.cpu().tolist(),
            local_counts.tolist(),
        )
        if native is not None:
            summary["accuracy"]["native_vs_reference"] = error_metrics(
                native[0], ref, active
            )
        if provider is not None:
            summary["accuracy"]["provider_vs_reference"] = error_metrics(
                provider[0], ref, active
            )

    # Cost of one call per path. Both are timed the same way, after their own warm-up.
    for name, impl, result in (
        ("provider", PROVIDER, provider),
        ("native", NATIVE, native),
    ):
        if result is None:
            continue
        measured = latency_us(
            lambda impl=impl: call(impl, **payload, w=w, buffer=buffer, kwargs=kwargs),
            args.iters,
            args.warmup,
        )
        summary["performance"][f"{name}_us"] = max_over_ranks(measured)
    provider_us = summary["performance"].get("provider_us")
    native_us = summary["performance"].get("native_us")
    if provider_us and native_us:
        summary["performance"]["speedup"] = provider_us / native_us
        summary["performance"]["reduction"] = 1.0 - native_us / provider_us

    if args.timing and native is not None:
        os.environ["SGL_MEGA_MOE_A3_TIMING"] = "1"
        call(NATIVE, **payload, w=w, buffer=buffer, kwargs=kwargs)
        torch.npu.synchronize()
        from sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3 import (
            last_phase_cycles,
        )

        stamps = last_phase_cycles().cpu().to(torch.int64)
        phases = {}
        for slot, name in enumerate(SLOT_NAMES[:15]):
            row = stamps[slot]
            used = row[row != 0]
            if used.numel():
                phases[name] = {"first": int(used.min()), "last": int(used.max())}
        if phases:
            entry = min(value["first"] for value in phases.values())
            for value in phases.values():
                # The stamp clock is the core cycle counter; 1.6 GHz is the usual A3 value.
                value["first_us"] = round((value["first"] - entry) / 1.6e3, 1)
                value["last_us"] = round((value["last"] - entry) / 1.6e3, 1)
        summary["phases"] = phases


def main():
    args = parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank % torch.npu.device_count())
    device = torch.device("npu", local_rank % torch.npu.device_count())
    if args.timing or args.stage:
        os.environ["SGL_MEGA_MOE_A3_TIMING"] = "1"
    if args.stage:
        os.environ["SGL_MEGA_MOE_A3_STAGE"] = str(args.stage)
    progress(f"device set: {device}")
    torch.distributed.init_process_group("hccl")
    progress("process group initialized")

    # The CANN provider's symmetric-buffer constructor looks the HCCL
    # communicator up by name with init_comm=False, so the communicator must
    # already exist. init_process_group alone does not create it on the
    # torch_npu versions this test runs on; production callers do the same
    # explicit initialization before get_symm_buffer_for_mega_moe.
    backend = dist.group.WORLD._get_backend(device)
    if not backend.get_hccl_comm_name(rank, init_comm=True):
        raise RuntimeError("failed to initialize the MegaMoE EP communicator")
    progress("HCCL communicator initialized")

    if args.skip_native and args.skip_provider:
        raise SystemExit(
            "nothing to do: both --skip-native and --skip-provider were given"
        )
    if args.num_experts is None:
        args.num_experts = 18 * world
    if args.num_experts % world:
        raise SystemExit("--num-experts must be divisible by the world size")
    if not 0 <= args.tokens <= args.capacity:
        raise SystemExit("require 0 <= tokens <= capacity")
    if not 0 < args.topk <= args.num_experts:
        raise SystemExit("require 0 < topk <= num_experts")
    params = json.loads(args.activation_params) if args.activation_params else None
    local_experts = args.num_experts // world

    progress(f"building {local_experts} expert weights")
    experts = [
        make_expert_weights(
            rank * local_experts + local, args.hidden, args.inter, device
        )
        for local in range(local_experts)
    ]
    progress("expert weights built")
    keys = ["w1", "w2", "s13", "s2", "w13", "w2i", "s13f", "s2f"]
    w = {key: [expert[index] for expert in experts] for index, key in enumerate(keys)}

    kwargs = {"activation": args.activation}
    if args.clamp > 0:
        kwargs["activation_clamp"] = args.clamp
    if params:
        kwargs["activation_params"] = params

    progress("creating symmetric buffer")
    buffer = get_symm_buffer_for_mega_moe(
        dist.group.WORLD,
        num_experts=args.num_experts,
        num_max_tokens_per_rank=args.capacity,
        num_topk=args.topk,
        hidden=args.hidden,
        intermediate_hidden=args.inter,
        max_recv_token_num=0,
        dispatch_quant_mode=2,
        dispatch_quant_out_dtype=torch.int8,
        impl=PROVIDER,
    )
    progress(
        "symmetric buffer ready: "
        f"ccl_buffer_size={int(getattr(buffer, 'ccl_buffer_size', 0))}"
    )
    summary = {
        "schema": 1,
        "label": args.label,
        "world_size": world,
        "config": {
            "hidden": args.hidden,
            "inter": args.inter,
            "num_experts": args.num_experts,
            "local_experts": local_experts,
            "topk": args.topk,
            "tokens": args.tokens,
            "capacity": args.capacity,
            "skew": args.skew,
            "mask_mode": args.mask_mode,
            "input_mode": args.input_mode,
            "activation": args.activation,
            "clamp": args.clamp,
            "activation_params": params or {},
            "zero_weight_pair": bool(args.zero_weight_pair),
            "active_rows": 0,
            "ccl_buffer_size": int(getattr(buffer, "ccl_buffer_size", 0)),
        },
        "invariants": {},
        "accuracy": {},
        "performance": {},
    }

    failure = ""
    try:
        progress("body start")
        body(args, w, buffer, kwargs, summary, device)
        progress("body done")
    except BaseException as error:  # noqa: BLE001 - re-raised together on every rank
        failure = f"rank {rank}: {type(error).__name__}: {error}"
        traceback.print_exc()
    finally:
        torch.npu.synchronize()
        buffer.destroy()

    # Leave the collective together: one rank raising alone would hang the others.
    failed = torch.tensor([1 if failure else 0], dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
    if int(failed.item()):
        raise RuntimeError(failure or "another rank of this case failed")

    if rank == 0:
        config = summary["config"]
        print(
            "MEGA_MOE_A3_PERF label={} provider_us={} native_us={} speedup={} "
            "world={} hidden={} inter={} experts={} topk={} tokens={} capacity={} activation={}".format(
                summary["label"] or "-",
                _fmt(summary["performance"].get("provider_us")),
                _fmt(summary["performance"].get("native_us")),
                _fmt(summary["performance"].get("speedup")),
                world,
                config["hidden"],
                config["inter"],
                config["num_experts"],
                config["topk"],
                config["tokens"],
                config["capacity"],
                config["activation"],
            ),
            flush=True,
        )
        text = json.dumps(summary, indent=2)
        print(text, flush=True)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")

    dist.barrier()
    dist.destroy_process_group()


def _fmt(value):
    return "-" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    main()
