"""torchrun worker: correctness and latency of the native A3 MegaMoE kernel.

Launched by ``test_mega_moe_a3.py`` or directly::

    torchrun --standalone --nproc-per-node=8 mega_moe_a3_worker.py --tokens 6 --iters 50

Each rank builds its local experts from per-expert seeds, so every rank holds
the same weights for a given expert id. The native kernel is compared with the
torch reference and, when the provider is installed, with the provider kernel.
Latency is the mean over ``--iters`` calls after warm-up, reported as the
maximum over ranks because the collective ends when the last rank ends.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import torch
import torch.distributed as dist
import torch_npu

torch_npu.npu.config.allow_internal_format = True
os.environ.setdefault("HCCL_BUFFSIZE", "512")
os.environ.setdefault("SGL_MEGA_MOE_A3_NATIVE", "auto")

from sgl_kernel_npu.operators.moe import get_symm_buffer_for_mega_moe, mega_moe  # noqa: E402
from mega_moe_a3_reference import moe_layer  # noqa: E402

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-experts", type=int, default=None, help="default: 18 per rank")
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--inter", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=6, help="active tokens per rank")
    parser.add_argument("--capacity", type=int, default=96)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--skew", type=float, default=0.0, help="fraction of pairs routed to expert 0..7")
    parser.add_argument("--activation", default="swiglu")
    parser.add_argument("--clamp", type=float, default=0.0)
    parser.add_argument("--zero-weight-pair", action="store_true",
                        help="set topk weight [0, 0] to zero: the pair is counted but contributes nothing")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--skip-provider", action="store_true")
    parser.add_argument("--timing", action="store_true", help="print kernel phase cycles")
    parser.add_argument("--json-out", default="")
    return parser.parse_args()


def make_expert_weights(expert: int, hidden: int, inter: int, device):
    generator = torch.Generator(device="cpu").manual_seed(10_000 + expert)
    w13 = torch.randint(-128, 128, (2 * inter, hidden), dtype=torch.int8, generator=generator)
    w2 = torch.randint(-128, 128, (hidden, inter), dtype=torch.int8, generator=generator)
    s13 = (torch.rand(2 * inter, generator=generator) * 0.004 + 0.001).float()
    s2 = (torch.rand(hidden, generator=generator) * 0.004 + 0.001).float()
    # The kernel computes x @ W1 with W1 = [hidden, 2 * inter] in fractal NZ, and act @ W2 with W2 = [inter, hidden].
    w1 = torch_npu.npu_format_cast(w13.t().contiguous().to(device), 29)
    w2t = torch_npu.npu_format_cast(w2.t().contiguous().to(device), 29)

    def packed(scale):
        # CANN contract: one uint64 per channel with the fp32 bits in the low word.
        return (scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).view(torch.uint64).to(device)

    return w1, w2t, packed(s13), packed(s2), w13, w2, s13, s2


def make_routing(args, rank, world, device):
    """Returns (topk_ids int32 [cap, K], weights fp32 [cap, K], mask int8 [cap])."""

    num_experts = args.num_experts
    cap, topk = args.capacity, args.topk
    generator = torch.Generator(device="cpu").manual_seed(7 + rank)
    ids = torch.arange(topk, dtype=torch.int32).expand(cap, topk).clone()
    weights = torch.zeros(cap, topk, dtype=torch.float32)
    mask = torch.zeros(cap, dtype=torch.int8)
    for token in range(args.tokens):
        hot = torch.arange(8)
        choice = torch.randperm(num_experts, generator=generator)[:topk]
        if args.skew > 0 and torch.rand(1, generator=generator).item() < args.skew:
            choice[: min(topk, 8)] = hot[: min(topk, 8)]
        ids[token] = choice.to(torch.int32)
        weights[token] = torch.rand(topk, generator=generator) + 0.1
        mask[token] = 1
    return ids.to(device), weights.to(device), mask.to(device)


def call(impl, args, x, ids, weights, mask, w, buffer, kwargs):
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


def max_over_ranks(value, world):
    tensor = torch.tensor([value], dtype=torch.float64, device="npu")
    dist.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return float(tensor.item())


def main():
    args = parse_args()
    # A silent fallback to the provider would turn every check below into a false pass.
    warnings.filterwarnings("error", message=".*falling back to cann_ops_transformer.*")
    warnings.filterwarnings("error", module="sgl_kernel_npu.operators.moe.mega_moe")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(rank % torch.npu.device_count())
    device = torch.device("npu", rank % torch.npu.device_count())
    torch.distributed.init_process_group("hccl")
    dist.all_reduce(torch.ones(1, device=device))
    if args.num_experts is None:
        args.num_experts = 18 * world
    assert args.num_experts % world == 0
    local_experts = args.num_experts // world
    kwargs = {"activation": args.activation}
    if args.clamp > 0:
        kwargs["activation_clamp"] = args.clamp

    experts = []
    for local in range(local_experts):
        experts.append(make_expert_weights(rank * local_experts + local, args.hidden, args.inter, device))
    w = {key: [expert[index] for expert in experts] for index, key in enumerate(["w1", "w2", "s13", "s2", "w13", "w2i", "s13f", "s2f"])}
    ids, weights, mask = make_routing(args, rank, world, device)
    if args.zero_weight_pair:
        weights[0, 0] = 0
    generator = torch.Generator(device="cpu").manual_seed(99 + rank)
    x = (torch.randn(args.capacity, args.hidden, generator=generator) * 0.5).to(torch.bfloat16).to(device)
    x = x * mask.unsqueeze(1).to(torch.bfloat16)

    group = dist.group.WORLD
    buffer = get_symm_buffer_for_mega_moe(
        group,
        num_experts=args.num_experts,
        num_max_tokens_per_rank=args.capacity,
        num_topk=args.topk,
        hidden=args.hidden,
        intermediate_hidden=args.inter,
        max_recv_token_num=0,
        dispatch_quant_mode=2,
        dispatch_quant_out_dtype=torch.int8,
        impl="cann_ops_transformer",
    )

    summary = {
        "world_size": world,
        "num_experts": args.num_experts,
        "topk": args.topk,
        "hidden": args.hidden,
        "inter": args.inter,
        "tokens_per_rank": args.tokens,
        "capacity": args.capacity,
        "skew": args.skew,
        "zero_weight_pair": bool(args.zero_weight_pair),
    }

    native = call("ascendc_a3", args, x, ids, weights, mask, w, buffer, kwargs)
    torch.npu.synchronize()
    dist.barrier()
    summary["ccl_buffer_size"] = int(getattr(buffer, "ccl_buffer_size", 0))

    if not args.skip_reference:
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
            None,
        )
        rows = mask.to(torch.bool)
        error = (native[0].float() - ref.float()).abs()
        rel = error[rows] / ref.float()[rows].abs().clamp_min(1e-2)
        summary["native_vs_reference"] = {
            "mean_abs_error": float(error[rows].mean().item()),
            "max_abs_error": float(error[rows].max().item()),
            "mean_rel_error": float(rel.mean().item()),
            "max_rel_error": float(rel.max().item()),
            "inactive_rows_are_zero": bool((native[0].float()[~rows].abs().max().item() if (~rows).any() else 0) == 0),
            "counts_match": bool(torch.equal(native[1].to(torch.int64).cpu(), ref_counts.to(torch.int64).cpu())),
        }
        assert summary["native_vs_reference"]["counts_match"], (native[1].cpu(), ref_counts.cpu())
        assert summary["native_vs_reference"]["mean_rel_error"] < 0.05, summary["native_vs_reference"]
        assert torch.isfinite(native[0].float()).all(), "native output has NaN/Inf"

    if not args.skip_provider:
        provider = call("cann_ops_transformer", args, x, ids, weights, mask, w, buffer, kwargs)
        torch.npu.synchronize()
        diff = (native[0].float() - provider[0].float()).abs()[mask.to(torch.bool)]
        base = provider[0].float().abs()[mask.to(torch.bool)]
        summary["native_vs_provider"] = {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "mean_rel_diff": float((diff / base.clamp_min(1e-2)).mean().item()),
        }

    summary["provider_us"] = None
    if not args.skip_provider:
        value = latency_us(lambda: call("cann_ops_transformer", args, x, ids, weights, mask, w, buffer, kwargs), args.iters, args.warmup)
        summary["provider_us"] = max_over_ranks(value, world)
    value = latency_us(lambda: call("ascendc_a3", args, x, ids, weights, mask, w, buffer, kwargs), args.iters, args.warmup)
    summary["native_us"] = max_over_ranks(value, world)
    if summary["provider_us"]:
        summary["speedup"] = summary["provider_us"] / summary["native_us"]

    if args.timing:
        # Phase stamps are written by the kernel into a tensor owned by the wrapper.
        os.environ["SGL_MEGA_MOE_A3_TIMING"] = "1"
        call("ascendc_a3", args, x, ids, weights, mask, w, buffer, kwargs)
        torch.npu.synchronize()
        from sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3 import last_phase_cycles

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

    if rank == 0:
        text = json.dumps(summary, indent=2)
        print(text)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
    torch.npu.synchronize()
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
