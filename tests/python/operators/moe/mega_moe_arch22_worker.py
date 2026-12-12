"""torchrun worker comparing impl='ascendc' (vendored upstream) vs impl='cann_ops_transformer' (old path)."""

import argparse
import faulthandler
import json
import os
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch_npu
except ImportError as exc:  # pragma: no cover - exercised only on non-NPU hosts
    raise SystemExit(
        "mega_moe_arch22_worker requires torch_npu on an Ascend host"
    ) from exc

from cann_ops_transformer.ops import (
    get_symm_buffer_for_mega_moe as create_provider_buffer,
)
from cann_ops_transformer.ops import mega_moe as provider_mega_moe
from sgl_kernel_npu.operators.moe import mega_moe as sgl_mega_moe


def make_routing(mode, rows, hidden, topk, num_experts, world_size, rank, device):
    if rows == 0:
        return (
            torch.empty((0, hidden), dtype=torch.bfloat16, device=device),
            torch.empty((0, topk), dtype=torch.int32, device=device),
            torch.empty((0, topk), dtype=torch.float32, device=device),
        )
    x = torch.randn(
        (rows, hidden), generator=torch.Generator().manual_seed(300 + rank)
    ).to(device)
    if mode == "balanced":
        base = torch.arange(rows, device=device)[:, None] * topk + rank
        ids = (base + torch.arange(topk, device=device)[None, :]) % num_experts
        weights = torch.softmax(
            torch.randn(
                (rows, topk), generator=torch.Generator().manual_seed(100 + rank)
            ).to(device),
            dim=-1,
        )
    elif mode == "skewed":
        # Hotspot: every token routes to the same low-numbered experts, which
        # all live on rank 0 when local_experts >= topk, so one rank receives
        # every row in the batch. The ids inside a token must stay distinct:
        # the A3 CompactIndex dispatch reserves one slot per (source rank,
        # expert, token) -- see GetA3CompactIndexWindowLayout's "at most one
        # slot per token for a source/expert pair" -- so repeating expert 0
        # topk times overflows the slot region by a factor of topk.
        ids = torch.arange(topk, dtype=torch.int64, device=device).repeat(rows, 1)
        weights = torch.full((rows, topk), 1.0 / topk, device=device)
    elif mode == "all-ranks":
        local_experts = num_experts // world_size
        step = torch.arange(rows, device=device)[:, None]
        slot = torch.arange(topk, device=device)[None, :]
        ids = ((step + slot + rank) % world_size) * local_experts + (
            (step + rank) % local_experts
        )
        weights = torch.softmax(
            torch.randn(
                (rows, topk), generator=torch.Generator().manual_seed(200 + rank)
            ).to(device),
            dim=-1,
        )
    else:
        raise ValueError(f"Unknown routing mode: {mode}")
    return x, ids.to(torch.int32), weights


def make_int_weights(rows, cols, count, device, seed, quant_mode, bf16_nz=False):
    generator = torch.Generator().manual_seed(seed)
    if quant_mode == "bf16":
        weights = [
            (torch.randn((rows, cols), generator=generator) * 0.05)
            .to(torch.bfloat16)
            .to(device)
            for _ in range(count)
        ]
        if bf16_nz:
            weights = [torch_npu.npu_format_cast(w, 29) for w in weights]
        return weights, None, None

    int4 = quant_mode == "w4a8"
    lower, upper = (-8, 8) if int4 else (-127, 128)
    weights, scales, biases = [], [], []
    for _ in range(count):
        raw = torch.randint(
            lower, upper, (rows, cols), generator=generator, dtype=torch.int8
        )
        scale = torch.randint(1, 5, (cols,), generator=generator).float() * (
            2**-6 if int4 else 2**-11
        )
        scale_bits = scale.view(torch.int32).to(torch.int64)
        if int4:
            packed = (raw[:, ::2] & 15) | ((raw[:, 1::2] & 15) << 4)
            weight = torch_npu.npu_format_cast(packed.to(device), 29).view(torch.int32)
            biases.append((8 * raw.float().sum(dim=0) * scale).to(device))
            scale_bits |= 1 << 46
        else:
            weight = torch_npu.npu_format_cast(raw.to(device), 29)
        weights.append(weight)
        scales.append(scale_bits.to(device).view(torch.uint64))
    return weights, scales, biases or None


def _to_fp32(t):
    if torch_npu.get_npu_format(t) != 2:
        t = torch_npu.npu_format_cast(t, 0)
    return t.float()


def _dequant_weight(weight, scale):
    if weight.dtype == torch.int32:
        raise ValueError("dense_reference does not unpack w4a8 int32 weights")
    w = _to_fp32(weight)
    if scale is not None:
        scale_f = scale.view(torch.int64).to(torch.int32).view(torch.float32)
        w = w * scale_f[None, :]
    return w


def _ffn(x_rows, w1, w2, activation, clamp, params, b1=None, b2=None):
    h = x_rows.float() @ w1
    if b1 is not None:
        h = h + b1.float()
    gate, up = h.chunk(2, dim=-1)
    if activation == "swiglu":
        c = float("inf") if clamp is None else clamp
        act = F.silu(gate.clamp(max=c)) * up.clamp(-c, c)
    elif activation == "swiglustep":
        c = float("inf") if clamp is None else clamp
        act = gate.clamp(max=c).sigmoid().mul(gate.clamp(max=c)).clamp(
            max=c
        ) * up.clamp(-c, c)
    elif activation == "swigluoai":
        alpha = params.get("alpha", 1.702)
        beta = params.get("beta", 1.0)
        c = float("inf") if clamp is None else clamp
        g = gate.clamp(max=c)
        act = g * torch.sigmoid(alpha * g) * (up.clamp(-c, c) + beta)
    elif activation == "situglu":
        beta = params.get("beta", 1.0)
        act = beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * up
        if "linear_beta" in params:
            act = act * (params["linear_beta"] * torch.tanh(up / params["linear_beta"]))
        else:
            act = act * up
    else:
        raise ValueError(activation)
    out = act @ w2
    if b2 is not None:
        out = out + b2.float()
    return out


def dense_reference(
    x,
    ids,
    weights,
    w1_list,
    w2_list,
    ep_size,
    rank,
    activation,
    clamp,
    params,
    s1_list=None,
    s2_list=None,
    b1_list=None,
    b2_list=None,
    sw1_list=None,
    sw2_list=None,
    ss1_list=None,
    ss2_list=None,
    sb1_list=None,
    sb2_list=None,
    active_mask=None,
    group=None,
):
    """FP32 reference for local tokens: EP-routed experts + replicated shared experts.

    Each rank owns distinct expert weights and distinct source tokens, so every
    rank evaluates its local experts on all gathered tokens before all-reducing.
    Shared experts ignore x_active_mask and are replicated per rank, so they are
    added once per rank after the all-reduce.
    """
    rows, hidden = x.shape
    max_rows = torch.tensor([rows], dtype=torch.int64, device=x.device)
    dist.all_reduce(max_rows, op=dist.ReduceOp.MAX, group=group)
    max_rows = int(max_rows.item())

    def _pad(t, fill):
        if rows == max_rows:
            return t
        pad_shape = (max_rows - rows, *t.shape[1:])
        return torch.cat(
            [t, torch.full(pad_shape, fill, dtype=t.dtype, device=t.device)]
        )

    padded_x = _pad(x, 0)
    padded_ids = _pad(ids, 0)
    padded_weights = _pad(weights, 0)
    all_x = [torch.empty_like(padded_x) for _ in range(ep_size)]
    all_ids = [torch.empty_like(padded_ids) for _ in range(ep_size)]
    all_weights = [torch.empty_like(padded_weights) for _ in range(ep_size)]
    dist.all_gather(all_x, padded_x, group=group)
    dist.all_gather(all_ids, padded_ids, group=group)
    dist.all_gather(all_weights, padded_weights, group=group)
    all_x = torch.stack(all_x)
    all_ids = torch.stack(all_ids)
    all_weights = torch.stack(all_weights)
    if active_mask is not None:
        padded_active = _pad(active_mask, 0)
        all_active = [torch.empty_like(padded_active) for _ in range(ep_size)]
        dist.all_gather(all_active, padded_active, group=group)
        all_active = torch.stack(all_active)
    else:
        all_active = None

    routed = torch.zeros(
        (ep_size * max_rows, hidden), dtype=torch.float32, device=x.device
    )
    local_experts = len(w1_list)
    for local_idx in range(local_experts):
        global_expert = rank * local_experts + local_idx
        mask = all_ids == global_expert
        if all_active is not None:
            mask = mask & (all_active != 0)[:, :, None]
        if not bool(mask.any()):
            continue
        src_ranks, tokens, slots = torch.where(mask)
        flat_rows = src_ranks * max_rows + tokens
        w1 = _dequant_weight(
            w1_list[local_idx], s1_list[local_idx] if s1_list else None
        )
        w2 = _dequant_weight(
            w2_list[local_idx], s2_list[local_idx] if s2_list else None
        )
        expert_out = _ffn(
            all_x[src_ranks, tokens],
            w1,
            w2,
            activation,
            clamp,
            params,
            b1_list[local_idx] if b1_list else None,
            b2_list[local_idx] if b2_list else None,
        )
        routed.index_add_(
            0,
            flat_rows,
            expert_out * all_weights[src_ranks, tokens, slots, None].float(),
        )
    dist.all_reduce(routed, group=group)
    out = routed.view(ep_size, max_rows, hidden)[rank, :rows].clone()
    if sw1_list:
        for local_idx in range(len(sw1_list)):
            shared_out = _ffn(
                x,
                _dequant_weight(
                    sw1_list[local_idx], ss1_list[local_idx] if ss1_list else None
                ),
                _dequant_weight(
                    sw2_list[local_idx], ss2_list[local_idx] if ss2_list else None
                ),
                activation,
                clamp,
                params,
                sb1_list[local_idx] if sb1_list else None,
                sb2_list[local_idx] if sb2_list else None,
            )
            out = out + shared_out
    return out


def error_metrics(actual, expected):
    diff = (actual.float() - expected.float()).abs()
    rms = expected.float().square().mean().sqrt().item()
    rel_rms = (diff.square().mean().sqrt() / max(rms, 1e-12)).item()
    denom = expected.float().abs().clamp_min(1.0)
    return {
        "rel_rms": rel_rms,
        "max_abs": diff.max().item() if diff.numel() else 0.0,
        "max_rel": (diff / denom).max().item() if diff.numel() else 0.0,
        "rms": rms,
    }


def time_path(fn, warmup, iters, group, device):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    dist.barrier(group=group)
    samples = []
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(torch.tensor([start.elapsed_time(end) * 1000.0], device=device))
    gathered = [torch.empty_like(samples[0]) for _ in range(dist.get_world_size(group))]
    for i, sample in enumerate(samples):
        dist.all_gather(gathered, sample, group=group)
    slowest = torch.stack([torch.stack(gathered).max() for _ in samples]).cpu().numpy()
    ordered = sorted(float(v) for v in slowest)
    return {
        "mean_us": sum(ordered) / len(ordered),
        "median_us": ordered[len(ordered) // 2],
        "min_us": ordered[0],
        "p90_us": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
    }


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=6)
    parser.add_argument("--capacity", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=288)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--quant-mode", choices=("w8a8", "w4a8", "bf16"), default="w8a8"
    )
    parser.add_argument(
        "--routing", choices=("balanced", "skewed", "all-ranks"), default="balanced"
    )
    parser.add_argument(
        "--mask-mode",
        choices=("padded", "none", "scattered", "all-masked", "invalid-ids"),
        default="padded",
    )
    parser.add_argument("--activation", default="swiglu")
    parser.add_argument("--activation-clamp", type=float, default=None)
    parser.add_argument("--activation-params", default="{}")
    parser.add_argument("--shared-experts", type=int, default=0)
    parser.add_argument("--shared-dtype", choices=("same", "bf16"), default="same")
    parser.add_argument(
        "--topk-weights-dtype", choices=("fp32", "bf16"), default="fp32"
    )
    parser.add_argument("--zero-input", action="store_true")
    parser.add_argument("--zero-weights", action="store_true")
    parser.add_argument("--uneven-bs", action="store_true")
    parser.add_argument("--skip-provider", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--atol-rms", type=float, default=5e-2)
    parser.add_argument("--min-speedup", type=float, default=0.0)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    torch_npu.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    # Single-node worker: bind the c10d store to IPv4 loopback so hosts without
    # a resolvable localhost/hostname do not stall in getaddrinfo.
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group("hccl", timeout=timedelta(minutes=20))
    group = dist.group.WORLD
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    device = torch.device("npu", local_rank)

    try:
        assert args.num_experts % world_size == 0
        local_experts = args.num_experts // world_size
        real_rows = args.tokens + (rank % 3 if args.uneven_bs else 0)
        assert 0 < real_rows <= args.capacity
        x_real, ids_real, w_real = make_routing(
            args.routing,
            real_rows,
            args.hidden,
            args.topk,
            args.num_experts,
            world_size,
            rank,
            device,
        )
        if args.zero_input:
            x_real.zero_()
        if args.zero_weights:
            w_real.zero_()
        x_real = x_real.to(torch.bfloat16)
        if args.topk_weights_dtype == "bf16":
            w_real = w_real.to(torch.bfloat16)

        padded_rows = max(args.capacity, real_rows) if not args.uneven_bs else real_rows
        x = torch.zeros((padded_rows, args.hidden), dtype=torch.bfloat16, device=device)
        ids = torch.zeros((padded_rows, args.topk), dtype=torch.int32, device=device)
        weights = torch.zeros(
            (padded_rows, args.topk), dtype=w_real.dtype, device=device
        )
        x[:real_rows] = x_real
        ids[:real_rows] = ids_real
        weights[:real_rows] = w_real
        if padded_rows > real_rows:
            # Padding rows carry zero routing weight, so they contribute
            # nothing, but their ids must still be legal input. Leaving them
            # at 0 gives every padding token topk copies of expert 0; with
            # --mask-mode none those rows are dispatched as real tokens and
            # overflow the CompactIndex slot region (one slot per
            # (source rank, expert, token)). Spread them over distinct
            # experts instead so a mask-less call stays valid.
            pad_row = torch.arange(padded_rows - real_rows, device=device)[:, None]
            pad_slot = torch.arange(args.topk, device=device)[None, :]
            ids[real_rows:] = ((pad_row + pad_slot) % args.num_experts).to(torch.int32)
        if args.mask_mode != "invalid-ids":
            # arch22 CompactIndex dispatch allocates one index slot per
            # (source rank, expert, token) inside a communication batch. A token
            # that selects the same expert twice needs two slots for it and
            # overruns the region of the next expert, so this is an illegal
            # input rather than an unsupported shape. Catch it here instead of
            # letting it surface as a numeric mismatch from the kernel.
            ordered, _ = ids.long().sort(dim=1)
            assert not bool((ordered[:, 1:] == ordered[:, :-1]).any()), (
                "topk_ids repeats an expert inside one token; arch22 CompactIndex "
                "dispatch allows at most one slot per (source rank, expert, token)"
            )

        active = None
        if args.mask_mode != "none" or args.uneven_bs:
            active = torch.zeros((padded_rows,), dtype=torch.int8, device=device)
            if args.mask_mode == "all-masked":
                pass
            elif args.mask_mode == "scattered":
                active[:real_rows] = (
                    torch.arange(real_rows, device=device) % 3 != 1
                ).to(torch.int8)
            else:
                active[:real_rows] = 1
        if args.mask_mode == "invalid-ids":
            ids[real_rows:] = -1
            if padded_rows > real_rows:
                ids[real_rows, 0] = args.num_experts + 100
            weights[real_rows:] = 0

        seed_base = 7300 + rank * 100
        w1, s1, b1 = make_int_weights(
            args.hidden,
            2 * args.intermediate,
            local_experts,
            device,
            seed_base,
            args.quant_mode,
        )
        w2, s2, b2 = make_int_weights(
            args.intermediate,
            args.hidden,
            local_experts,
            device,
            seed_base + 1,
            args.quant_mode,
        )
        sw1 = ss1 = sb1 = sw2 = ss2 = sb2 = None
        if args.shared_experts > 0:
            # A3 OpDef has no routed-INT8 + shared-BF16-W1 signature; the mixed
            # shared pair on A3 is shared_W1=INT8 NZ + shared_W2=BF16 ND.
            mixed_w2_bf16 = args.shared_dtype == "bf16" and args.quant_mode != "bf16"
            shared_w1_quant = (
                args.quant_mode
                if mixed_w2_bf16
                else ("bf16" if args.shared_dtype == "bf16" else args.quant_mode)
            )
            shared_w2_quant = "bf16" if args.shared_dtype == "bf16" else args.quant_mode
            sw1, ss1, sb1 = make_int_weights(
                args.hidden,
                2 * args.intermediate,
                args.shared_experts,
                device,
                seed_base + 2,
                shared_w1_quant,
            )
            sw2, ss2, sb2 = make_int_weights(
                args.intermediate,
                args.hidden,
                args.shared_experts,
                device,
                seed_base + 3,
                shared_w2_quant,
            )

        quant_mode_id = 0 if args.quant_mode == "bf16" else 2
        quant_dtype = None if args.quant_mode == "bf16" else torch.int8
        buffer_kwargs = dict(
            num_experts=args.num_experts,
            num_max_tokens_per_rank=args.capacity,
            num_topk=args.topk,
            hidden=args.hidden,
            intermediate_hidden=args.intermediate,
            max_recv_token_num=0,
            dispatch_quant_mode=quant_mode_id,
            dispatch_quant_out_dtype=quant_dtype,
        )
        act_params = json.loads(args.activation_params)
        call_kwargs = dict(
            x=x,
            topk_ids=ids,
            topk_weights=weights,
            l1_weights=w1,
            l2_weights=w2,
            l1_weights_sf=s1,
            l2_weights_sf=s2,
            l1_bias=b1,
            l2_bias=b2,
            x_active_mask=active,
            activation=args.activation,
            activation_clamp=args.activation_clamp,
            activation_params=act_params,
            shared_l1_weights=sw1,
            shared_l2_weights=sw2,
            shared_l1_weights_sf=ss1,
            shared_l2_weights_sf=ss2,
            shared_l1_bias=sb1,
            shared_l2_bias=sb2,
        )

        result = {
            "case": vars(args),
            "rank": rank,
            "world_size": world_size,
            "real_rows": real_rows,
            "padded_rows": padded_rows,
            "compact_index_eligible": bool(
                world_size <= 16
                and args.topk <= 8
                and args.num_experts <= 1024
                and args.capacity * args.topk <= 4096
                and args.quant_mode == "w8a8"
            ),
        }
        if rank == 0:
            print(
                "MEGA_MOE_ARCH22_CASE " + json.dumps(result, sort_keys=True), flush=True
            )

        with ExitStack() as cleanup:
            native_group = group
            provider_group = None
            if not args.skip_provider:
                provider_group = dist.new_group(backend="hccl")
                provider_group._get_backend(device).get_hccl_comm_name(rank)
                ref_buf = create_provider_buffer(provider_group, **buffer_kwargs)
                cleanup.callback(ref_buf.destroy)
                # The provider is a *different* ops-transformer revision than the
                # vendored csrc/moe/mega_moe_arch22 tree. Name the side that
                # failed so a rejection here is never reported as a vendored
                # kernel failure: re-run the same case with --skip-provider to
                # exercise the vendored path alone.
                try:
                    out_old, counts_old = provider_mega_moe(
                        sym_buffer=ref_buf, **call_kwargs
                    )
                    torch.npu.synchronize()
                except Exception as exc:
                    raise RuntimeError(
                        "provider (cann_ops_transformer) rejected this case, before "
                        "the vendored ascendc path ran. Re-run with --skip-provider "
                        "to test the vendored path alone.\n"
                        f"provider error: {type(exc).__name__}: {exc}"
                    ) from exc

            # ProcessGroupHCCL initializes lazily; SymmBuffer looks up an existing
            # HCCL handle by comm name (same as mega_moe_quant_worker.py).
            native_group._get_backend(device).get_hccl_comm_name(rank)
            native_buf = create_provider_buffer(native_group, **buffer_kwargs)
            cleanup.callback(native_buf.destroy)
            cleanup.callback(torch.npu.synchronize)
            out_new, counts_new = sgl_mega_moe(
                sym_buffer=native_buf, impl="ascendc", **call_kwargs
            )
            out_new_repeat, counts_new_repeat = sgl_mega_moe(
                sym_buffer=native_buf, impl="ascendc", **call_kwargs
            )
            torch.npu.synchronize()

            assert out_new.shape == (
                padded_rows,
                args.hidden,
            ), f"unexpected out_new shape {out_new.shape}"
            assert out_new.dtype == torch.bfloat16, f"unexpected dtype {out_new.dtype}"
            assert bool(
                torch.isfinite(out_new).all()
            ), "ascendc output contains NaN/Inf"
            assert torch.equal(
                out_new, out_new_repeat
            ), "ascendc is not deterministic across calls"
            assert torch.equal(
                counts_new, counts_new_repeat
            ), "ascendc counts not deterministic"

            sliced_new = out_new[:real_rows]
            if args.mask_mode == "all-masked" and args.shared_experts == 0:
                assert bool(
                    (sliced_new.float() == 0).all()
                ), "all-masked rows must be exactly zero"
            if active is not None and args.shared_experts == 0:
                masked_rows = (active[:real_rows] == 0).nonzero().flatten()
                if masked_rows.numel() > 0:
                    assert bool(
                        (out_new[masked_rows].float() == 0).all()
                    ), "masked rows must be zero"

            if not args.skip_provider:
                assert (
                    out_new.shape == out_old.shape and out_new.dtype == out_old.dtype
                ), (
                    f"provider output mismatch: new=({out_new.shape}, {out_new.dtype}) "
                    f"old=({out_old.shape}, {out_old.dtype})"
                )
                assert torch.equal(counts_new, counts_old), (
                    f"expert_token_nums mismatch: new={counts_new.cpu().tolist()} "
                    f"old={counts_old.cpu().tolist()}"
                )
                cmp_new = sliced_new if args.uneven_bs else out_new
                cmp_old = out_old[:real_rows] if args.uneven_bs else out_old
                metrics = error_metrics(cmp_new, cmp_old)
                result["provider_vs_ascendc"] = metrics
                atol = args.atol_rms * max(metrics["rms"], 1e-6)
                if metrics["rel_rms"] > args.rtol:
                    valid_metrics = error_metrics(
                        cmp_new[:real_rows], cmp_old[:real_rows]
                    )
                    pad_metrics = (
                        error_metrics(cmp_new[real_rows:], cmp_old[real_rows:])
                        if cmp_new.shape[0] > real_rows
                        else None
                    )
                    diag = {
                        "case": vars(args),
                        "ep": world_size,
                        "valid_rows": valid_metrics,
                        "pad_rows": pad_metrics,
                        "rms_new": torch.as_tensor(cmp_new, dtype=torch.float32)
                        .square()
                        .mean()
                        .sqrt()
                        .item(),
                        "rms_old": torch.as_tensor(cmp_old, dtype=torch.float32)
                        .square()
                        .mean()
                        .sqrt()
                        .item(),
                    }
                    if weights.dtype == torch.bfloat16:
                        fp32_kwargs = dict(call_kwargs, topk_weights=weights.float())
                        out_new_f32w, _ = sgl_mega_moe(
                            sym_buffer=native_buf, impl="ascendc", **fp32_kwargs
                        )
                        new_self = error_metrics(
                            cmp_new, out_new_f32w[: cmp_new.shape[0]]
                        )
                        diag["ascendc_bf16_vs_fp32_weights"] = new_self
                        try:
                            out_old_f32w, _ = provider_mega_moe(
                                sym_buffer=ref_buf, **fp32_kwargs
                            )
                            old_cmp = out_old_f32w[: cmp_old.shape[0]]
                            old_self = error_metrics(cmp_old, old_cmp)
                            diag["provider_bf16_vs_fp32_weights"] = old_self
                            if (
                                new_self["rel_rms"] <= args.rtol
                                and old_self["rel_rms"] > args.rtol
                            ):
                                diag["fallback"] = "provider_fp32_topk_weights"
                                cmp_old = old_cmp
                                metrics = error_metrics(cmp_new, cmp_old)
                                result["provider_vs_ascendc"] = metrics
                                atol = args.atol_rms * max(metrics["rms"], 1e-6)
                        except Exception as exc:
                            diag["provider_bf16_vs_fp32_weights_error"] = str(exc)
                    torch.npu.synchronize()
                    print(
                        "MEGA_MOE_ARCH22_DIAG " + json.dumps(diag, sort_keys=True),
                        flush=True,
                    )
                if args.shared_experts == 0:
                    assert (
                        metrics["rel_rms"] <= args.rtol
                    ), f"rel_rms {metrics['rel_rms']} > {args.rtol}"
                    assert (
                        metrics["max_abs"] <= atol + args.rtol * metrics["rms"] * 4
                    ), f"max_abs {metrics['max_abs']} exceeds atol={atol}"

            if args.reference or args.shared_experts > 0:
                ref = dense_reference(
                    x,
                    ids.long(),
                    weights.float(),
                    w1,
                    w2,
                    world_size,
                    rank,
                    args.activation,
                    args.activation_clamp,
                    act_params,
                    s1_list=s1,
                    s2_list=s2,
                    b1_list=b1,
                    b2_list=b2,
                    sw1_list=sw1,
                    sw2_list=sw2,
                    ss1_list=ss1,
                    ss2_list=ss2,
                    sb1_list=sb1,
                    sb2_list=sb2,
                    active_mask=active,
                    group=group,
                )
                ref_metrics = error_metrics(out_new, ref.to(torch.bfloat16))
                result["reference_vs_ascendc"] = ref_metrics
                rms_new = out_new.float().square().mean().sqrt().item()
                assert ref_metrics["rel_rms"] <= 5e-2, (
                    f"reference rel_rms {ref_metrics['rel_rms']:.6f} > 0.05 "
                    f"(max_abs={ref_metrics['max_abs']:.6f}, "
                    f"rms_ref={ref_metrics['rms']:.6f}, rms_new={rms_new:.6f}, "
                    f"case={vars(args)})"
                )

            if args.timing:
                native_fn = lambda: sgl_mega_moe(
                    sym_buffer=native_buf, impl="ascendc", **call_kwargs
                )
                result["ascendc_perf"] = time_path(
                    native_fn, args.warmup, args.iters, group, device
                )
                if not args.skip_provider:
                    old_fn = lambda: provider_mega_moe(
                        sym_buffer=ref_buf, **call_kwargs
                    )
                    result["provider_perf"] = time_path(
                        old_fn, args.warmup, args.iters, group, device
                    )
                    speedup = (
                        result["provider_perf"]["median_us"]
                        / result["ascendc_perf"]["median_us"]
                    )
                    result["speedup_median"] = speedup
                    result["speedup_mean"] = (
                        result["provider_perf"]["mean_us"]
                        / result["ascendc_perf"]["mean_us"]
                    )
                    assert speedup >= args.min_speedup, (
                        f"speedup {speedup:.3f}x < required {args.min_speedup:.3f}x "
                        f"(old={result['provider_perf']['median_us']:.2f}us, "
                        f"new={result['ascendc_perf']['median_us']:.2f}us)"
                    )

        if rank == 0:
            print(
                "MEGA_MOE_ARCH22_RESULT " + json.dumps(result, sort_keys=True),
                flush=True,
            )
            if args.output_json:
                Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output_json).write_text(
                    json.dumps(result, indent=2, sort_keys=True) + "\n"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
