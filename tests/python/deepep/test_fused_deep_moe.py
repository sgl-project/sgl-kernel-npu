"""Check FusedDeepMoe against the A3 INT8 or A5 MX small-op baseline."""

import argparse
import math
import os
import random
import sys
import traceback
from itertools import repeat
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch_npu
from deep_ep import Buffer
from utils import (
    MX_QUANT_MODE_NAMES,
    bench,
    calc_diff,
    get_diff_threshold,
    get_mx_quant_config,
    init_dist,
    profile_npu_event_sequences,
    run_small_op_baseline,
)

torch_npu.npu.config.allow_internal_format = True
FUSED_EVENT_PATTERNS = ("FusedDeepMoe",)
NUM_TOKEN_JITTER_SEED = 2026


def get_jittered_num_tokens(num_tokens, jitter, rank):
    if jitter == 0:
        return num_tokens
    rng = random.Random(NUM_TOKEN_JITTER_SEED + rank)
    return max(1, min(256, num_tokens + rng.randint(-jitter, jitter)))


def parse_destination_ranks(value):
    try:
        ranks = tuple(
            dict.fromkeys(int(rank) for rank in value.split(",") if rank.strip())
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected a comma-separated list of ranks, e.g. 1,3,5."
        ) from exc
    if not ranks:
        raise argparse.ArgumentTypeError("Specify at least one destination rank.")
    return ranks


def get_destination_experts(dst_ranks, num_experts, world_size, num_topk):
    if dst_ranks is None:
        return range(num_experts)
    if any(not 0 <= rank < world_size for rank in dst_ranks):
        raise ValueError(f"--dst-ranks must be in [0, {world_size - 1}]: {dst_ranks}")
    experts_per_rank = num_experts // world_size
    candidate_experts = tuple(
        expert
        for rank in dst_ranks
        for expert in range(rank * experts_per_rank, (rank + 1) * experts_per_rank)
    )
    if num_topk > len(candidate_experts):
        raise ValueError(
            f"--num-topk={num_topk} exceeds the {len(candidate_experts)} "
            f"eligible experts on --dst-ranks={dst_ranks}."
        )
    return candidate_experts


def print_rank_timing_table(platform, stage_labels, rank_times_s):
    columns = ("Rank", *stage_labels, "Baseline total", "Fused total")
    mean_times_s = [sum(values) / len(rank_times_s) for values in zip(*rank_times_s)]
    rows = []
    for rank, times in enumerate([*rank_times_s, mean_times_s]):
        label = str(rank) if rank < len(rank_times_s) else "mean"
        rows.append((label, *(f"{time * 1e6:.2f}" for time in times)))
    print_table(
        f"{platform} small-op breakdown and fused total (per rank, us)", columns, rows
    )


def print_table(title, columns, rows):
    rows = [columns, *rows]
    widths = [max(map(len, cells)) for cells in zip(*rows)]
    lines = [
        " | ".join(cell.rjust(width) for cell, width in zip(row, widths))
        for row in rows
    ]
    lines.insert(1, "-+-".join("-" * width for width in widths))
    print(title + "\n" + "\n".join(lines), flush=True)


def format_accuracy_metric(value):
    return "N/A" if math.isnan(value) else f"{value:.3e}"


def print_accuracy_tables(platform, rank_stats, *, situ=False):
    error_labels = (
        "Abs diff mean",
        "Abs diff max",
        "Rel diff mean",
        "Rel diff max",
        "calc_diff",
    )
    magnitude_labels = (
        "Baseline abs mean",
        "Baseline abs max",
        "Fused abs mean",
        "Fused abs max",
    )
    error_end = len(error_labels)
    magnitude_end = error_end + len(magnitude_labels)
    error_values = [row[:error_end] for row in rank_stats]
    if situ:
        error_labels += ("Mismatch ratio",)
        error_values = [
            [*values, row[-1]] for values, row in zip(error_values, rank_stats)
        ]
    column_max = [
        max((value for value in values if not math.isnan(value)), default=math.nan)
        for values in zip(*error_values)
    ]
    error_rows = [
        (str(rank), *map(format_accuracy_metric, values))
        for rank, values in enumerate(error_values)
    ]
    error_rows.append(("Column max", *map(format_accuracy_metric, column_max)))
    print(f"{platform} FusedDeepMoe accuracy", flush=True)
    print_table("Output error vs baseline", ("Rank", *error_labels), error_rows)
    print_table(
        "Output magnitude",
        ("Rank", *magnitude_labels),
        [
            (str(rank), *map(format_accuracy_metric, row[error_end:magnitude_end]))
            for rank, row in enumerate(rank_stats)
        ],
    )
    print_table(
        "Expert receive counts vs expected",
        ("Rank", "Recv count diff mean", "Recv count diff max", "Check"),
        [
            (
                str(rank),
                f"{row[magnitude_end]:.2f}",
                f"{row[magnitude_end + 1]:.0f}",
                "PASS",
            )
            for rank, row in enumerate(rank_stats)
        ],
    )


def gather_rank_accuracy(error_stats, magnitudes, count_mean, count_max, *extra):
    local = torch.tensor(
        [*error_stats, *magnitudes, count_mean, count_max, *extra],
        dtype=torch.float32,
        device="npu",
    )
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    return gathered


# A3 INT8

GMM_TILE_N_DIM = 64
A3_GMM_EVENT = "aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul"
A3_ONES_LIKE_EVENT = "aclnnInplaceOne_OnesLikeAiCore_OnesLike"
A3_BASELINE_SEQUENCE = (
    "MoeLowLatencyDispatchV2",
    A3_GMM_EVENT,
    "DequantSwigluQuant",
    A3_GMM_EVENT,
    "MoeLowLatencyCombineV2",
)
A3_BASELINE_STAGE_LABELS = ("Dispatch", "GMM1", "DequantSwigluQuant", "GMM2", "Combine")


# ======================== Weight Initialization ========================
def init_base_weights(
    num_local_experts,
    hidden_in=7168,
    moe_intermediate_size=4096,
):
    """
    Initialize the weights for each local expert.
    `num_local_experts`: Number of experts per rank = `num_experts` // `num_ranks`
    `hidden_in`: Input dimension (default 7168)
    `moe_intermediate_size`: Intermediate moe layer dimension (default 4096)
    """
    hidden_out = moe_intermediate_size // 2
    w13_weight = torch.randint(
        -16, 16, [num_local_experts, moe_intermediate_size, hidden_in], dtype=torch.int8
    )
    w2_weight = torch.randint(
        -16, 16, [num_local_experts, hidden_in, hidden_out], dtype=torch.int8
    )

    w13_weight_scale = (
        torch.rand([num_local_experts, moe_intermediate_size, 1]) * 0.0004 + 0.0015
    ).float()
    w2_weight_scale = (
        torch.rand([num_local_experts, hidden_in, 1]) * 0.0004 + 0.0015
    ).float()

    return w13_weight, w13_weight_scale, w2_weight, w2_weight_scale


def init_baseline_weights(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale):

    w13_weight = w13_weight.data.transpose(1, 2).contiguous()
    w2_weight = w2_weight.data.transpose(1, 2).contiguous()
    w13_weight_scale = w13_weight_scale.data.squeeze(-1).contiguous()
    w2_weight_scale = w2_weight_scale.data.squeeze(-1).contiguous()
    # baseline store as nz
    w13_weight = torch_npu.npu_format_cast(w13_weight, 29)
    w2_weight = torch_npu.npu_format_cast(w2_weight, 29)

    return w13_weight, w13_weight_scale, w2_weight, w2_weight_scale


# ======================== Weight Permutation & Fusion ========================
def permute_weight(w: torch.Tensor, tile_n):

    *dims, n = w.shape
    order = list(range(len(dims))) + [-2, -3, -1]
    return (
        w.reshape(*dims, 2, n // tile_n, tile_n // 2)
        .permute(order)
        .reshape(*dims, n)
        .contiguous()
    )


def reshape_fusion_gmm_weight(weight, dim):
    original_shape = weight.shape
    if dim < 0:
        dim += len(original_shape)

    weight = weight.view(
        *original_shape[:dim], 2, -1, GMM_TILE_N_DIM, *original_shape[dim + 1 :]
    )
    weight = weight.transpose(dim, dim + 1).contiguous()
    weight = weight.view(*original_shape[:dim], -1, *original_shape[dim + 1 :])

    return weight.contiguous()


def init_fused_weights_int8(
    w13_weight,
    w13_weight_scale,
    w2_weight,
    w2_weight_scale,
    device="npu",
    block_m: int = 16,
    block_n: int = 16,
):

    # -------- w13_weight --------
    w13 = w13_weight.transpose(1, 2).contiguous()
    torch_npu.npu_format_cast_(w13, 2)
    cpu_w13 = w13.cpu()
    w13 = reshape_fusion_gmm_weight(cpu_w13, -1).npu()
    torch_npu.npu_format_cast_(w13, 29)
    w13_int8_nz = torch.nn.Parameter(w13, requires_grad=False)

    # -------- w2_weight --------
    w2 = torch_npu.npu_format_cast(w2_weight, 29)
    w2_int8_nz = torch.nn.Parameter(w2, requires_grad=False)

    # -------- w13_weight_scale --------
    w13_scale = permute_weight(w13_weight_scale.squeeze(-1).contiguous(), 128)
    w13_scale_o = torch.nn.Parameter(w13_scale, requires_grad=False)

    # -------- w2_weight_scale --------
    w2_scale = w2_weight_scale.squeeze(-1).contiguous()
    w2_scale_o = torch.nn.Parameter(w2_scale, requires_grad=False)

    return w13_int8_nz, w13_scale_o, w2_int8_nz, w2_scale_o


def prepare_all_weights(num_local_experts, hidden, moe_intermediate_size):
    """Run the full weight init chain once and return (baseline, fused) tuples."""
    w13_weight, w13_weight_scale, w2_weight, w2_weight_scale = init_base_weights(
        num_local_experts=num_local_experts,
        hidden_in=hidden,
        moe_intermediate_size=moe_intermediate_size,
    )
    baseline_weights = init_baseline_weights(
        w13_weight.clone().detach(),
        w13_weight_scale.clone().detach(),
        w2_weight.clone().detach(),
        w2_weight_scale.clone().detach(),
    )
    fused_weights = init_fused_weights_int8(
        w13_weight.clone().detach(),
        w13_weight_scale.clone().detach(),
        w2_weight.clone().detach(),
        w2_weight_scale.clone().detach(),
    )
    return baseline_weights, fused_weights


# ======================== Baseline Reference ========================
def baseline_test(
    buffer,
    x,
    topk_idx,
    token_capacity,
    num_experts,
    cumulative_local_expert_recv_stats,
    return_recv_hook,
    w13,
    w13_scale,
    w2,
    w2_scale,
    topk_weights,
):
    hidden_states, packed_recv_count, handle, _, _ = buffer.low_latency_dispatch(
        x,
        topk_idx,
        token_capacity,
        num_experts,
        cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
        use_fp8=True,
        async_finish=not return_recv_hook,
        return_recv_hook=return_recv_hook,
    )
    output_dtype = torch.bfloat16
    group_list_type = 1

    per_token_scale = hidden_states[1]
    hidden_states = hidden_states[0]

    group_list = packed_recv_count.to(torch.int64)

    # gmm1: gate_up_proj
    hidden_states = torch_npu.npu_grouped_matmul(
        x=[hidden_states],
        weight=[w13],
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.int32,
    )[0]

    # act_fn: swiglu
    hidden_states, swiglu_out_scale = torch_npu.npu_dequant_swiglu_quant(
        x=hidden_states,
        weight_scale=w13_scale.to(torch.float32),
        activation_scale=per_token_scale,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=group_list,
        activate_left=True,
        quant_mode=1,
    )

    # gmm2: down_proj
    hidden_states = torch_npu.npu_grouped_matmul(
        x=[hidden_states],
        weight=[w2],
        scale=[w2_scale.to(output_dtype)],
        per_token_scale=[swiglu_out_scale],
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
        output_dtype=output_dtype,
    )[0]

    hidden_states, event, hook = buffer.low_latency_combine(
        hidden_states,
        topk_idx,
        topk_weights,
        handle,
        async_finish=not return_recv_hook,
        return_recv_hook=return_recv_hook,
    )
    return hidden_states, packed_recv_count


# ======================== Main Test ========================
def check_a3_fused_moe(
    num_tokens: int,
    hidden: int,
    moe_intermediate_size: int,
    num_experts: int,
    num_topk: int,
    rank: int,
    num_ranks: int,
    buffer: Buffer,
    buffer2: Buffer,
    args: argparse.Namespace,
    *,
    token_capacity: int,
    seed: int = 0,
):
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)

    assert num_experts % num_ranks == 0
    num_local_experts = num_experts // num_ranks

    # NOTES: the integers greater than 256 exceeds the BF16 precision limit
    rank_offset = 128
    assert (
        num_ranks - rank_offset < 257
    ), "Too many ranks (exceeding test precision limit)"

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="npu")

    # ----- Routing(topk_idx) -----
    candidate_experts = get_destination_experts(
        args.dst_ranks, num_experts, num_ranks, num_topk
    )
    scores = torch.randn(
        (num_tokens, len(candidate_experts)), dtype=torch.float32, device="npu"
    )
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=True).indices
    if args.dst_ranks is not None:
        topk_idx = torch.tensor(candidate_experts, dtype=torch.int64, device="npu")[
            topk_idx
        ]
        if rank == 0:
            print(
                f"[config] dst_ranks={args.dst_ranks}, valid_experts={len(candidate_experts)}",
                flush=True,
            )

    # ----- Weights -----
    (w13, w13_scale, w2, w2_scale), (w13_f, w13s_f, w2_f, w2s_f) = prepare_all_weights(
        num_local_experts, hidden, moe_intermediate_size
    )

    if args.debug and rank == 0:
        print("=== Check fused weights ===")
        print("w13_f:", w13_f.shape, w13_f.dtype, w13_f.device)
        print("w13s_f:", w13s_f.shape, w13s_f.dtype, w13s_f.device)
        print("w2_f:", w2_f.shape, w2_f.dtype, w2_f.device)
        print("w2s_f:", w2s_f.shape, w2s_f.dtype, w2s_f.device)

    topk_weights = torch.randn(
        (num_tokens, num_topk), dtype=torch.float32, device="npu"
    ).abs()
    cumulative_local_expert_recv_stats = torch.zeros(
        (num_local_experts,), dtype=torch.int32, device="npu"
    )
    return_recv_hook = False

    topk_idx_dropped, topk_weights_dropped = topk_idx, topk_weights
    drop_enabled = args.topk_drop_prob > 0 or args.topk_drop_col >= 0
    if drop_enabled:
        # Enable the native per-route mask in this A3 test worker.
        os.environ["MOE_ENABLE_TOPK_NEG_ONE"] = "1"
        drop_mask = torch.zeros_like(topk_idx, dtype=torch.bool)
        if args.topk_drop_prob:
            drop_mask = (
                torch.rand_like(topk_idx, dtype=torch.float32) < args.topk_drop_prob
            )
        if args.topk_drop_col >= 0:
            drop_mask[:, args.topk_drop_col] = True
        # Restore an original route if all routes were dropped. When a fixed
        # column is specified, keep that column dropped for every token.
        keep_col = int(args.topk_drop_col == 0)
        drop_mask[:, keep_col] &= ~drop_mask.all(dim=1)
        if args.topk_drop_prob == 1:
            assert (
                drop_mask.sum(dim=1).eq(num_topk - 1).all().item()
            ), f"[Rank {rank}] full random drop must leave exactly one route per token"
            if args.topk_drop_col >= 0:
                assert (
                    drop_mask[:, args.topk_drop_col].all().item()
                ), f"[Rank {rank}] full random drop restored the fixed drop column"
        topk_idx_dropped = topk_idx.masked_fill(drop_mask, -1)
        topk_weights_dropped = topk_weights.masked_fill(drop_mask, 0.0)
        if rank == 0:
            print(
                f"Top-k drop ratio: {drop_mask.float().mean().item():.2%}", flush=True
            )

    # Expert meta
    valid_expert_ids = topk_idx_dropped[topk_idx_dropped >= 0].reshape(-1)
    num_tokens_per_expert = torch.bincount(valid_expert_ids, minlength=num_experts).to(
        torch.int
    )
    if args.debug:
        print(f"[Rank {rank}] num_tokens_per_expert: {num_tokens_per_expert.tolist()}")

    # ----- Baseline -----
    baseline_output, baseline_recv_count = baseline_test(
        buffer2,
        x,
        topk_idx_dropped,
        token_capacity,
        num_experts,
        cumulative_local_expert_recv_stats,
        return_recv_hook,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights_dropped,
    )

    # ----- Fused -----
    fused_output, fused_ep_recv_count = buffer.fused_deep_moe(
        x,
        topk_idx_dropped,
        topk_weights_dropped,
        w13_f,
        w13s_f,
        w2_f,
        w2s_f,
        token_capacity,
        num_experts,
        0,
    )

    # ----- Compare Outputs -----
    output_diff = (fused_output - baseline_output).abs()
    max_diff = output_diff.max().item()
    avg_diff = output_diff.mean().item()
    del output_diff

    assert (
        avg_diff < 4e-4
    ), f"[Rank {rank}] output mismatch: mean abs diff={avg_diff}, max abs diff={max_diff}"

    # ----- Compare Recv Count -----
    all_expert_token_counts = [
        torch.zeros_like(num_tokens_per_expert) for _ in range(num_ranks)
    ]
    dist.all_gather(all_expert_token_counts, num_tokens_per_expert)

    all_expert_token_counts = torch.stack(all_expert_token_counts, dim=0)

    if args.debug and rank == 0:
        print(
            f"[DEBUG] Global local_expert_token_count (before transpose):\n{all_expert_token_counts}"
        )

    transposed_base_prefix_sum = all_expert_token_counts.T
    if args.debug and rank == 0:
        print(
            f"[DEBUG] Transposed local_expert_token_count:\n{transposed_base_prefix_sum}"
        )
        print(
            f"[DEBUG] Transposed local_expert_token_count: {transposed_base_prefix_sum.shape}"
        )

    experts_per_rank = num_experts // dist.get_world_size()
    start_expert = rank * experts_per_rank
    end_expert = start_expert + experts_per_rank

    # shape [experts_per_rank * num_ranks]
    expected_recv_by_source = transposed_base_prefix_sum[start_expert:end_expert]
    expected_recv = expected_recv_by_source.reshape(-1)
    fused_recv = fused_ep_recv_count

    if args.debug:
        print(f"expected_recv: {expected_recv}")
        print(f"fused_recv: {fused_recv}")
        print(f"baseline_recv_count (per local expert): {baseline_recv_count}")

    diff = (expected_recv - fused_recv).abs()
    if args.debug:
        print(
            f"[Rank {rank}] diff (experts {start_expert}~{end_expert-1}): {diff.cpu().numpy()}",
            flush=True,
        )

    max_recv_count_diff = diff.max().item()
    mean_recv_count_diff = diff.mean().item()
    assert (
        max_recv_count_diff < 1e-4
    ), f"[Rank {rank}] recv count mismatch: mean={mean_recv_count_diff}, max={max_recv_count_diff}"
    if drop_enabled:
        torch.testing.assert_close(
            baseline_recv_count,
            expected_recv_by_source.sum(dim=1, dtype=baseline_recv_count.dtype),
            atol=0,
            rtol=0,
            msg=lambda message: f"[Rank {rank}] baseline recv count mismatch after drop\n{message}",
        )

    error_stats, magnitudes = summarize_output_accuracy(
        baseline_output.float().cpu(), fused_output.float().cpu()
    )
    gathered_accuracy = gather_rank_accuracy(
        error_stats, magnitudes, mean_recv_count_diff, max_recv_count_diff
    )
    if rank == 0:
        print_accuracy_tables("A3", torch.stack(gathered_accuracy).cpu().tolist())

    # ----- performance test -----
    dist.barrier()
    baseline_args = {
        "buffer": buffer2,
        "x": x,
        "topk_idx": topk_idx_dropped,
        "token_capacity": token_capacity,
        "num_experts": num_experts,
        "cumulative_local_expert_recv_stats": cumulative_local_expert_recv_stats,
        "return_recv_hook": return_recv_hook,
        "w13": w13,
        "w13_scale": w13_scale,
        "w2": w2,
        "w2_scale": w2_scale,
        "topk_weights": topk_weights_dropped,
    }
    fused_moe_args = {
        "x": x,
        "topk_idx": topk_idx_dropped,
        "topk_weights": topk_weights_dropped,
        "gmm1_permuted_weight": w13_f,
        "gmm1_permuted_weight_scale": w13s_f,
        "gmm2_weight": w2_f,
        "gmm2_weight_scale": w2s_f,
        "num_max_dispatch_tokens_per_rank": token_capacity,
        "num_experts": num_experts,
        "quant_mode": 0,
    }

    # OnesLike can also come from batch setup. Keep its global mean in the
    # baseline total without treating it as part of a per-call sequence.
    baseline_times, _, _, baseline_steps, _ = profile_npu_event_sequences(
        lambda: baseline_test(**baseline_args),
        A3_BASELINE_SEQUENCE,
        barrier_comm_profiling=True,
        extra_mean_event=A3_ONES_LIKE_EVENT,
    )
    fused_times, _, _, _, _ = profile_npu_event_sequences(
        lambda: buffer.fused_deep_moe(**fused_moe_args),
        FUSED_EVENT_PATTERNS,
        barrier_comm_profiling=True,
    )

    # Gather after both profiling windows have closed.
    profile_stats = gather_profile_stats(
        rank,
        summarize_profile_breakdown(baseline_steps),
        summarize_profile_durations(baseline_times),
        summarize_profile_durations(fused_times),
    )
    if rank == 0:
        print_profile_summary("A3", A3_BASELINE_STAGE_LABELS, *profile_stats)


# ======================== Distributed Entry ========================
def run_a3(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    group2 = dist.new_group(list(range(num_ranks)))

    shared_expert_rank_num = int(os.getenv("MOE_SHARED_EXPERT_RANK_NUM", 0))
    num_tokens, hidden, moe_intermediate_size = (
        args.num_tokens,
        args.hidden,
        args.moe_intermediate_size,
    )
    token_capacity = num_tokens
    if args.num_token_jitter:
        # The seed and rank define all lengths without a new collective.
        per_rank_num_tokens = [
            get_jittered_num_tokens(num_tokens, args.num_token_jitter, source_rank)
            for source_rank in range(num_ranks)
        ]
        num_tokens = per_rank_num_tokens[rank]
        token_capacity = max(per_rank_num_tokens)
        if rank == 0:
            print(
                f"A3 token jitter: per_rank_num_tokens={per_rank_num_tokens}, "
                f"token_capacity={token_capacity}",
                flush=True,
            )
    num_topk, num_experts = args.num_topk, args.num_experts
    use_experts = num_experts if shared_expert_rank_num == 0 else (num_experts - 1)
    use_ranks = num_ranks - shared_expert_rank_num
    num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(
        token_capacity, hidden, num_ranks, num_experts
    )
    buffer = Buffer(
        group,
        num_rdma_bytes=num_rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=use_experts // use_ranks if use_ranks > 0 else 1,
    )
    buffer2 = Buffer(
        group2,
        num_rdma_bytes=num_rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=use_experts // use_ranks if use_ranks > 0 else 1,
    )

    try:
        check_a3_fused_moe(
            num_tokens,
            hidden,
            moe_intermediate_size,
            use_experts,
            num_topk,
            rank,
            use_ranks,
            buffer,
            buffer2,
            args,
            token_capacity=token_capacity,
            seed=1,
        )
    except Exception:
        print(
            f"[Rank {rank}] exception captured before finalize:\n{traceback.format_exc()}",
            flush=True,
        )
        raise

    dist.barrier()
    dist.destroy_process_group()


# A5 MX

# A5 MX quantization is selected from the weight dtype. The API still
# requires a quant_mode compatibility argument.
FUSED_COMPAT_QUANT_MODE = 0
SINGLE_ACTIVE_TOPK_SEED = 2026
RANDOM_PROFILE_SEED = 2026

SMALL_OP_EVENT_PATTERNS = (
    ("MoeDistributeDispatchV2", "MoeDistributeDispatchV3"),
    (
        "GroupedMatmul",
        "GroupedMatMul",
        "aclnnGroupedMatmulV4_GroupedMatmul_GroupedMatmul",
    ),
    ("Swiglu", "SwiGlu"),
    ("DynamicMxQuant", "DynamicMXQuant"),
    (
        "GroupedMatmul",
        "GroupedMatMul",
        "aclnnGroupedMatmulV4_GroupedMatmul_GroupedMatmul",
    ),
    ("MoeDistributeCombineV2", "MoeDistributeCombineV3"),
)
SMALL_OP_EVENT_LABELS = ("Dispatch", "GMM1", "SwiGLU", "Requant", "GMM2", "Combine")
# Only the very first profiler warmup iteration gets this heavier burn-in.
# The extra work is intentionally excluded from final statistics and only
# exists to keep the device busy a bit longer before the profiled small-op
# iterations start.
SMALL_FIRST_WARMUP_GMM_BURN_IN_REPEATS = 100
# The burn-in matmul uses larger tensors than the routed path on purpose.
# Increasing dimensions tends to create a more stable device-side delay than
# simply increasing the repeat count of very small kernels.
SMALL_FIRST_WARMUP_MATMUL_DIM_SCALE = 4
ACCURACY_ATOL = 2.0
ACCURACY_RTOL = 0.02
PROFILE_DEBUG_HEAD_BYTES = 32
SITU_MAX_MISMATCH_RATIO = 1e-4


def maybe_cast_weight_to_nz(
    args: argparse.Namespace,
    weight: torch.Tensor,
    origin_dtype: torch.dtype,
    logical_shape: Tuple[int, int, int],
) -> torch.Tensor:
    """Convert a quantized weight to A5 FRACTAL_NZ storage.

    FP4 quantization returns packed bytes whose subsequent view as float4 is a
    recovery-format tensor.  CANN does not accept that recovery format as the
    input to npu_format_cast, so the layout conversion must happen first.
    """
    if args.weight_format != "NZ":
        return weight.view(origin_dtype)

    # Prefer the public enum when available; keep numeric 29 as a compatibility
    # fallback for torch_npu versions that do not expose Format.FRACTAL_NZ.
    npu_format = getattr(torch_npu, "Format", None)
    fractal_nz = getattr(npu_format, "FRACTAL_NZ", 29)
    packed_fp4 = args.quant == "fp4_e2m1"
    cast_input = weight if packed_fp4 else weight.view(origin_dtype)
    try:
        weight = torch_npu.npu_format_cast(cast_input, fractal_nz)
    except RuntimeError as exc:
        if packed_fp4:
            raise RuntimeError(
                "FP4-NZ input construction is unavailable in this CANN/PTA "
                "environment: packed FP4 npu_format_cast failed. "
                "The fused kernel was not invoked."
            ) from exc
        raise

    weight = weight.view(origin_dtype)
    format_code = torch_npu.get_npu_format(weight)
    if format_code != fractal_nz:
        raise RuntimeError(
            f"FP4/quantized NZ construction produced format {format_code}, "
            f"expected FRACTAL_NZ({fractal_nz})"
        )
    if packed_fp4:
        expected_bytes = (
            ((logical_shape[2] + 63) // 64)
            * ((logical_shape[1] + 15) // 16)
            * 16
            * 64
            // 2
            * logical_shape[0]
        )
        actual_bytes = weight.untyped_storage().nbytes()
        if actual_bytes < expected_bytes:
            raise RuntimeError(
                f"FP4-NZ storage is too small: got {actual_bytes} bytes, "
                f"expected at least {expected_bytes} for logical shape {logical_shape}"
            )
    return weight


def _quant_and_cast_weight(
    args: argparse.Namespace,
    shape: Tuple[int, int, int],
    quant_cfg: Dict[str, object],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a random fp weight, quantize it, apply NZ cast, and return (weight_q, scale)."""
    fp_weight = torch.rand(shape).bfloat16().npu() * 2 - 1
    weight_q, scale_raw = torch_npu.npu_dynamic_mx_quant(
        fp_weight, dst_type=quant_cfg["quant_dst_type"], axis=1
    )
    weight_q = maybe_cast_weight_to_nz(args, weight_q, quant_cfg["origin_dtype"], shape)
    scale = scale_raw.view(torch.float8_e8m0fnu)
    return weight_q, scale


def make_a5_inputs(
    rank: int,
    world_size: int,
    local_num_tokens: int,
    token_prefix_before_rank: int,
    candidate_experts: Sequence[int],
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    quant_cfg = get_mx_quant_config(args.quant)
    assert args.num_experts % world_size == 0
    local_experts = args.num_experts // world_size

    x = torch.rand((local_num_tokens, args.hidden)).bfloat16().npu() * 2 - 1
    if args.single_source_rank is not None and local_num_tokens > 0:
        topk_rng = random.Random(SINGLE_ACTIVE_TOPK_SEED + rank)
        sampled_rows = [
            torch.tensor(
                topk_rng.sample(candidate_experts, args.num_topk),
                dtype=torch.int32,
            )
            for _ in range(local_num_tokens)
        ]
        expert_ids = torch.stack(sampled_rows, dim=0).npu()
    else:
        expert_ids = torch.arange(
            token_prefix_before_rank * args.num_topk,
            (token_prefix_before_rank + local_num_tokens) * args.num_topk,
            dtype=torch.int32,
        ).view(local_num_tokens, args.num_topk)
        expert_ids = expert_ids.remainder(len(candidate_experts))
        if args.dst_ranks is not None:
            expert_ids = torch.tensor(candidate_experts, dtype=torch.int32)[
                expert_ids.long()
            ]
        expert_ids = expert_ids.npu()
    expert_scales = torch.rand(
        (local_num_tokens, args.num_topk), dtype=torch.float32
    ).npu()

    gmm1_weight, gmm1_scale = _quant_and_cast_weight(
        args,
        (local_experts, args.hidden, args.moe_intermediate_size * 2),
        quant_cfg,
    )

    gmm2_weight, gmm2_scale = _quant_and_cast_weight(
        args,
        (local_experts, args.moe_intermediate_size, args.hidden),
        quant_cfg,
    )

    return {
        "x": x,
        "expert_ids": expert_ids,
        "expert_scales": expert_scales,
        "gmm1_weight_q": gmm1_weight,
        "gmm1_weight_scale": gmm1_scale,
        "gmm2_weight_q": gmm2_weight,
        "gmm2_weight_scale": gmm2_scale,
    }


def make_small_warmup_burn_in_buffers(
    local_num_tokens: int, args: argparse.Namespace
) -> Tuple[torch.Tensor, torch.Tensor]:
    # These tensors are dedicated to the first warmup burn-in path and are not
    # consumed by the routed MoE computation. Keeping them separate makes the
    # functional path easier to reason about.
    dim_scale = SMALL_FIRST_WARMUP_MATMUL_DIM_SCALE
    lhs_rows = local_num_tokens * dim_scale
    shared_dim = args.hidden * dim_scale
    rhs_cols = args.moe_intermediate_size * dim_scale
    lhs = torch.rand((lhs_rows, shared_dim)).bfloat16().npu() * 2 - 1
    rhs = torch.rand((shared_dim, rhs_cols)).bfloat16().npu() * 2 - 1
    return lhs, rhs


def mask_a5_dropped_route(inputs, drop_col):
    if drop_col < 0:
        return inputs
    expert_ids = inputs["expert_ids"].clone()
    expert_scales = inputs["expert_scales"].clone()
    expert_ids[:, drop_col] = -1
    expert_scales[:, drop_col] = 0
    return {**inputs, "expert_ids": expert_ids, "expert_scales": expert_scales}


def make_small_op_padded_inputs(
    inputs: Dict[str, torch.Tensor],
    local_num_tokens: int,
    padded_num_tokens: int,
    *,
    drop_col: int = -1,
) -> Dict[str, torch.Tensor]:
    expert_ids, expert_scales = inputs["expert_ids"], inputs["expert_scales"]
    if drop_col >= 0:
        # MC2 uses a token mask. Pack only the surviving routes into its input.
        expert_ids = torch.cat(
            (expert_ids[:, :drop_col], expert_ids[:, drop_col + 1 :]), dim=1
        )
        expert_scales = torch.cat(
            (expert_scales[:, :drop_col], expert_scales[:, drop_col + 1 :]), dim=1
        )
    x_padded = torch.zeros(
        (padded_num_tokens, inputs["x"].shape[1]),
        dtype=inputs["x"].dtype,
        device=inputs["x"].device,
    )
    expert_ids_padded = torch.zeros(
        (padded_num_tokens, expert_ids.shape[1]),
        dtype=expert_ids.dtype,
        device=expert_ids.device,
    )
    expert_scales_padded = torch.zeros(
        (padded_num_tokens, expert_scales.shape[1]),
        dtype=expert_scales.dtype,
        device=expert_scales.device,
    )
    x_active_mask = torch.zeros(
        (padded_num_tokens,), dtype=torch.bool, device=inputs["x"].device
    )

    x_padded[:local_num_tokens] = inputs["x"]
    expert_ids_padded[:local_num_tokens] = expert_ids
    expert_scales_padded[:local_num_tokens] = expert_scales
    x_active_mask[:local_num_tokens] = True

    return {
        **inputs,
        "x": x_padded,
        "expert_ids": expert_ids_padded,
        "expert_scales": expert_scales_padded,
        "x_active_mask": x_active_mask,
        "padded_num_tokens": padded_num_tokens,
    }


def make_random_profile_cases(
    base_inputs: Dict[str, torch.Tensor],
    rank: int,
    world_size: int,
    local_num_tokens: int,
    padded_num_tokens: int,
    candidate_experts: Sequence[int],
    args: argparse.Namespace,
    total_case_count: Optional[int] = None,
) -> List[Dict[str, object]]:
    cases = []
    if total_case_count is None:
        total_case_count = args.num_warmups + args.num_tests
    for case_idx in range(total_case_count):
        case_seed = RANDOM_PROFILE_SEED + case_idx * world_size + rank
        torch_generator = torch.Generator(device="npu")
        torch_generator.manual_seed(case_seed)
        routing_rng = random.Random(case_seed)

        x = (
            torch.rand(
                (local_num_tokens, args.hidden),
                dtype=torch.float32,
                device="npu",
                generator=torch_generator,
            ).bfloat16()
            * 2
            - 1
        )
        expert_scales = torch.rand(
            (local_num_tokens, args.num_topk),
            dtype=torch.float32,
            device="npu",
            generator=torch_generator,
        )
        if local_num_tokens > 0:
            sampled_rows = [
                routing_rng.sample(candidate_experts, args.num_topk)
                for _ in range(local_num_tokens)
            ]
            expert_ids = torch.tensor(sampled_rows, dtype=torch.int32).npu()
        else:
            expert_ids = torch.empty((0, args.num_topk), dtype=torch.int32).npu()

        fused_inputs = {
            **base_inputs,
            "x": x,
            "expert_ids": expert_ids,
            "expert_scales": expert_scales,
        }
        fused_inputs = mask_a5_dropped_route(fused_inputs, args.topk_drop_col)
        cases.append(
            {
                "seed": case_seed,
                "fused_inputs": fused_inputs,
                "small_inputs": make_small_op_padded_inputs(
                    fused_inputs,
                    local_num_tokens,
                    padded_num_tokens,
                    drop_col=args.topk_drop_col,
                ),
            }
        )
    return cases


def make_fixed_profile_cases(
    base_inputs: Dict[str, torch.Tensor],
    rank: int,
    world_size: int,
    local_num_tokens: int,
    padded_num_tokens: int,
    candidate_experts: Sequence[int],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    """Create distinct tensor storage with identical values for every profile call.

    This mode separates cross-iteration state corruption from input-dependent
    numerical differences.  We intentionally clone only the per-call inputs;
    quantized weights remain shared and immutable.
    """
    total_case_count = args.num_warmups + args.num_tests
    source = make_random_profile_cases(
        base_inputs,
        rank,
        world_size,
        local_num_tokens,
        padded_num_tokens,
        candidate_experts,
        args,
        total_case_count=1,
    )[0]
    cases = []
    for case_idx in range(total_case_count):
        fused_inputs = dict(source["fused_inputs"])
        for name in ("x", "expert_ids", "expert_scales"):
            fused_inputs[name] = source["fused_inputs"][name].clone()
        small_inputs = make_small_op_padded_inputs(
            fused_inputs,
            local_num_tokens,
            padded_num_tokens,
            drop_col=args.topk_drop_col,
        )
        cases.append(
            {
                "seed": source["seed"],
                "fused_inputs": fused_inputs,
                "small_inputs": small_inputs,
                "fixed_values": True,
                "case_index": case_idx,
            }
        )
    return cases


def assert_unique_tensor_storage(tensors: List[torch.Tensor], name: str):
    data_ptrs = [tensor.data_ptr() for tensor in tensors if tensor.numel() > 0]
    if len(data_ptrs) != len(set(data_ptrs)):
        raise AssertionError(
            f"{name} must use distinct storage for every profile iteration"
        )


def format_tensor_head_bytes(
    tensor: torch.Tensor, max_bytes: int = PROFILE_DEBUG_HEAD_BYTES
) -> str:
    """Return a compact raw-byte preview after all profiled work is complete."""
    try:
        byte_tensor = tensor.detach().contiguous().cpu().view(torch.uint8).flatten()
        values = byte_tensor[:max_bytes].tolist()
        return " ".join(f"{int(value):02x}" for value in values)
    except Exception as exc:
        return f"<unavailable: {exc}>"


def print_profile_case_head_bytes(
    profile_cases: List[Dict[str, object]],
    small_results: List[Tuple[torch.Tensor, torch.Tensor]],
    fused_results: List[Tuple[torch.Tensor, torch.Tensor]],
    rank: int,
):
    """Print compact per-iteration input/output bytes for a failed profile."""
    print(
        f"[rank {rank}] profile debug tensor heads "
        f"(first {PROFILE_DEBUG_HEAD_BYTES} bytes; values are raw storage bytes):",
        flush=True,
    )
    input_names = ("x", "expert_ids", "expert_scales")
    case_count = min(len(profile_cases), len(small_results), len(fused_results))
    for case_idx in range(case_count):
        case = profile_cases[case_idx]
        print(
            f"[rank {rank}] iteration={case_idx}, seed={case.get('seed')}, "
            f"fixed={case.get('fixed_values', False)}",
            flush=True,
        )
        for side, inputs in (
            ("small_input", case.get("small_inputs", {})),
            ("fused_input", case.get("fused_inputs", {})),
        ):
            for input_name in input_names:
                tensor = inputs.get(input_name)
                if tensor is None:
                    continue
                print(
                    f"  {side}.{input_name}: dtype={tensor.dtype}, "
                    f"shape={tuple(tensor.shape)}, data_ptr=0x{tensor.data_ptr():x}, "
                    f"bytes={format_tensor_head_bytes(tensor)}",
                    flush=True,
                )
        small_output, small_counts = small_results[case_idx]
        fused_output, fused_counts = fused_results[case_idx]
        for side, tensor in (
            ("small_output", small_output),
            ("fused_output", fused_output),
            ("small_counts", small_counts),
            ("fused_counts", fused_counts),
        ):
            print(
                f"  {side}: dtype={tensor.dtype}, shape={tuple(tensor.shape)}, "
                f"data_ptr=0x{tensor.data_ptr():x}, "
                f"bytes={format_tensor_head_bytes(tensor)}",
                flush=True,
            )


def validate_random_profile_results(
    profile_cases: List[Dict[str, object]],
    small_results: List[Tuple[torch.Tensor, torch.Tensor]],
    fused_results: List[Tuple[torch.Tensor, torch.Tensor]],
    rank: int,
    world_size: int,
    local_num_tokens: int,
    padded_num_tokens: int,
    local_experts: int,
    args: argparse.Namespace,
):
    local_error = None
    total_case_count = args.num_warmups + args.num_tests
    try:
        if len(profile_cases) != total_case_count:
            raise AssertionError(
                f"profile case count mismatch: expected={total_case_count}, actual={len(profile_cases)}"
            )
        if (
            len(small_results) != total_case_count
            or len(fused_results) != total_case_count
        ):
            raise AssertionError(
                "profile result count mismatch: "
                f"expected={total_case_count}, small={len(small_results)}, fused={len(fused_results)}"
            )

        for input_name in ("x", "expert_ids", "expert_scales"):
            assert_unique_tensor_storage(
                [case["fused_inputs"][input_name] for case in profile_cases],
                f"random profile fused input {input_name}",
            )
            assert_unique_tensor_storage(
                [case["small_inputs"][input_name] for case in profile_cases],
                f"random profile small-op input {input_name}",
            )
        assert_unique_tensor_storage(
            [result[0] for result in small_results], "random profile small-op output"
        )
        assert_unique_tensor_storage(
            [result[0] for result in fused_results], "random profile fused output"
        )
        assert_unique_tensor_storage(
            [result[1] for result in small_results], "random profile small-op counts"
        )
        assert_unique_tensor_storage(
            [result[1] for result in fused_results], "random profile fused counts"
        )

        first_formal = None
        for test_idx in range(args.num_tests):
            result_idx = args.num_warmups + test_idx
            case = profile_cases[result_idx]
            small_output, small_counts = small_results[result_idx]
            fused_output, fused_counts = fused_results[result_idx]
            valid_small_output = small_output[:local_num_tokens]
            valid_fused_output = fused_output[:local_num_tokens]
            valid_small_nonfinite_count = (
                (~torch.isfinite(valid_small_output)).sum().item()
            )
            valid_fused_nonfinite_count = (
                (~torch.isfinite(valid_fused_output)).sum().item()
            )
            # The small-op baseline pads variable per-rank inputs. Its masked
            # padding rows have no output semantics and may contain NaNs.
            padded_small_nan_count = (
                torch.isnan(small_output[local_num_tokens:]).sum().item()
            )
            avg_diff, max_diff, cosine_diff = summarize_output_diff(
                valid_small_output, valid_fused_output
            )
            same_round_error = None

            fixed_cross_details = None
            if case.get("fixed_values", False):
                comparisons = (
                    ("small", valid_small_output.float(), {"atol": 0.0, "rtol": 0.0}),
                    ("fused", valid_fused_output.float(), {"atol": 0.0, "rtol": 0.0}),
                    ("small_counts", small_counts, {}),
                    ("fused_counts", fused_counts, {}),
                )
                if first_formal is None:
                    first_formal = {
                        name: tensor.clone() for name, tensor, _ in comparisons
                    }
                else:
                    cross_errors = dict.fromkeys(first_formal)
                    for name, tensor, tolerance in comparisons:
                        try:
                            torch.testing.assert_close(
                                tensor, first_formal[name], **tolerance
                            )
                        except Exception as exc:
                            cross_errors[name] = str(exc).splitlines()[0]
                    if any(cross_errors.values()):
                        fixed_cross_details = ", ".join(
                            f"{name}={error!r}" for name, error in cross_errors.items()
                        )

            try:
                assert small_output.shape == (padded_num_tokens, args.hidden)
                assert fused_output.shape == (local_num_tokens, args.hidden)
                assert small_output.dtype == torch.bfloat16
                assert fused_output.dtype == torch.bfloat16
                assert small_counts.shape == (local_experts,)
                assert fused_counts.shape == (local_experts,)
                assert valid_small_nonfinite_count == 0
                assert valid_fused_nonfinite_count == 0
                torch.testing.assert_close(small_counts, fused_counts)
                if local_num_tokens > 0:
                    try:
                        torch.testing.assert_close(
                            valid_small_output.float(),
                            valid_fused_output.float(),
                            atol=ACCURACY_ATOL,
                            rtol=ACCURACY_RTOL,
                        )
                    except Exception as exc:
                        same_round_error = str(exc).splitlines()[0]
                        raise AssertionError(
                            f"small_vs_fused mismatch: {same_round_error}"
                        ) from exc
                if fixed_cross_details is not None:
                    raise AssertionError(
                        f"fixed-value cross-iteration mismatch: {fixed_cross_details}"
                    )
            except Exception as exc:
                local_error = (
                    f"[rank {rank}] profile accuracy failed: "
                    f"performance_iteration={test_idx}, result_index={result_idx}, "
                    f"seed={case['seed']}, local_num_tokens={local_num_tokens}, "
                    f"avg_diff={avg_diff:.6f}, max_diff={max_diff:.6f}, "
                    f"calc_diff={cosine_diff:.6f}, "
                    f"valid_small_nonfinite_count={valid_small_nonfinite_count}, "
                    f"valid_fused_nonfinite_count={valid_fused_nonfinite_count}, "
                    f"padded_small_nan_count={padded_small_nan_count}, "
                    f"expert_ids={case['fused_inputs']['expert_ids'].cpu().tolist()}, "
                    f"small_counts={small_counts.cpu().tolist()}, "
                    f"fused_counts={fused_counts.cpu().tolist()}, "
                    f"comparison={'small_vs_fused' if same_round_error else 'profile'}: {exc}"
                )
                if fixed_cross_details is not None:
                    local_error += f", fixed_cross_iteration={{{fixed_cross_details}}}"
                break
    except Exception as exc:
        local_error = f"[rank {rank}] random profile validation setup failed: {exc}"

    failure_flag = torch.tensor(
        [1 if local_error is not None else 0], dtype=torch.int32, device="npu"
    )
    dist.all_reduce(failure_flag, op=dist.ReduceOp.SUM)
    if failure_flag.item() != 0:
        if local_error is not None:
            print(local_error, flush=True)
            print_profile_case_head_bytes(
                profile_cases, small_results, fused_results, rank
            )
        dist.barrier()
        raise AssertionError(
            f"Random profile accuracy validation failed on {failure_flag.item()} of {world_size} ranks"
        )
    if rank == 0:
        print(
            f"Random profile accuracy check passed for {args.num_tests} performance iterations.",
            flush=True,
        )


def run_buffer_fused(
    buffer: Buffer,
    inputs: Dict[str, torch.Tensor],
    num_max_dispatch_tokens_per_rank: int,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, torch.Tensor]:
    output, ep_recv_count = buffer.fused_deep_moe(
        inputs["x"],
        inputs["expert_ids"],
        inputs["expert_scales"],
        inputs["gmm1_weight_q"],
        inputs["gmm1_weight_scale"],
        inputs["gmm2_weight_q"],
        inputs["gmm2_weight_scale"],
        num_max_dispatch_tokens_per_rank,
        args.num_experts,
        FUSED_COMPAT_QUANT_MODE,
        profile_enable=False,
        activation=args.activation,
        beta=args.beta,
        linear_beta=args.linear_beta,
    )
    return output, ep_recv_count


def summarize_profile_durations(durations_s) -> Tuple[float, float, float]:
    return (
        float(durations_s.mean()),
        float(durations_s.min()),
        float(durations_s.max()),
    )


def summarize_profile_breakdown(step_durations_s) -> List[Tuple[float, float, float]]:
    return [
        summarize_profile_durations(step_durations_s[:, idx])
        for idx in range(step_durations_s.shape[1])
    ]


def gather_profile_stats(rank, breakdown_stats, small_stats, fused_stats):
    local = torch.tensor(
        [*breakdown_stats, small_stats, fused_stats], dtype=torch.float32, device="npu"
    )
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    if rank == 0:
        by_rank = torch.stack(gathered)
        return by_rank[:, :-2], by_rank[:, -2], by_rank[:, -1]


def print_comm_overlap_rate(small_time, fused_time, dispatch_avg, combine_avg):
    # Communication overlap rate is reported as a coarse derived metric using
    # mean-over-ranks averages:
    #   (small_total - fused_total) / (dispatch + combine)
    # It is intended for cross-run trend comparison rather than as a strict
    # micro-kernel efficiency metric.
    denom = dispatch_avg + combine_avg
    if denom <= 0:
        print("communication overlap rate: N/A (dispatch + combine <= 0)", flush=True)
        return
    overlap_rate = (small_time - fused_time) / denom
    print(
        "communication overlap rate: "
        f"(({small_time * 1e6:.2f} - {fused_time * 1e6:.2f}) / "
        f"({dispatch_avg * 1e6:.2f} + {combine_avg * 1e6:.2f})) = {overlap_rate:.4f}",
        flush=True,
    )


def print_stats_table(
    title: str, rows: List[Tuple[str, Tuple[float, float, float], float]]
):
    print_table(
        title,
        ("Stage", "Avg (us)", "Min (us)", "Max (us)", "Share %"),
        [
            (
                name,
                *(f"{value * 1e6:.2f}" for value in stats),
                "-" if ratio is None else f"{ratio:.2f}%",
            )
            for name, stats, ratio in rows
        ],
    )


def build_small_rows(
    total_stats: Tuple[float, float, float],
    breakdown_stats: List[Tuple[float, float, float]],
    *,
    stage_labels=SMALL_OP_EVENT_LABELS,
) -> List[Tuple[str, Tuple[float, float, float], float]]:
    rows = []
    for label, stats_tuple in zip(stage_labels, breakdown_stats):
        ratio_pct = (
            stats_tuple[0] / total_stats[0] * 100.0 if total_stats[0] > 0 else 0.0
        )
        rows.append((label, stats_tuple, ratio_pct))
    rows.append(("total", total_stats, 100.0))
    return rows


def print_profile_summary(
    platform, stage_labels, breakdown_by_rank, small_by_rank, fused_by_rank
):
    total_small_stats = tuple(small_by_rank.mean(dim=0).tolist())
    total_fused_stats = tuple(fused_by_rank.mean(dim=0).tolist())
    mean_breakdown_stats = [
        tuple(row) for row in breakdown_by_rank.mean(dim=0).tolist()
    ]
    print("Profiled NPU op time:", flush=True)
    print_stats_table(
        "small-op breakdown (mean over ranks):",
        build_small_rows(
            total_small_stats, mean_breakdown_stats, stage_labels=stage_labels
        ),
    )
    print_stats_table(
        "fused buffer path (mean over ranks):", [("fused", total_fused_stats, 100.0)]
    )
    small_time, fused_time = total_small_stats[0], total_fused_stats[0]
    if small_time > 0 and fused_time > 0:
        print(
            f"speedup={small_time / fused_time:.4f}x, "
            f"delta_pct={(fused_time / small_time - 1) * 100:.2f}%",
            flush=True,
        )
    else:
        print("speedup=N/A, delta_pct=N/A", flush=True)
    rank_times = torch.cat(
        (breakdown_by_rank[:, :, 0], small_by_rank[:, :1], fused_by_rank[:, :1]), dim=1
    )
    print_rank_timing_table(platform, stage_labels, rank_times.cpu().tolist())
    print_comm_overlap_rate(
        small_time,
        fused_time,
        mean_breakdown_stats[stage_labels.index("Dispatch")][0],
        mean_breakdown_stats[stage_labels.index("Combine")][0],
    )


def print_per_rank_profile_tables(
    gathered_small, gathered_small_breakdown, gathered_fused
):
    for rank_idx, (small, breakdown, fused) in enumerate(
        zip(gathered_small, gathered_small_breakdown, gathered_fused)
    ):
        small_stats = tuple(small.cpu().tolist())
        fused_stats = tuple(fused.cpu().tolist())
        print_stats_table(
            f"small-op breakdown (rank {rank_idx}):",
            build_small_rows(
                small_stats, [tuple(row) for row in breakdown.cpu().tolist()]
            ),
        )
        print_stats_table(
            f"fused buffer path (rank {rank_idx}):",
            [("fused", fused_stats, 100.0)],
        )

        speedup = small_stats[0] / fused_stats[0]
        delta_pct = (fused_stats[0] - small_stats[0]) / small_stats[0] * 100.0
        print(
            f"[rank {rank_idx}] small_total_avg_us={small_stats[0] * 1e6:.2f}, "
            f"fused_avg_us={fused_stats[0] * 1e6:.2f}, "
            f"speedup={speedup:.4f}x, delta_pct={delta_pct:.2f}%",
            flush=True,
        )


def print_fused_counts_table(gathered_fused_counts: List[torch.Tensor]):
    print("fused counts (per rank):", flush=True)
    print("| Rank | Local Experts | Fused Counts         | Sum |", flush=True)
    print("|-----:|--------------:|----------------------|----:|", flush=True)
    for rank_idx, counts in enumerate(gathered_fused_counts):
        counts_list = [int(v) for v in counts.cpu().tolist()]
        print(
            f"| {rank_idx:>4} | {len(counts_list):>13} | {str(counts_list):<20} | {sum(counts_list):>3} |",
            flush=True,
        )


def summarize_output_diff(
    reference: torch.Tensor, actual: torch.Tensor
) -> Tuple[float, float, float]:
    if reference.numel() == 0:
        return 0.0, 0.0, 0.0
    # Compute diagnostics on CPU because A5 does not support FP64 and silently
    # downcasts calc_diff's double arithmetic to FP32.
    reference_f = reference.float().cpu()
    actual_f = actual.float().cpu()
    _, rel_diff = output_errors(reference_f, actual_f)
    avg_diff = torch.mean(rel_diff).item()
    max_diff = torch.max(rel_diff).item()
    cosine_diff = calc_diff(reference_f, actual_f)
    return avg_diff, max_diff, cosine_diff


def output_errors(reference, actual):
    abs_error = (actual - reference).abs()
    reference_abs = torch.where(reference == 0, 1e-8, reference.abs())
    return abs_error, abs_error / reference_abs


def summarize_output_accuracy(reference, actual):
    """Summarize CPU FP32 outputs, with FP64 accumulation in calc_diff."""
    if reference.numel() == 0:
        return (math.nan,) * 5, (math.nan,) * 4
    abs_error, rel_error = output_errors(reference, actual)
    baseline_abs, fused_abs = reference.abs(), actual.abs()
    error_stats = (
        abs_error.mean().item(),
        abs_error.max().item(),
        rel_error.mean().item(),
        rel_error.max().item(),
        calc_diff(reference, actual),
    )
    magnitudes = (
        baseline_abs.mean().item(),
        baseline_abs.max().item(),
        fused_abs.mean().item(),
        fused_abs.max().item(),
    )
    return error_stats, magnitudes


def get_round_robin_expert_counts(
    num_tokens: int,
    num_topk: int,
    candidate_experts: Sequence[int],
    first_expert: int,
    local_experts: int,
    drop_col: int = -1,
) -> List[int]:
    # Every complete rotation visits each eligible expert once.
    num_slots = num_tokens * num_topk
    pool_size = len(candidate_experts)
    full_cycles, remaining = divmod(num_slots, pool_size)
    counts = [0] * local_experts
    for position, expert_id in enumerate(candidate_experts):
        local_id = expert_id - first_expert
        if 0 <= local_id < local_experts:
            counts[local_id] = full_cycles + int(position < remaining)
    if drop_col >= 0:
        for slot in range(drop_col, num_slots, num_topk):
            local_id = candidate_experts[slot % pool_size] - first_expert
            if 0 <= local_id < local_experts:
                counts[local_id] -= 1
    return counts


@torch.inference_mode()
def run_a5(local_rank: int, num_processes: int, args: argparse.Namespace):
    group_small = None
    group_fused = None
    rank = local_rank
    try:
        rank, world_size, _ = init_dist(local_rank, num_processes)
        torch.manual_seed(2026 + rank)
        ranks = list(range(world_size))
        group_fused = dist.new_group(ranks)
        group_small = dist.new_group(ranks)
        buffer = Buffer(group_fused, low_latency_mode=True)

        candidate_experts = get_destination_experts(
            args.dst_ranks, args.num_experts, world_size, args.num_topk
        )
        source_rank = args.single_source_rank
        if source_rank is not None:
            local_num_tokens = int(rank == source_rank)
        else:
            local_num_tokens = get_jittered_num_tokens(
                args.num_tokens, args.num_token_jitter, rank
            )
        local_num_tokens_tensor = torch.tensor(
            [local_num_tokens], dtype=torch.int64, device="npu"
        )
        gathered_num_tokens = [
            torch.empty_like(local_num_tokens_tensor) for _ in range(world_size)
        ]
        dist.all_gather(gathered_num_tokens, local_num_tokens_tensor)
        all_num_tokens = [int(t.item()) for t in gathered_num_tokens]
        real_global_bs = sum(all_num_tokens)
        padded_num_tokens = max(all_num_tokens)
        small_op_global_bs = padded_num_tokens * world_size
        token_prefix_before_rank = sum(all_num_tokens[:rank])
        has_valid_tokens = local_num_tokens > 0

        inputs = make_a5_inputs(
            rank,
            world_size,
            local_num_tokens,
            token_prefix_before_rank,
            candidate_experts,
            args,
        )
        inputs = mask_a5_dropped_route(inputs, args.topk_drop_col)
        small_op_inputs = make_small_op_padded_inputs(
            inputs, local_num_tokens, padded_num_tokens, drop_col=args.topk_drop_col
        )
        warmup_burn_in_buffers = make_small_warmup_burn_in_buffers(
            local_num_tokens, args
        )
        hcomm_name_small = group_small._get_backend(
            torch.device("npu")
        ).get_hccl_comm_name(rank)
        local_experts = args.num_experts // world_size
        first_expert = rank * local_experts
        if source_rank is None:
            expected_counts = get_round_robin_expert_counts(
                real_global_bs,
                args.num_topk,
                candidate_experts,
                first_expert,
                local_experts,
                drop_col=args.topk_drop_col,
            )
        else:
            if has_valid_tokens:
                active_topk = inputs["expert_ids"][0].contiguous()
            else:
                active_topk = torch.empty(
                    args.num_topk, dtype=torch.int32, device="npu"
                )
            dist.broadcast(active_topk, src=source_rank)
            active_topk_experts = [
                expert_id for expert_id in active_topk.tolist() if expert_id >= 0
            ]
            expected_counts = [
                active_topk_experts.count(expert_id)
                for expert_id in range(first_expert, first_expert + local_experts)
            ]
        expected_counts = torch.tensor(expected_counts, dtype=torch.int32, device="npu")
        if rank == 0:
            print(
                "Config: "
                f"num_processes={num_processes}, "
                f"base_num_tokens={args.num_tokens}, "
                f"single_source_rank={source_rank}, "
                f"dst_ranks={args.dst_ranks}, "
                f"num_token_jitter={args.num_token_jitter}, "
                f"num_token_jitter_seed={NUM_TOKEN_JITTER_SEED}, "
                f"per_rank_num_tokens={all_num_tokens}, "
                f"padded_num_tokens={padded_num_tokens}, "
                f"real_global_bs={real_global_bs}, "
                f"small_op_global_bs={small_op_global_bs}, "
                f"hidden={args.hidden}, "
                f"moe_intermediate_size={args.moe_intermediate_size}, "
                f"num_experts={args.num_experts}, "
                f"num_topk={args.num_topk}, "
                f"topk_drop_col={args.topk_drop_col}, "
                f"weight_format={args.weight_format}, "
                f"quant={args.quant}, activation={args.activation}, "
                f"beta={args.beta}, linear_beta={args.linear_beta}, "
                f"num_warmups={args.num_warmups}, "
                f"num_tests={args.num_tests}, "
                f"small_first_warmup_gmm_burn_in_repeats={SMALL_FIRST_WARMUP_GMM_BURN_IN_REPEATS}",
                flush=True,
            )
            if source_rank is not None:
                empty_source_ranks = [
                    idx for idx in range(world_size) if idx != source_rank
                ]
                print(
                    f"Single-source case: source_rank={source_rank}, "
                    f"empty_source_ranks={empty_source_ranks}",
                    flush=True,
                )
                active_topk_ranks = [
                    expert_id // local_experts for expert_id in active_topk_experts
                ]
                print(
                    "Randomized single-active topk: "
                    f"seed={SINGLE_ACTIVE_TOPK_SEED}, "
                    f"active_token_topk_experts={active_topk_experts}, "
                    f"active_token_topk_ranks={active_topk_ranks}",
                    flush=True,
                )

        small_output, small_counts = run_small_op_baseline(
            small_op_inputs,
            hcomm_name_small,
            rank,
            world_size,
            small_op_global_bs,
            args,
        )
        fused_output, fused_counts = run_buffer_fused(
            buffer, inputs, padded_num_tokens, args
        )
        torch.npu.synchronize()

        is_situ = args.activation == "situ"
        mismatch_ratio = math.nan
        validation_error = None
        try:
            assert small_output.shape == (padded_num_tokens, args.hidden)
            assert fused_output.shape == (local_num_tokens, args.hidden)
            assert small_output.dtype == torch.bfloat16
            assert fused_output.dtype == torch.bfloat16
            assert small_counts.shape == (local_experts,)
            assert fused_counts.shape == (local_experts,)
            valid_small_output = small_output[:local_num_tokens]
            valid_fused_output = fused_output[:local_num_tokens]
            assert (
                torch.isfinite(valid_small_output).all().item()
            ), "small output is non-finite"
            assert (
                torch.isfinite(valid_fused_output).all().item()
            ), "fused output is non-finite"

            torch.testing.assert_close(small_counts, fused_counts)
            torch.testing.assert_close(fused_counts, expected_counts)
            small_cpu = valid_small_output.float().cpu()
            fused_cpu = valid_fused_output.float().cpu()
            error_stats, magnitudes = summarize_output_accuracy(small_cpu, fused_cpu)
            if has_valid_tokens and is_situ:
                abs_error = (small_cpu - fused_cpu).abs()
                tolerance = ACCURACY_ATOL + ACCURACY_RTOL * fused_cpu.abs()
                mismatch_ratio = (abs_error > tolerance).float().mean().item()
                # SiTU's baseline and fused path use different implementations
                # before MX quantization. Check both cosine diff and outliers.
                quant_type = "fp4" if args.quant.startswith("fp4") else "fp8"
                diff_threshold = get_diff_threshold(quant_type)
                cosine_diff = error_stats[-1]
                if (
                    cosine_diff >= diff_threshold
                    or mismatch_ratio > SITU_MAX_MISMATCH_RATIO
                ):
                    raise AssertionError(
                        f"SiTU accuracy failed on rank {rank}: "
                        f"calc_diff={cosine_diff:.8e} (limit {diff_threshold}), "
                        f"mismatch_ratio={mismatch_ratio:.8e} "
                        f"(limit {SITU_MAX_MISMATCH_RATIO})"
                    )
            elif has_valid_tokens:
                torch.testing.assert_close(
                    valid_small_output.float(),
                    valid_fused_output.float(),
                    atol=ACCURACY_ATOL,
                    rtol=ACCURACY_RTOL,
                )
            del small_cpu, fused_cpu
            recv_diff = (fused_counts - expected_counts).abs().float()
            count_mean = recv_diff.mean().item()
            count_max = recv_diff.max().item()
        except Exception as exc:
            validation_error = exc
            print(
                f"[Rank {rank}] A5 accuracy validation failed:\n{traceback.format_exc()}",
                flush=True,
            )

        # Every rank must agree on validation before entering the report gathers.
        failure_flag = torch.tensor(
            [int(validation_error is not None)], dtype=torch.int32, device="npu"
        )
        dist.all_reduce(failure_flag, op=dist.ReduceOp.SUM)
        failed_ranks = failure_flag.item()
        if validation_error is not None:
            raise validation_error
        if failed_ranks:
            raise AssertionError(
                f"A5 accuracy validation failed on {failed_ranks} of {world_size} ranks"
            )

        gathered_accuracy = gather_rank_accuracy(
            error_stats,
            magnitudes,
            count_mean,
            count_max,
            *((mismatch_ratio,) if is_situ else ()),
        )
        gathered_fused_counts = [
            torch.empty_like(fused_counts) for _ in range(world_size)
        ]
        dist.all_gather(gathered_fused_counts, fused_counts)
        if rank == 0:
            print_accuracy_tables(
                "A5", torch.stack(gathered_accuracy).cpu().tolist(), situ=is_situ
            )
            print_fused_counts_table(gathered_fused_counts)

        dist.barrier()
        if args.event_timing:
            # Use the same NPU Event helper as MegaMoe --enable-performance.
            # bench discards its first timed sample, so request one extra.
            event_stats = bench(
                lambda: run_buffer_fused(buffer, inputs, padded_num_tokens, args),
                num_warmups=args.num_warmups,
                num_tests=args.num_tests + 1,
                sync_fn=dist.barrier,
            )
            event_stats_tensor = torch.tensor(
                event_stats, dtype=torch.float32, device="npu"
            )
            gathered_event_stats = [
                torch.empty_like(event_stats_tensor) for _ in range(world_size)
            ]
            dist.all_gather(gathered_event_stats, event_stats_tensor)
            if rank == 0:
                mean_event_stats = torch.stack(gathered_event_stats).mean(dim=0)
                print_stats_table(
                    "fused buffer path (NPU events, mean over ranks):",
                    [("fused", tuple(mean_event_stats.cpu().tolist()), 100.0)],
                )
                if args.print_per_rank_profile:
                    for rank_idx, rank_stats in enumerate(gathered_event_stats):
                        print_stats_table(
                            f"fused buffer path (NPU events, rank {rank_idx}):",
                            [("fused", tuple(rank_stats.cpu().tolist()), 100.0)],
                        )
            return
        if args.activation == "situ":
            return

        profile_cases = None
        small_profile_inputs = repeat(small_op_inputs)
        fused_profile_inputs = repeat(inputs)
        small_profile_results = []
        fused_profile_results = []
        if args.random_profile_cases or args.fixed_profile_cases:
            case_builder = (
                make_fixed_profile_cases
                if args.fixed_profile_cases
                else make_random_profile_cases
            )
            profile_cases = case_builder(
                inputs,
                rank,
                world_size,
                local_num_tokens,
                padded_num_tokens,
                candidate_experts,
                args,
            )
            small_profile_inputs = (case["small_inputs"] for case in profile_cases)
            fused_profile_inputs = (case["fused_inputs"] for case in profile_cases)
            # Keep random input construction outside both profiler regions.
            torch.npu.synchronize()
            if rank == 0:
                print(
                    f"{'Fixed' if args.fixed_profile_cases else 'Random'} profile cases prepared: "
                    f"count={len(profile_cases)}, seed={RANDOM_PROFILE_SEED}",
                    flush=True,
                )

        small_profile_call_idx = 0

        def small_profile_fn():
            nonlocal small_profile_call_idx
            # Only the first warmup iteration gets the extra burn-in.
            # All later warmups and all counted iterations run the normal
            # small-op path so the reported profiler statistics remain
            # comparable to real steady-state execution.
            gmm_burn_in_repeats = (
                SMALL_FIRST_WARMUP_GMM_BURN_IN_REPEATS
                if small_profile_call_idx == 0 and args.num_warmups > 0
                else 1
            )
            small_profile_call_idx += 1
            result = run_small_op_baseline(
                next(small_profile_inputs),
                hcomm_name_small,
                rank,
                world_size,
                small_op_global_bs,
                args,
                gmm_burn_in_repeats=gmm_burn_in_repeats,
                warmup_burn_in_buffers=warmup_burn_in_buffers,
            )
            if profile_cases is not None:
                small_profile_results.append(result)

        small_durations, _, _, small_step_durations, _ = profile_npu_event_sequences(
            small_profile_fn,
            SMALL_OP_EVENT_PATTERNS,
            num_warmups=args.num_warmups,
            num_tests=args.num_tests,
            suppress_kineto_output=True,
        )
        small_stats = summarize_profile_durations(small_durations)
        small_breakdown_stats = summarize_profile_breakdown(small_step_durations)
        dist.barrier()

        fused_profile_call_idx = 0

        def fused_profile_fn():
            nonlocal fused_profile_call_idx
            # Insert extra device work only between the first and second
            # fused warmup iterations. This keeps warmup #0 on the normal
            # fused path while giving the host more time before warmup #1.
            if (
                fused_profile_call_idx == 1
                and args.num_warmups >= 2
                and warmup_burn_in_buffers is not None
            ):
                burn_in_lhs, burn_in_rhs = warmup_burn_in_buffers
                for _ in range(SMALL_FIRST_WARMUP_GMM_BURN_IN_REPEATS):
                    _ = torch.matmul(burn_in_lhs, burn_in_rhs)
            fused_profile_call_idx += 1
            result = run_buffer_fused(
                buffer, next(fused_profile_inputs), padded_num_tokens, args
            )
            if profile_cases is not None:
                fused_profile_results.append(result)

        fused_durations, _, _, _, _ = profile_npu_event_sequences(
            fused_profile_fn,
            FUSED_EVENT_PATTERNS,
            num_warmups=args.num_warmups,
            num_tests=args.num_tests,
            suppress_kineto_output=True,
        )
        fused_stats = summarize_profile_durations(fused_durations)
        dist.barrier()

        if profile_cases is not None:
            validate_random_profile_results(
                profile_cases,
                small_profile_results,
                fused_profile_results,
                rank,
                world_size,
                local_num_tokens,
                padded_num_tokens,
                local_experts,
                args,
            )
            dist.barrier()

        profile_stats = gather_profile_stats(
            rank, small_breakdown_stats, small_stats, fused_stats
        )
        if rank == 0:
            breakdown_by_rank, small_by_rank, fused_by_rank = profile_stats
            print_profile_summary("A5", SMALL_OP_EVENT_LABELS, *profile_stats)
            if source_rank is not None:
                print_stats_table(
                    f"small-op breakdown (source rank {source_rank}):",
                    build_small_rows(
                        tuple(small_by_rank[source_rank].tolist()),
                        [tuple(row) for row in breakdown_by_rank[source_rank].tolist()],
                    ),
                )
                print_stats_table(
                    f"fused buffer path (source rank {source_rank}):",
                    [("fused", tuple(fused_by_rank[source_rank].tolist()), 100.0)],
                )
            if args.print_per_rank_profile:
                print_per_rank_profile_tables(
                    small_by_rank, breakdown_by_rank, fused_by_rank
                )
    except Exception:
        print(
            f"[Rank {rank}] exception captured before finalize:\n{traceback.format_exc()}",
            flush=True,
        )
        raise
    finally:
        if dist.is_initialized():
            if group_small is not None:
                dist.destroy_process_group(group_small)
            if group_fused is not None:
                dist.destroy_process_group(group_fused)
            dist.destroy_process_group()


# Command-line entry


def add_a3_arguments(parser):
    parser.add_argument(
        "--topk-drop-prob",
        dest="topk_drop_prob",
        type=float,
        default=0.0,
        help="Probability of randomly dropping a top-k index (set to -1).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug logging.",
    )


def add_a5_arguments(parser):
    parser.add_argument(
        "--quant",
        choices=MX_QUANT_MODE_NAMES,
        default="fp8_e4m3",
        help="A5 MX quantization format.",
    )
    parser.add_argument(
        "--single-source-rank",
        "--single-active-rank",
        type=int,
        help="Only this source rank has 1 real token. All other sources have 0 tokens.",
    )
    parser.add_argument(
        "--num-warmups",
        type=int,
        default=5,
        help="Number of profiler or NPU Event warmup iterations.",
    )
    parser.add_argument(
        "--num-tests",
        type=int,
        default=30,
        help="Number of counted performance iterations.",
    )
    parser.add_argument(
        "--event-timing",
        action="store_true",
        help=(
            "Time the fused buffer call with NPU events instead of exporting a "
            "profiler trace; matches MegaMoe --enable-performance."
        ),
    )
    parser.add_argument(
        "--weight-format",
        choices=("ND", "NZ"),
        default="ND",
        help="Storage format for quantized GMM weights.",
    )
    parser.add_argument(
        "--print-per-rank-profile",
        action="store_true",
        help="Print per-rank performance tables in addition to the mean-over-ranks summary.",
    )
    parser.add_argument(
        "--activation",
        choices=("swiglu", "situ"),
        default="swiglu",
        help="Activation used for both correctness and performance comparisons.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=4.0,
        help="SiTU gate saturation bound.",
    )
    parser.add_argument(
        "--linear-beta",
        type=float,
        default=25.0,
        help="SiTU up saturation bound.",
    )
    parser.add_argument(
        "--no-linear-beta",
        action="store_true",
        help="Disable SiTU up saturation (pass linear_beta=None).",
    )
    profile_cases = parser.add_mutually_exclusive_group()
    profile_cases.add_argument(
        "--random-profile-cases",
        action="store_true",
        help="Validate distinct randomized inputs on each profiler iteration.",
    )
    profile_cases.add_argument(
        "--fixed-profile-cases",
        action="store_true",
        help="Validate identical inputs in distinct storage on each profiler iteration.",
    )


def validate_a5_args(args, parser):
    if args.no_linear_beta:
        args.linear_beta = None
    if args.activation == "situ":
        if not args.beta > 0:
            parser.error("--beta must be positive for SiTU")
        if args.linear_beta is not None and not args.linear_beta > 0:
            parser.error("--linear-beta must be positive for SiTU")

    gmm1_hidden = 2 * args.moe_intermediate_size
    if args.num_experts % args.num_processes != 0:
        parser.error("--num-experts must be divisible by --num-processes")
    if args.single_source_rank is not None and not (
        0 <= args.single_source_rank < args.num_processes
    ):
        parser.error("--single-source-rank must be in [0, --num-processes - 1]")
    if not 1 <= args.num_topk <= min(args.num_experts, 16):
        parser.error("--num-topk must be in [1, min(--num-experts, 16)]")
    if not 1 <= args.num_tokens <= 256:
        parser.error("--num-tokens must be in [1, 256]")
    if args.single_source_rank is not None and args.num_token_jitter > 0:
        parser.error("--single-source-rank cannot be combined with --num-token-jitter")
    if not 512 <= args.hidden <= 8192:
        parser.error("--hidden must be in [512, 8192]")
    if not 1024 <= gmm1_hidden <= 7168 or gmm1_hidden % 1024 != 0:
        parser.error(
            "2 * --moe-intermediate-size must be in [1024, 7168] and divisible by 1024"
        )
    if args.num_warmups < 0:
        parser.error("--num-warmups must be non-negative")
    if args.num_tests <= 0:
        parser.error("--num-tests must be positive")
    if (args.random_profile_cases or args.fixed_profile_cases) and (
        args.event_timing or args.activation == "situ"
    ):
        parser.error("profile cases require SwiGLU profiler timing")
    if args.quant == "fp4_e2m1" and args.hidden % 2 != 0:
        parser.error("--hidden must be even when --quant is fp4_e2m1")


def detect_test_platform():
    device_name = torch_npu.npu.get_device_name(0)
    soc_name = device_name.strip().lower()
    if soc_name.startswith(("ascend910_93", "ascend910c")):
        return "a3"
    if soc_name.startswith("ascend950"):
        return "a5"
    raise ValueError(f"Unsupported NPU {device_name!r}; expected Ascend A3 or A5.")


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser(
        description="Detect the NPU platform and compare FusedDeepMoe with its small-op baseline.",
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    try:
        platform = detect_test_platform()
    except (AssertionError, RuntimeError, ValueError) as exc:
        if "-h" not in argv and "--help" not in argv:
            parser.error(f"Could not select a test platform: {exc}")
        platform = None
        parser.epilog = (
            "No supported NPU detected. Options for both platforms are shown."
        )

    defaults = {
        "a3": (16, 256, 4096, 256, 8),
        "a5": (8, 32, 3072, 64, 6),
        None: (argparse.SUPPRESS,) * 5,
    }
    num_processes, num_tokens, intermediate_size, num_experts, num_topk = defaults[
        platform
    ]
    parser.add_argument(
        "--num-processes", type=int, default=num_processes, help="Number of ranks"
    )
    parser.add_argument(
        "--num-tokens", type=int, default=num_tokens, help="Tokens per rank"
    )
    parser.add_argument(
        "--num-token-jitter",
        type=int,
        default=0,
        help="Apply reproducible per-rank token-count jitter to --num-tokens (clamped to [1, 256]).",
    )
    parser.add_argument(
        "--hidden", type=int, default=7168, help="Input and output hidden size"
    )
    parser.add_argument(
        "--moe-intermediate-size",
        type=int,
        default=intermediate_size,
        help="Per-expert intermediate size",
    )
    parser.add_argument(
        "--num-experts",
        type=int,
        default=num_experts,
        help="Total routed experts",
    )
    parser.add_argument(
        "--num-topk",
        type=int,
        default=num_topk,
        help="Experts selected per token",
    )
    parser.add_argument(
        "--topk-drop-col",
        type=int,
        default=-1,
        help="If >=0, drop this specific top-k column (set its fused expert ID to -1).",
    )
    parser.add_argument(
        "--dst-ranks",
        "--active-ranks",
        type=parse_destination_ranks,
        help="Comma-separated destination ranks eligible for routing. Repeated ranks count once.",
    )
    if platform != "a5":
        add_a3_arguments(parser.add_argument_group("A3 INT8 options"))
    if platform != "a3":
        add_a5_arguments(parser.add_argument_group("A5 MX options"))
    args = parser.parse_args(argv)
    args.platform = platform
    for name in (
        "num_processes",
        "num_tokens",
        "hidden",
        "moe_intermediate_size",
        "num_experts",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 1 <= args.num_topk <= args.num_experts:
        parser.error("--num-topk must be in [1, --num-experts]")
    if args.num_token_jitter < 0:
        parser.error("--num-token-jitter must be non-negative")
    if not -1 <= args.topk_drop_col < args.num_topk:
        parser.error("--topk-drop-col must be -1 or a valid top-k column")
    if args.topk_drop_col >= 0 and args.num_topk == 1:
        parser.error("fixed-column drop requires --num-topk greater than 1")
    if platform == "a5":
        validate_a5_args(args, parser)
    else:
        if args.num_token_jitter and args.num_tokens > 256:
            parser.error(
                "--num-tokens must be at most 256 when using --num-token-jitter"
            )
        if not 0 <= args.topk_drop_prob <= 1:
            parser.error("--topk-drop-prob must be in [0, 1]")
    return args


def main():
    args = parse_args()
    worker = run_a5 if args.platform == "a5" else run_a3
    torch.multiprocessing.spawn(
        worker, args=(args.num_processes, args), nprocs=args.num_processes
    )


if __name__ == "__main__":
    main()
