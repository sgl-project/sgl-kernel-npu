"""Multi-router top-k routing kernels for Triton-Ascend.

The fused kernel is a port of the SGLang CUDA reference
(``python/sglang/kernels/ops/moe/multi_router.py``): tokens are processed in
``BLOCK_T`` rows, all experts stay on chip, and repeat selection uses a
deterministic lower expert id tie-break.

Ascend integer reductions are an order of magnitude slower than FP32 ones, so
the fused kernel recovers the argmax index with FP32 reductions: the largest
biased score is broadcast per row and ``E - 1 - expert`` is reduced as a float
over the matching lanes, where the largest value is the lowest expert id. Every
hot reduction stays in FP32. Selection tracks an explicit ``available`` mask
instead of relying on a sentinel value, so ``-inf`` entries in
``correction_bias`` (or ``±inf`` scores) can be selected once without
re-matching an already chosen lane. Selection runs on the biased score tile
only; the unbiased weights of the selected experts are gathered on chip from
the score tile after the top-k loop, so no per-iteration score-gathering sum
reduction runs inside the loop and no scatter/gather traffic touches GM.

For large token batches with non-trivial ``experts`` and ``topk``, repeated
serial ``tl.max`` passes become the bottleneck. In that regime the dispatcher
uses a hybrid three-stage path: a Triton kernel computes the FP32 biased
scores, ``torch.argsort(..., descending=True, stable=True)`` orders all
experts with exact lower-id tie-breaking, and a Triton finalize kernel reloads
contiguous logit rows and gathers both the selected unbiased scores and
per-expert scales on chip via ``tl.gather``. No intermediate ``[tokens, experts]`` unbiased-score buffer is
allocated, and slicing top-k ids to contiguous INT32 before finalize avoids
unaligned 2-D INT64 masked loads. The token tile uses int64 row bases with
int32 local expert offsets.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice

from .multi_router_topk_config import (
    EXPERT_TILE_COPIES,
    OUTPUT_TILE_COPIES,
    UB_TILE_BUDGET_KIB,
)

# Switch from the fused single-kernel selection loop to the prep + stable
# argsort + UB-gather finalize path when batch size, expert count, and topk
# are large enough to amortize sorting and extra kernel launches (measured
# crossover for large-batch device-task throughput without shape specialization).
_SORT_MIN_TOKENS = 64
_SORT_MIN_EXPERTS = 64
_SORT_MIN_TOPK = 4
# _prep_biased_kernel keeps scores, biased, and one router logit tile live.
_PREP_EXPERT_TILE_COPIES = 3
# _finalize_topk_kernel keeps one expert logit row tile live along with output
# tiles (ids, flat_ids, weights, gathered values/temp, and int64 offsets).
_FIN_EXPERT_TILE_COPIES = 1
_FIN_OUTPUT_TILE_COPIES = 6
# Upper bounds for hybrid kernel token tiles before applying the UB budget cap:
# 16 rows saturate prep bandwidth; 8 rows keep tl.gather tiles within compiler
# limits across wide expert shapes.
_PREP_MAX_BLOCK_T = 16
_FIN_MAX_BLOCK_T = 8


@triton.jit
def _sigmoid(x):
    # Match the CUDA kernel: FP32 exp and a round-to-nearest division.
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "num_tokens",
        "num_experts",
        "num_routers",
        "topk",
    ]
)
def _multi_router_topk_kernel(
    logits_ptr,
    bias_ptr,
    scale_ptr,
    weights_ptr,
    ids_ptr,
    logits_stride,
    num_tokens,
    num_experts,
    num_routers,
    topk,
    NUM_EXPERTS_P2: tl.constexpr,
    TOPK_P2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    # int64 row bases keep large T * stride products from overflowing.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    row_base = rows[:, None] * logits_stride
    experts = tl.arange(0, NUM_EXPERTS_P2)
    valid = experts < num_experts
    live = row_mask[:, None] & valid[None, :]
    scores = tl.zeros([BLOCK_T, NUM_EXPERTS_P2], dtype=tl.float32)
    # Runtime loop keeps code size and specialization independent of num_routers.
    for router in tl.range(0, num_routers):
        x = tl.load(
            logits_ptr + row_base + router * num_experts + experts[None, :],
            mask=live,
            other=0.0,
        ).to(tl.float32)
        scores += _sigmoid(x)
    bias = tl.load(bias_ptr + experts, mask=valid, other=0.0)
    # Padded lanes are excluded by ``available``; -inf keeps them below real scores.
    biased = tl.where(valid[None, :], scores + bias[None, :], float("-inf"))
    available = live
    rev_ids = (NUM_EXPERTS_P2 - 1 - experts).to(tl.float32)
    slots = tl.arange(0, TOPK_P2)
    top_ids = tl.zeros([BLOCK_T, TOPK_P2], dtype=tl.int32)
    # Runtime loop keeps code size and specialization independent of topk.
    for k in tl.range(0, topk):
        value = tl.max(biased, 1)
        # Only still-available lanes match; ``-inf`` biased lanes remain
        # selectable exactly once even when real scores are ``-inf``.
        mask = (biased == value[:, None]) & available
        rev_masked = tl.where(mask, rev_ids[None, :], -1.0)
        rev = tl.max(rev_masked, 1)
        # ``rev`` is -1 when no lane matched (e.g. unsupported NaN inputs);
        # clamp the id so the final gather cannot index past the tile.
        idx = tl.where(rev >= 0.0, (NUM_EXPERTS_P2 - 1 - rev).to(tl.int32), 0)
        # Tie-break: the largest reverse index is the lowest matching expert id.
        picked = (rev_masked == rev[:, None]) & mask
        this_slot = slots[None, :] == k
        top_ids = tl.where(this_slot, idx[:, None], top_ids)
        biased = tl.where(picked, float("-inf"), biased)
        available = available & ~picked

    slot_mask = row_mask[:, None] & (slots[None, :] < topk)
    # Gather selected unbiased scores from the resident tile after selection.
    # A one-slot index does not lower through tl.gather, so topk=1 uses a
    # masked reduction instead; larger tiles flatten to a 1-D gather.
    if TOPK_P2 == 1:
        picked_lane = experts[None, :] == top_ids
        weights = tl.sum(tl.where(picked_lane, scores, 0.0), 1)[:, None]
    else:
        flat_ids = tl.arange(0, BLOCK_T)[:, None] * NUM_EXPERTS_P2 + top_ids
        selected = tl.gather(
            tl.reshape(scores, [BLOCK_T * NUM_EXPERTS_P2]),
            tl.reshape(flat_ids, [BLOCK_T * TOPK_P2]),
            axis=0,
        )
        weights = tl.where(slot_mask, tl.reshape(selected, [BLOCK_T, TOPK_P2]), 0.0)
    if RENORMALIZE:
        denominator = tl.sum(weights, 1)
        weights = tl.div_rn(
            weights,
            tl.where(denominator[:, None] != 0.0, denominator[:, None], 1.0),
        )
    weights = weights * tl.load(scale_ptr + top_ids, mask=slot_mask, other=1.0)
    offsets = rows[:, None] * topk + slots[None, :]
    tl.store(weights_ptr + offsets, weights, mask=slot_mask)
    tl.store(ids_ptr + offsets, top_ids, mask=slot_mask)


@triton.jit(
    do_not_specialize=["logits_stride", "num_tokens", "num_experts", "num_routers"]
)
def _prep_biased_kernel(
    logits_ptr,
    bias_ptr,
    biased_ptr,
    logits_stride,
    num_tokens,
    num_experts,
    num_routers,
    NUM_EXPERTS_P2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    row_base = rows[:, None] * logits_stride
    experts = tl.arange(0, NUM_EXPERTS_P2)
    valid = experts < num_experts
    live = row_mask[:, None] & valid[None, :]
    scores = tl.zeros([BLOCK_T, NUM_EXPERTS_P2], dtype=tl.float32)
    for router in tl.range(0, num_routers):
        x = tl.load(
            logits_ptr + row_base + router * num_experts + experts[None, :],
            mask=live,
            other=0.0,
        ).to(tl.float32)
        scores += _sigmoid(x)
    bias = tl.load(bias_ptr + experts, mask=valid, other=0.0)
    biased = scores + bias[None, :]
    tl.store(
        biased_ptr + rows[:, None] * num_experts + experts[None, :],
        biased,
        mask=live,
    )


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "num_tokens",
        "num_experts",
        "num_routers",
        "topk",
    ]
)
def _finalize_topk_kernel(
    logits_ptr,
    scale_ptr,
    sorted_ids_ptr,
    weights_ptr,
    logits_stride,
    num_tokens,
    num_experts,
    num_routers,
    topk,
    NUM_EXPERTS_P2: tl.constexpr,
    TOPK_P2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    experts = tl.arange(0, NUM_EXPERTS_P2)
    slots = tl.arange(0, TOPK_P2)
    slot_mask = row_mask[:, None] & (slots[None, :] < topk)
    live = row_mask[:, None] & (experts[None, :] < num_experts)
    raw_ids = tl.load(
        sorted_ids_ptr + rows[:, None] * topk + slots[None, :],
        mask=slot_mask,
        other=0,
    )
    row_base = rows[:, None] * logits_stride
    # Load contiguous expert rows and gather on chip via tl.gather instead of
    # issuing scattered per-slot global-memory loads.
    flat_ids = tl.reshape(
        tl.arange(0, BLOCK_T)[:, None] * NUM_EXPERTS_P2 + raw_ids,
        [BLOCK_T * TOPK_P2],
    )
    weights = tl.zeros([BLOCK_T, TOPK_P2], dtype=tl.float32)
    for router in tl.range(0, num_routers):
        x_row = tl.load(
            logits_ptr + row_base + router * num_experts + experts[None, :],
            mask=live,
            other=0.0,
        ).to(tl.float32)
        x_sel = tl.gather(
            tl.reshape(x_row, [BLOCK_T * NUM_EXPERTS_P2]),
            flat_ids,
            axis=0,
        )
        weights += _sigmoid(tl.reshape(x_sel, [BLOCK_T, TOPK_P2]))
    weights = tl.where(slot_mask, weights, 0.0)
    if RENORMALIZE:
        denominator = tl.sum(weights, 1)
        weights = tl.div_rn(
            weights,
            tl.where(denominator[:, None] != 0.0, denominator[:, None], 1.0),
        )
    # Load scales contiguously and gather on chip to avoid scattered GM loads.
    scales = tl.load(scale_ptr + experts, mask=experts < num_experts, other=1.0)
    selected_scales = tl.gather(
        scales,
        tl.reshape(raw_ids, [BLOCK_T * TOPK_P2]),
        axis=0,
    )
    weights = weights * tl.reshape(selected_scales, [BLOCK_T, TOPK_P2])
    offsets = rows[:, None] * topk + slots[None, :]
    tl.store(weights_ptr + offsets, weights, mask=slot_mask)


def _max_block_t(
    num_experts_p2,
    topk_p2,
    expert_copies=EXPERT_TILE_COPIES,
    output_copies=OUTPUT_TILE_COPIES,
):
    """Largest power-of-two token tile whose live buffers fit the UB budget.

    Each row needs ``expert_copies`` FP32 expert tiles and ``output_copies`` FP32
    output tiles. Raises when even one row exceeds the budget; the public
    operator rejects such expert counts before launch.
    """
    bytes_per_row = 4 * (expert_copies * num_experts_p2 + output_copies * topk_p2)
    budget_bytes = UB_TILE_BUDGET_KIB * 1024
    if bytes_per_row > budget_bytes:
        raise ValueError(
            "multi_router_topk tile exceeds the UB budget: "
            f"experts_p2={num_experts_p2}, topk_p2={topk_p2}"
        )
    max_rows = budget_bytes // bytes_per_row
    return 1 << (max_rows.bit_length() - 1)


def _block_t(tokens, num_experts_p2, topk_p2):
    """Pick one row for tiny batches, otherwise up to eight rows within UB.

    Batches of at most 16 tokens use one row per program; larger batches use
    eight rows per program, reduced by ``_max_block_t`` when wide expert or
    output tiles leave less UB headroom.
    """
    cap = _max_block_t(num_experts_p2, topk_p2)
    return 1 if tokens <= 16 else min(8, cap)


def _use_sort_path(num_tokens, num_experts, topk):
    """Whether to use the prep + stable argsort + UB-gather finalize path."""
    return (
        num_tokens >= _SORT_MIN_TOKENS
        and num_experts >= _SORT_MIN_EXPERTS
        and topk >= _SORT_MIN_TOPK
    )


def multi_router_topk(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    num_routers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(weights fp32 [T, topk], ids int32 [T, topk])``.

    The public wrapper validates the contract (row-major logits with unit
    inner stride, FP32 bias and scale, UB-safe expert count); this function
    only launches the kernel.
    """
    num_tokens, width = logits.shape
    num_experts = width // num_routers
    weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=logits.device)
    if num_tokens == 0:
        ids = torch.empty((0, topk), dtype=torch.int32, device=logits.device)
        return weights, ids
    num_experts_p2 = triton.next_power_of_2(num_experts)
    topk_p2 = triton.next_power_of_2(topk)
    if _use_sort_path(num_tokens, num_experts, topk):
        prep_block_t = min(
            _PREP_MAX_BLOCK_T,
            _max_block_t(
                num_experts_p2,
                0,
                expert_copies=_PREP_EXPERT_TILE_COPIES,
                output_copies=0,
            ),
        )
        biased = torch.empty(
            (num_tokens, num_experts), dtype=torch.float32, device=logits.device
        )
        _prep_biased_kernel[(triton.cdiv(num_tokens, prep_block_t),)](
            logits,
            correction_bias,
            biased,
            logits.stride(0),
            num_tokens,
            num_experts,
            num_routers,
            NUM_EXPERTS_P2=num_experts_p2,
            BLOCK_T=prep_block_t,
            # Single-warp programs align with Ascend vector-core UB tiling.
            num_warps=1,
        )
        top_ids = (
            torch.argsort(biased, dim=1, descending=True, stable=True)[:, :topk]
            .to(torch.int32)
            .contiguous()
        )
        # Pad output tile width to at least 8 FP32/INT32 elements (32 bytes)
        # so masked loads and tl.gather stay aligned across compiler versions.
        fin_topk_p2 = max(8, topk_p2)
        fin_block_t = min(
            _FIN_MAX_BLOCK_T,
            _max_block_t(
                num_experts_p2,
                fin_topk_p2,
                expert_copies=_FIN_EXPERT_TILE_COPIES,
                output_copies=_FIN_OUTPUT_TILE_COPIES,
            ),
        )
        _finalize_topk_kernel[(triton.cdiv(num_tokens, fin_block_t),)](
            logits,
            per_expert_scale,
            top_ids,
            weights,
            logits.stride(0),
            num_tokens,
            num_experts,
            num_routers,
            topk,
            NUM_EXPERTS_P2=num_experts_p2,
            TOPK_P2=fin_topk_p2,
            BLOCK_T=fin_block_t,
            RENORMALIZE=renormalize,
            num_warps=1,
        )
        return weights, top_ids

    ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=logits.device)
    block_t = _block_t(num_tokens, num_experts_p2, topk_p2)
    _multi_router_topk_kernel[(triton.cdiv(num_tokens, block_t),)](
        logits,
        correction_bias,
        per_expert_scale,
        weights,
        ids,
        logits.stride(0),
        num_tokens,
        num_experts,
        num_routers,
        topk,
        NUM_EXPERTS_P2=num_experts_p2,
        TOPK_P2=topk_p2,
        BLOCK_T=block_t,
        RENORMALIZE=renormalize,
        num_warps=1,
    )
    return weights, ids
