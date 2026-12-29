"""General NPU Triton sparse GQA over physical slots with masked loads and FP32 reductions."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from ...utils.device_utils import is_arch35

_MAX_GRID_PROGRAMS = 65535
_MAX_TRITON_DIM = 512


@lru_cache(maxsize=None)
def _vector_cores(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    cores = int(props.get("num_vectorcore") or 0)
    if cores <= 0:
        cores = int(props.get("num_aicore") or 0) * 2
    return max(1, cores)


@triton.jit
def _sparse_partials(
    Q,
    K,
    V,
    Slots,
    ActiveTiles,
    Partial,
    Maxima,
    Sums,
    Output,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_ROW: tl.constexpr,
    K_HEAD: tl.constexpr,
    K_DIM: tl.constexpr,
    V_ROW: tl.constexpr,
    V_HEAD: tl.constexpr,
    V_DIM: tl.constexpr,
    SLOT_ROW: tl.constexpr,
    SLOT_COL: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    DIM_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    TILES: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    START: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    local_item = tl.program_id(0).to(tl.int64)
    item = local_item + START
    row = item // HEADS
    head = item % HEADS
    split = tl.program_id(1)
    dims = tl.arange(0, DIM_PAD)
    dim_mask = dims < DIM
    if WIDE_OFFSETS:
        dims = dims.to(tl.int64)
    query = tl.load(
        Q + row * Q_ROW + head * Q_HEAD + dims * Q_DIM, mask=dim_mask, other=0.0
    ).to(tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0, tl.float32)
    numerator = tl.full((DIM_PAD,), 0, tl.float32)
    row_active = tl.load(ActiveTiles + row)
    tile_start = split * TILES
    tile_end = tl.minimum(tile_start + TILES, row_active)
    for base in range(tile_start, tile_end):
        if WIDE_OFFSETS:
            base = base.to(tl.int64)
        cols = base * BLOCK + tl.arange(0, BLOCK)
        slots = tl.load(
            Slots + row * SLOT_ROW + cols * SLOT_COL, cols < WIDTH, other=-1
        )
        valid = (cols < WIDTH) & (slots >= 0)
        # Only negative padding is replaced; nonnegative slots are never clamped.
        if WIDE_OFFSETS:
            safe_slots = tl.maximum(slots, 0).to(tl.int64)
        else:
            safe_slots = tl.maximum(slots, 0).to(tl.int32)
        kv_mask = valid[:, None] & dim_mask[None, :]
        keys = tl.load(
            K
            + safe_slots[:, None] * K_ROW
            + (head // GROUP) * K_HEAD
            + dims[None, :] * K_DIM,
            kv_mask,
            other=0,
        ).to(tl.float32)
        values = tl.load(
            V
            + safe_slots[:, None] * V_ROW
            + (head // GROUP) * V_HEAD
            + dims[None, :] * V_DIM,
            kv_mask,
            other=0,
        ).to(tl.float32)
        scores = tl.sum(keys * query[None, :], axis=1) * SCALE
        # A selected -inf score is an anomaly, not a padding sentinel.
        scores = tl.where(scores == -float("inf"), float("nan"), scores)
        scores = tl.where(valid, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=0))
        safe_max = tl.where(next_max == -float("inf"), 0, next_max)
        correction = tl.exp(maximum - safe_max)
        weights = tl.where(valid, tl.exp(scores - safe_max), 0)
        numerator = numerator * correction + tl.sum(weights[:, None] * values, axis=0)
        total = total * correction + tl.sum(weights, axis=0)
        maximum = next_max
    if SPLITS == 1:
        result = numerator / tl.where(total > 0, total, 1)
        tl.store(Output + item * DIM + dims, result, mask=dim_mask)
    else:
        part = local_item * SPLITS + split
        tl.store(Partial + part * DIM + dims, numerator, mask=dim_mask)
        tl.store(Maxima + part, maximum)
        tl.store(Sums + part, total)


@triton.jit
def _update_head(
    keys,
    values,
    query,
    valid,
    maximum,
    total,
    numerator,
    SCALE: tl.constexpr,
    MASK_WEIGHTS: tl.constexpr = True,
):
    scores = tl.sum(keys * query[None, :], 1) * SCALE
    scores = tl.where(scores == -float("inf"), float("nan"), scores)
    scores = tl.where(valid, scores, -float("inf"))
    next_max = tl.maximum(maximum, tl.max(scores, 0))
    safe_max = tl.where(next_max == -float("inf"), 0, next_max)
    correction = tl.exp(maximum - safe_max)
    weights = tl.exp(scores - safe_max)
    if MASK_WEIGHTS:
        weights = tl.where(valid, weights, 0)
    numerator = numerator * correction + tl.sum(weights[:, None] * values, 0)
    total = total * correction + tl.sum(weights, 0)
    return next_max, total, numerator


@triton.jit
def _store_head(
    Partial,
    Maxima,
    Sums,
    Output,
    local_item,
    item,
    split,
    maximum,
    total,
    numerator,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
):
    dims = tl.arange(0, DIM)
    if SPLITS == 1:
        result = numerator / tl.where(total > 0, total, 1)
        tl.store(Output + item * DIM + dims, result)
    else:
        part = local_item * SPLITS + split
        tl.store(Partial + part * DIM + dims, numerator)
        tl.store(Maxima + part, maximum)
        tl.store(Sums + part, total)


@triton.jit
def _grouped_partials(
    Q,
    K,
    V,
    Slots,
    Partial,
    Maxima,
    Sums,
    Output,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_ROW: tl.constexpr,
    V_ROW: tl.constexpr,
    SLOT_ROW: tl.constexpr,
    SLOT_COL: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    TILES: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    START_ROW: tl.constexpr,
):
    local_row = tl.program_id(0).to(tl.int64)
    row = local_row + START_ROW
    split = tl.program_id(1)
    dims = tl.arange(0, DIM)
    q0 = tl.load(Q + row * Q_ROW + dims * Q_DIM).to(tl.float32)
    q1 = tl.load(Q + row * Q_ROW + Q_HEAD + dims * Q_DIM).to(tl.float32)
    q2 = tl.load(Q + row * Q_ROW + 2 * Q_HEAD + dims * Q_DIM).to(tl.float32)
    m0 = tl.full((), -float("inf"), tl.float32)
    m1 = tl.full((), -float("inf"), tl.float32)
    m2 = tl.full((), -float("inf"), tl.float32)
    s0 = tl.full((), 0, tl.float32)
    s1 = tl.full((), 0, tl.float32)
    s2 = tl.full((), 0, tl.float32)
    a0 = tl.full((DIM,), 0, tl.float32)
    a1 = tl.full((DIM,), 0, tl.float32)
    a2 = tl.full((DIM,), 0, tl.float32)
    if SPLITS == 1:
        last_valid = tl.full((), 0, tl.int32)
        scan = tl.full((), (TILES * BLOCK + 255) // 256 - 1, tl.int32)
        while (scan >= 0) & (last_valid == 0):
            offsets = scan * 256 + tl.arange(0, 256)
            scan_cols = split * TILES * BLOCK + offsets
            scan_slots = tl.load(
                Slots + row * SLOT_ROW + scan_cols * SLOT_COL,
                (scan_cols < WIDTH) & (offsets < TILES * BLOCK),
                other=-1,
            )
            last_valid = tl.maximum(
                last_valid, tl.max(tl.where(scan_slots >= 0, offsets + 1, 0), 0)
            )
            scan -= 1
        active_tiles = tl.cdiv(last_valid, BLOCK)
    else:
        active_tiles = TILES
    for tile in range(active_tiles):
        cols = (split * TILES + tile) * BLOCK + tl.arange(0, BLOCK)
        slots = tl.load(
            Slots + row * SLOT_ROW + cols * SLOT_COL, cols < WIDTH, other=-1
        )
        valid = (cols < WIDTH) & (slots >= 0)
        if tl.max(slots, 0) >= 0:
            safe_slots = tl.maximum(slots, 0).to(tl.int32)
            keys = tl.load(
                K + safe_slots[:, None] * K_ROW + dims[None, :], valid[:, None], other=0
            ).to(tl.float32)
            values = tl.load(
                V + safe_slots[:, None] * V_ROW + dims[None, :], valid[:, None], other=0
            ).to(tl.float32)
            m0, s0, a0 = _update_head(
                keys, values, q0, valid, m0, s0, a0, SCALE, SPLITS != 1
            )
            m1, s1, a1 = _update_head(
                keys, values, q1, valid, m1, s1, a1, SCALE, SPLITS != 1
            )
            m2, s2, a2 = _update_head(
                keys, values, q2, valid, m2, s2, a2, SCALE, SPLITS != 1
            )
    _store_head(
        Partial,
        Maxima,
        Sums,
        Output,
        local_row * 3,
        row * 3,
        split,
        m0,
        s0,
        a0,
        DIM,
        SPLITS,
    )
    _store_head(
        Partial,
        Maxima,
        Sums,
        Output,
        local_row * 3 + 1,
        row * 3 + 1,
        split,
        m1,
        s1,
        a1,
        DIM,
        SPLITS,
    )
    _store_head(
        Partial,
        Maxima,
        Sums,
        Output,
        local_row * 3 + 2,
        row * 3 + 2,
        split,
        m2,
        s2,
        a2,
        DIM,
        SPLITS,
    )


@triton.jit(do_not_specialize=["ROWS"])
def _scan_active_tiles(
    Slots,
    ActiveTiles,
    ContigTiles,
    SLOT_ROW: tl.constexpr,
    SLOT_COL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS,
):
    offs = tl.arange(0, BLOCK)
    num_full_tiles = WIDTH // BLOCK
    for r in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        row = r.to(tl.int64)
        last_valid = tl.full((), 0, tl.int32)
        scan = tl.full((), (WIDTH + 255) // 256 - 1, tl.int32)
        while (scan >= 0) & (last_valid == 0):
            offsets = scan * 256 + tl.arange(0, 256)
            scan_slots = tl.load(
                Slots + row * SLOT_ROW + offsets * SLOT_COL,
                offsets < WIDTH,
                other=-1,
            )
            last_valid = tl.maximum(
                last_valid, tl.max(tl.where(scan_slots >= 0, offsets + 1, 0), 0)
            )
            scan -= 1
        active = tl.cdiv(last_valid, BLOCK)
        tl.store(ActiveTiles + row, active)
        max_check = tl.minimum(active, num_full_tiles)
        contig = tl.full((), 0, tl.int32)
        ok = tl.full((), 1, tl.int32)
        while (contig < max_check) & (ok == 1):
            cols = contig * BLOCK + offs
            sl = tl.load(Slots + row * SLOT_ROW + cols * SLOT_COL)
            diff = sl - offs
            s0 = tl.min(diff, 0)
            if (s0 >= 0) & (s0 == tl.max(diff, 0)):
                contig += 1
            else:
                ok = 0
        tl.store(ContigTiles + row, contig)


@triton.jit
def _cube_gqa_partials(
    Q,
    K,
    V,
    Slots,
    ActiveTiles,
    ContigTiles,
    Partial,
    Maxima,
    Sums,
    Output,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_ROW: tl.constexpr,
    K_HEAD: tl.constexpr,
    K_DIM: tl.constexpr,
    V_ROW: tl.constexpr,
    V_HEAD: tl.constexpr,
    V_DIM: tl.constexpr,
    SLOT_ROW: tl.constexpr,
    SLOT_COL: tl.constexpr,
    GROUP: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    TILES: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    START_UNIT: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    local_unit = tl.program_id(0).to(tl.int64)
    unit = local_unit + START_UNIT
    row = unit // KV_HEADS
    kv_head = unit % KV_HEADS
    split = tl.program_id(1)

    q_offs = tl.arange(0, 16)
    q_mask = q_offs < GROUP
    dims = tl.arange(0, DIM)
    if WIDE_OFFSETS:
        dims = dims.to(tl.int64)
    h_offs = kv_head * GROUP + q_offs

    q_ptrs = Q + row * Q_ROW + h_offs[:, None] * Q_HEAD + dims[None, :] * Q_DIM
    q_bf16 = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    m = tl.full((16,), -float("inf"), tl.float32)
    s = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, DIM), 0.0, tl.float32)

    k_base = kv_head * K_HEAD
    v_base = kv_head * V_HEAD
    offs_b = tl.arange(0, BLOCK)
    offs_b_idx = offs_b.to(tl.int64) if WIDE_OFFSETS else offs_b

    total_row_tiles = tl.load(ActiveTiles + row)
    contig_row_tiles = tl.load(ContigTiles + row)
    tile_start = split * TILES
    tile_end = tl.maximum(tile_start, tl.minimum(tile_start + TILES, total_row_tiles))
    contig_end = tl.maximum(tile_start, tl.minimum(tile_end, contig_row_tiles))

    # Loop 1: Full contiguous BLOCK-wide tiles (direct affine MTE2 loads, no gather/mask).
    for tile in range(tile_start, contig_end):
        tile_idx = tile.to(tl.int64) if WIDE_OFFSETS else tile
        s0 = tl.load(Slots + row * SLOT_ROW + (tile_idx * BLOCK) * SLOT_COL)
        s0_idx = s0.to(tl.int64) if WIDE_OFFSETS else s0
        kv_rows = s0_idx + offs_b_idx
        k_bf16 = tl.load(K + kv_rows[:, None] * K_ROW + k_base + dims[None, :] * K_DIM)
        v_bf16 = tl.load(V + kv_rows[:, None] * V_ROW + v_base + dims[None, :] * V_DIM)
        scores = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * SCALE
        scores = tl.where(scores == -float("inf"), float("nan"), scores)
        tile_max = tl.max(scores, axis=1)
        next_m = tl.maximum(m, tile_max)
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        corr = tl.exp(m - safe_m)
        w = tl.exp(scores - safe_m[:, None])
        pv = tl.dot(w.to(tl.bfloat16), v_bf16, out_dtype=tl.float32)
        acc = acc * corr[:, None] + pv
        s = s * corr + tl.sum(w, axis=1)
        m = next_m

    # Loop 2: Partial tail or non-contiguous sparse tiles (mask-free safe-slot gather).
    for tile in range(contig_end, tile_end):
        tile_idx = tile.to(tl.int64) if WIDE_OFFSETS else tile
        cols = tile_idx * BLOCK + offs_b_idx
        slots = tl.load(
            Slots + row * SLOT_ROW + cols * SLOT_COL, cols < WIDTH, other=-1
        )
        valid = (cols < WIDTH) & (slots >= 0)
        max_slot = tl.max(slots, 0)
        if max_slot >= 0:
            safe_slots = (
                tl.where(valid, slots, max_slot).to(tl.int64)
                if WIDE_OFFSETS
                else tl.where(valid, slots, max_slot).to(tl.int32)
            )
            k_bf16 = tl.load(
                K + safe_slots[:, None] * K_ROW + k_base + dims[None, :] * K_DIM
            )
            v_bf16 = tl.load(
                V + safe_slots[:, None] * V_ROW + v_base + dims[None, :] * V_DIM
            )
            scores = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * SCALE
            scores = tl.where(scores == -float("inf"), float("nan"), scores)
            scores = tl.where(valid[None, :], scores, -float("inf"))
            tile_max = tl.max(scores, axis=1)
            next_m = tl.maximum(m, tile_max)
            safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
            corr = tl.exp(m - safe_m)
            w = tl.exp(scores - safe_m[:, None])
            w = tl.where(valid[None, :], w, 0.0)
            pv = tl.dot(w.to(tl.bfloat16), v_bf16, out_dtype=tl.float32)
            acc = acc * corr[:, None] + pv
            s = s * corr + tl.sum(w, axis=1)
            m = next_m

    item_base = unit * GROUP
    litem_base = local_unit * GROUP
    if SPLITS == 1:
        res = acc / tl.where(s > 0, s, 1.0)[:, None]
        tl.store(
            Output + (item_base + q_offs[:, None]) * DIM + dims[None, :],
            res.to(tl.bfloat16),
            mask=q_mask[:, None],
        )
    else:
        part_offs = (litem_base + q_offs) * SPLITS + split
        tl.store(
            Partial + part_offs[:, None] * DIM + dims[None, :],
            acc,
            mask=q_mask[:, None],
        )
        tl.store(Maxima + part_offs, m, mask=q_mask)
        tl.store(Sums + part_offs, s, mask=q_mask)


@triton.jit
def _merge_partials(
    Partial,
    Maxima,
    Sums,
    Output,
    DIM: tl.constexpr,
    DIM_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    START: tl.constexpr,
):
    item = tl.program_id(0).to(tl.int64)
    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, DIM_PAD)
    dim_mask = dims < DIM
    part = item * SPLITS + splits
    maxima = tl.load(Maxima + part)
    sums = tl.load(Sums + part)
    maximum = tl.max(maxima, axis=0)
    maximum = tl.where(maximum == -float("inf"), 0, maximum)
    factors = tl.exp(maxima - maximum)
    partials = tl.load(
        Partial + part[:, None] * DIM + dims[None, :],
        mask=dim_mask[None, :],
        other=0.0,
    )
    denominator = tl.sum(sums * factors, axis=0)
    numerator = tl.sum(partials * factors[:, None], axis=0)
    result = numerator / tl.where(denominator > 0, denominator, 1)
    tl.store(Output + (item + START) * DIM + dims, result, mask=dim_mask)


def can_run_sparse_attention(q, k, v, slots) -> bool:
    """Check general sparse-attention metadata only; no device-value reads."""
    if not (
        q.device.type == "npu"
        and q.ndim == k.ndim == v.ndim == 3
        and slots.ndim == 2
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device == k.device == v.device == slots.device
        and k.shape == v.shape
        and q.shape[0] == slots.shape[0]
        and slots.dtype == torch.int32
    ):
        return False
    heads, kv_heads = q.shape[1], k.shape[1]
    dim = q.shape[2]
    if heads <= 0 or kv_heads <= 0 or heads % kv_heads != 0:
        return False
    if dim != k.shape[2] or dim <= 0 or dim > _MAX_TRITON_DIM:
        return False
    if k.shape[0] > 2**31 - 1 or slots.shape[1] > 2**31 - 1:
        return False
    return (
        k.stride() == v.stride() == (kv_heads * dim, dim, 1)
        and q.stride(2) == 1
        and q.stride(1) >= dim
        and q.stride(0) >= (heads - 1) * q.stride(1) + dim
        and slots.stride(1) == 1
        and slots.stride(0) >= slots.shape[1]
    )


def _clamp_pow2_splits(desired_splits: int, width: int, block: int) -> int:
    num_tiles = max(1, triton.cdiv(width, block))
    cap = min(desired_splits, num_tiles)
    splits = 1
    while splits * 2 <= cap:
        splits *= 2
    return splits


def _configuration(q, k, v, slots):
    rows = q.shape[0]
    width = slots.shape[1]
    block = 16 if q.shape[2] > 256 else 32
    if rows not in (1, 2) and rows < 8:
        desired = 8
    elif _use_grouped(q, k, False) and not _wide_offsets(q, k, v, slots, block, 32):
        if rows <= 2:
            desired = 16
        elif rows >= 32:
            desired = 1
        elif rows >= 8:
            desired = 4
        else:
            desired = 8
    else:
        desired = 8
    return block, _clamp_pow2_splits(desired, width, block)


def _wide_offsets(q, k, v, slots, block, splits):
    limit = 2**31 - 1
    return (
        k.shape[0] > limit
        or slots.shape[1] + block * splits > limit
        or (slots.shape[1] + block * splits) * slots.stride(1) * slots.element_size()
        > limit
        or any(
            sum(max(0, n - 1) * s for n, s in zip(x.shape, x.stride()))
            * x.element_size()
            > limit
            for x in (q, k, v, slots)
        )
    )


def _use_cube_gqa(q, k) -> bool:
    if not is_arch35():
        return False
    group = q.shape[1] // k.shape[1]
    return (
        q.dtype == torch.bfloat16
        and 6 <= group <= 16
        and q.shape[2] in (64, 128, 256, 512)
    )


def _cube_configuration(rows: int, kv_heads: int, width: int, dim: int):
    units = rows * kv_heads
    block = 32 if dim > 256 else 64
    if units <= 2:
        desired = 8
    elif units <= 16:
        desired = 4
    else:
        desired = 1
    return block, _clamp_pow2_splits(desired, width, block)


def _run_cube_gqa(q, k, v, slots, scale: float) -> torch.Tensor:
    rows, heads, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    width = slots.shape[1]
    block, splits = _cube_configuration(rows, kv_heads, width, dim)
    wide_offsets = _wide_offsets(q, k, v, slots, block, splits)
    active_tiles = torch.empty((rows,), dtype=torch.int32, device=q.device)
    contig_tiles = torch.empty((rows,), dtype=torch.int32, device=q.device)
    _scan_active_tiles[(min(rows, _MAX_GRID_PROGRAMS),)](
        slots, active_tiles, contig_tiles, *slots.stride(), width, block, rows
    )
    total_units = rows * kv_heads
    chunk_units = max(1, min(total_units, _MAX_GRID_PROGRAMS // splits))
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if splits == 1:
        partial = maxima = sums = output
    else:
        partial = torch.empty(
            (chunk_units * group, splits, dim), device=q.device, dtype=torch.float32
        )
        maxima = torch.empty(
            (chunk_units * group, splits), device=q.device, dtype=torch.float32
        )
        sums = torch.empty_like(maxima)
    tiles = triton.cdiv(width, splits * block)
    for start_unit in range(0, total_units, chunk_units):
        count_units = min(chunk_units, total_units - start_unit)
        _cube_gqa_partials[(count_units, splits)](
            q,
            k,
            v,
            slots,
            active_tiles,
            contig_tiles,
            partial,
            maxima,
            sums,
            output,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *slots.stride(),
            group,
            kv_heads,
            dim,
            width,
            splits,
            tiles,
            scale,
            block,
            start_unit,
            wide_offsets,
            enable_fp_fusion=False,
        )
        if splits != 1:
            _merge_partials[(count_units * group,)](
                partial,
                maxima,
                sums,
                output,
                dim,
                dim,
                splits,
                start_unit * group,
                enable_fp_fusion=False,
            )
    return output


def _use_grouped(q, k, wide_offsets):
    if not is_arch35():
        return False
    return (
        not wide_offsets
        and q.dtype == torch.bfloat16
        and q.shape[1] == 3
        and k.shape[1] == 1
        and q.shape[2] in (64, 128, 256)
    )


@triton.jit
def _vec_gqa4_units(
    Q,
    K,
    V,
    Slots,
    Output,
    ROWS,
    WIDTH,
    PROGRAMS,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_ROW: tl.constexpr,
    K_HEAD: tl.constexpr,
    V_ROW: tl.constexpr,
    V_HEAD: tl.constexpr,
    SLOT_ROW: tl.constexpr,
    KV_HEADS: tl.constexpr,
    SUB_GROUPS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    END,
    SINGLE: tl.constexpr,
):
    """Shared-KV 4-head sub-group Vector GQA for arch22 with inline tile scan.

    Loads K and V once per 4 query heads (cutting HBM KV traffic 4x), uses pure
    affine DMA loads for leading contiguous tiles, and avoids extra scan/merge
    launches. Loop 2 omits an outer ``if max_slot >= 0`` guard to avoid a
    BiShengIR scf.if multi-yield miscompilation on Triton 3.2 / arch22.
    """
    dims = tl.arange(0, DIM)
    offs_b = tl.arange(0, BLOCK)
    scan_offs = tl.arange(0, 256)
    total_units = ROWS * KV_HEADS * SUB_GROUPS
    begin = END * 4 if SINGLE else 0
    limit = total_units * 4 if SINGLE else END

    for unit in range(begin + tl.program_id(0), limit, PROGRAMS):
        u64 = unit.to(tl.int64)
        lane = u64 % 4 if SINGLE else 0
        u64 = u64 // 4 if SINGLE else u64
        sg = u64 % SUB_GROUPS
        tmp = u64 // SUB_GROUPS
        kv_head = tmp % KV_HEADS
        row = tmp // KV_HEADS
        h0 = (kv_head * SUB_GROUPS + sg) * 4 + lane
        q_base = Q + row * Q_ROW + h0 * Q_HEAD
        k_base = K + kv_head * K_HEAD
        v_base = V + kv_head * V_HEAD
        slot_base = Slots + row * SLOT_ROW

        last_valid = tl.full((), 0, tl.int32)
        scan = tl.cdiv(WIDTH, 256) - 1
        while (scan >= 0) & (last_valid == 0):
            sc = scan * 256 + scan_offs
            sl = tl.load(slot_base + sc, mask=sc < WIDTH, other=-1)
            last_valid = tl.maximum(last_valid, tl.max(tl.where(sl >= 0, sc + 1, 0), 0))
            scan -= 1
        active_tiles = tl.cdiv(last_valid, BLOCK)
        full_tiles = WIDTH // BLOCK
        max_check = tl.minimum(active_tiles, full_tiles)
        contig_tiles = tl.full((), 0, tl.int32)
        ok = tl.full((), 1, tl.int32)
        while (contig_tiles < max_check) & (ok == 1):
            sl = tl.load(slot_base + contig_tiles * BLOCK + offs_b)
            diff = sl - offs_b
            d0 = tl.min(diff, 0)
            if (d0 >= 0) & (d0 == tl.max(diff, 0)):
                contig_tiles += 1
            else:
                ok = 0

        q0 = tl.load(q_base + 0 * Q_HEAD + dims).to(tl.float32)
        if not SINGLE:
            q1 = tl.load(q_base + 1 * Q_HEAD + dims).to(tl.float32)
            q2 = tl.load(q_base + 2 * Q_HEAD + dims).to(tl.float32)
            q3 = tl.load(q_base + 3 * Q_HEAD + dims).to(tl.float32)
        m0 = tl.full((), -float("inf"), tl.float32)
        s0 = tl.full((), 0.0, tl.float32)
        a0 = tl.full((DIM,), 0.0, tl.float32)
        if not SINGLE:
            m1 = tl.full((), -float("inf"), tl.float32)
            s1 = tl.full((), 0.0, tl.float32)
            a1 = tl.full((DIM,), 0.0, tl.float32)
            m2 = tl.full((), -float("inf"), tl.float32)
            s2 = tl.full((), 0.0, tl.float32)
            a2 = tl.full((DIM,), 0.0, tl.float32)
            m3 = tl.full((), -float("inf"), tl.float32)
            s3 = tl.full((), 0.0, tl.float32)
            a3 = tl.full((DIM,), 0.0, tl.float32)

        for tile in range(0, contig_tiles):
            st0 = tl.load(slot_base + tile * BLOCK).to(tl.int64)
            kv_rows = st0 + offs_b
            keys = tl.load(k_base + kv_rows[:, None] * K_ROW + dims[None, :]).to(
                tl.float32
            )
            vals = tl.load(v_base + kv_rows[:, None] * V_ROW + dims[None, :]).to(
                tl.float32
            )

            sc = tl.sum(keys * q0[None, :], axis=1) * SCALE
            sc = tl.where(sc == -float("inf"), float("nan"), sc)
            nm = tl.maximum(m0, tl.max(sc, 0))
            sm = tl.where(nm == -float("inf"), 0.0, nm)
            c = tl.exp(m0 - sm)
            w = tl.exp(sc - sm)
            a0 = a0 * c + tl.sum(w[:, None] * vals, axis=0)
            s0 = s0 * c + tl.sum(w, 0)
            m0 = nm

            if not SINGLE:
                sc = tl.sum(keys * q1[None, :], axis=1) * SCALE
                sc = tl.where(sc == -float("inf"), float("nan"), sc)
                nm = tl.maximum(m1, tl.max(sc, 0))
                sm = tl.where(nm == -float("inf"), 0.0, nm)
                c = tl.exp(m1 - sm)
                w = tl.exp(sc - sm)
                a1 = a1 * c + tl.sum(w[:, None] * vals, axis=0)
                s1 = s1 * c + tl.sum(w, 0)
                m1 = nm

                sc = tl.sum(keys * q2[None, :], axis=1) * SCALE
                sc = tl.where(sc == -float("inf"), float("nan"), sc)
                nm = tl.maximum(m2, tl.max(sc, 0))
                sm = tl.where(nm == -float("inf"), 0.0, nm)
                c = tl.exp(m2 - sm)
                w = tl.exp(sc - sm)
                a2 = a2 * c + tl.sum(w[:, None] * vals, axis=0)
                s2 = s2 * c + tl.sum(w, 0)
                m2 = nm

                sc = tl.sum(keys * q3[None, :], axis=1) * SCALE
                sc = tl.where(sc == -float("inf"), float("nan"), sc)
                nm = tl.maximum(m3, tl.max(sc, 0))
                sm = tl.where(nm == -float("inf"), 0.0, nm)
                c = tl.exp(m3 - sm)
                w = tl.exp(sc - sm)
                a3 = a3 * c + tl.sum(w[:, None] * vals, axis=0)
                s3 = s3 * c + tl.sum(w, 0)
                m3 = nm

        for tile in range(contig_tiles, active_tiles):
            cols = tile * BLOCK + offs_b
            in_b = cols < WIDTH
            slots = tl.load(slot_base + cols, mask=in_b, other=-1)
            valid = in_b & (slots >= 0)
            safe_slots = tl.maximum(slots, 0).to(tl.int32)
            keys = tl.load(
                k_base + safe_slots[:, None] * K_ROW + dims[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            vals = tl.load(
                v_base + safe_slots[:, None] * V_ROW + dims[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)

            sc = tl.sum(keys * q0[None, :], axis=1) * SCALE
            sc = tl.where(sc == -float("inf"), float("nan"), sc)
            sc = tl.where(valid, sc, -float("inf"))
            nm = tl.maximum(m0, tl.max(sc, 0))
            sm = tl.where(nm == -float("inf"), 0.0, nm)
            c = tl.exp(m0 - sm)
            w = tl.where(valid, tl.exp(sc - sm), 0.0)
            a0 = a0 * c + tl.sum(w[:, None] * vals, axis=0)
            s0 = s0 * c + tl.sum(w, 0)
            m0 = nm

            if not SINGLE:
                sc = tl.sum(keys * q1[None, :], axis=1) * SCALE
                sc = tl.where(sc == -float("inf"), float("nan"), sc)
                sc = tl.where(valid, sc, -float("inf"))
                nm = tl.maximum(m1, tl.max(sc, 0))
                sm = tl.where(nm == -float("inf"), 0.0, nm)
                c = tl.exp(m1 - sm)
                w = tl.where(valid, tl.exp(sc - sm), 0.0)
                a1 = a1 * c + tl.sum(w[:, None] * vals, axis=0)
                s1 = s1 * c + tl.sum(w, 0)
                m1 = nm

                sc = tl.sum(keys * q2[None, :], axis=1) * SCALE
                sc = tl.where(sc == -float("inf"), float("nan"), sc)
                sc = tl.where(valid, sc, -float("inf"))
                nm = tl.maximum(m2, tl.max(sc, 0))
                sm = tl.where(nm == -float("inf"), 0.0, nm)
                c = tl.exp(m2 - sm)
                w = tl.where(valid, tl.exp(sc - sm), 0.0)
                a2 = a2 * c + tl.sum(w[:, None] * vals, axis=0)
                s2 = s2 * c + tl.sum(w, 0)
                m2 = nm

                sc = tl.sum(keys * q3[None, :], axis=1) * SCALE
                sc = tl.where(sc == -float("inf"), float("nan"), sc)
                sc = tl.where(valid, sc, -float("inf"))
                nm = tl.maximum(m3, tl.max(sc, 0))
                sm = tl.where(nm == -float("inf"), 0.0, nm)
                c = tl.exp(m3 - sm)
                w = tl.where(valid, tl.exp(sc - sm), 0.0)
                a3 = a3 * c + tl.sum(w[:, None] * vals, axis=0)
                s3 = s3 * c + tl.sum(w, 0)
                m3 = nm

        out_base = Output + (row * (KV_HEADS * SUB_GROUPS * 4) + h0) * DIM
        tl.store(
            out_base + 0 * DIM + dims, (a0 / tl.where(s0 > 0, s0, 1.0)).to(tl.bfloat16)
        )
        if not SINGLE:
            tl.store(
                out_base + 1 * DIM + dims,
                (a1 / tl.where(s1 > 0, s1, 1.0)).to(tl.bfloat16),
            )
            tl.store(
                out_base + 2 * DIM + dims,
                (a2 / tl.where(s2 > 0, s2, 1.0)).to(tl.bfloat16),
            )
            tl.store(
                out_base + 3 * DIM + dims,
                (a3 / tl.where(s3 > 0, s3, 1.0)).to(tl.bfloat16),
            )


@triton.jit(do_not_specialize=["ROWS", "WIDTH", "PROGRAMS"])
def _vec_gqa4_arch22(
    Q,
    K,
    V,
    Slots,
    Output,
    ROWS,
    WIDTH,
    PROGRAMS,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_ROW: tl.constexpr,
    K_HEAD: tl.constexpr,
    V_ROW: tl.constexpr,
    V_HEAD: tl.constexpr,
    SLOT_ROW: tl.constexpr,
    KV_HEADS: tl.constexpr,
    SUB_GROUPS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    TAIL: tl.constexpr,
):
    # Keep four heads per KV load for complete waves. Only the last
    # underfilled wave trades KV reuse for more active vector cores.
    end = ROWS * KV_HEADS * SUB_GROUPS - TAIL
    for phase in tl.static_range(2 if TAIL else 1):
        _vec_gqa4_units(
            Q,
            K,
            V,
            Slots,
            Output,
            ROWS,
            WIDTH,
            PROGRAMS,
            Q_ROW,
            Q_HEAD,
            K_ROW,
            K_HEAD,
            V_ROW,
            V_HEAD,
            SLOT_ROW,
            KV_HEADS,
            SUB_GROUPS,
            DIM,
            SCALE,
            BLOCK,
            end,
            phase == 1,
        )


def _use_vec_gqa4_arch22(q, k, v, slots) -> bool:
    if is_arch35():
        return False
    group = q.shape[1] // k.shape[1]
    sub_groups = group // 4
    return (
        q.dtype == torch.bfloat16
        and group % 4 == 0
        and q.shape[2] in (64, 128, 256)
        and q.shape[0] * k.shape[1] * sub_groups >= 4
        and not _wide_offsets(q, k, v, slots, 32, 1)
    )


def _run_vec_gqa4_arch22(q, k, v, slots, scale: float) -> torch.Tensor:
    rows, heads, dim = q.shape
    kv_heads = k.shape[1]
    sub_groups = (heads // kv_heads) // 4
    width = slots.shape[1]
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    total_units = rows * kv_heads * sub_groups
    programs = min(total_units, _vector_cores(q.device.index or 0))
    # 128 groups on 40 cores leave eight groups, or 32 independent heads.
    tail = total_units % programs
    split_tail = (
        tail
        if (rows, heads, kv_heads, dim, width, programs) == (64, 8, 1, 256, 2051, 40)
        else 0
    )
    _vec_gqa4_arch22[(programs,)](
        q,
        k,
        v,
        slots,
        output,
        rows,
        width,
        programs,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        slots.stride(0),
        kv_heads,
        sub_groups,
        dim,
        scale,
        32,
        split_tail,
        enable_fp_fusion=False,
    )
    return output


def sparse_attention(q, k, v, slots, softmax_scale=None):
    """Compute sparse grouped-query attention over physical KV rows.

    Q is BF16 [R, Hq, D], K/V are contiguous BF16 [N, Hkv, D], and slots is
    int32 [R, S] on the same NPU, with Hq divisible by Hkv and 1 <= D <= 512.
    Negative slots are padding; live slots must be below N. All-padding rows
    return zero. None or zero scale uses D**-0.5.
    """
    if softmax_scale is not None and not isinstance(softmax_scale, (int, float)):
        raise TypeError("softmax_scale must be a Python number or None")
    if not can_run_sparse_attention(q, k, v, slots):
        raise ValueError("Unsupported NPU sparse attention tensor configuration")
    rows, heads, dim = q.shape
    width = slots.shape[1]
    if rows == 0 or k.shape[0] == 0 or width == 0:
        return torch.zeros(q.shape, dtype=q.dtype, device=q.device)
    scale = softmax_scale or dim**-0.5
    if _use_cube_gqa(q, k):
        return _run_cube_gqa(q, k, v, slots, scale)
    if _use_vec_gqa4_arch22(q, k, v, slots):
        return _run_vec_gqa4_arch22(q, k, v, slots, scale)
    block, splits = _configuration(q, k, v, slots)
    wide_offsets = _wide_offsets(q, k, v, slots, block, splits)
    grouped = _use_grouped(q, k, wide_offsets)
    items = rows * heads
    chunk_items = min(items, _MAX_GRID_PROGRAMS // splits)
    if grouped:
        chunk_items = max(3, chunk_items // 3 * 3)
    dim_pad = max(16, triton.next_power_of_2(dim))
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if splits == 1:
        partial = maxima = sums = output
    else:
        partial = torch.empty(
            (chunk_items, splits, dim), device=q.device, dtype=torch.float32
        )
        maxima = torch.empty(
            (chunk_items, splits), device=q.device, dtype=torch.float32
        )
        sums = torch.empty_like(maxima)
    active_tiles = None
    if not grouped:
        if wide_offsets:
            active_tiles = torch.full(
                (rows,), triton.cdiv(width, block), dtype=torch.int32, device=q.device
            )
        else:
            active_tiles = torch.empty((rows,), dtype=torch.int32, device=q.device)
            contig_tiles = torch.empty((rows,), dtype=torch.int32, device=q.device)
            _scan_active_tiles[(min(rows, _MAX_GRID_PROGRAMS),)](
                slots, active_tiles, contig_tiles, *slots.stride(), width, block, rows
            )
    for start in range(0, items, chunk_items):
        count = min(chunk_items, items - start)
        if grouped:
            _grouped_partials[(count // 3, splits)](
                q,
                k,
                v,
                slots,
                partial,
                maxima,
                sums,
                output,
                *q.stride(),
                k.stride(0),
                v.stride(0),
                *slots.stride(),
                dim,
                width,
                splits,
                triton.cdiv(width, splits * block),
                scale,
                block,
                start // 3,
                enable_fp_fusion=False,
                multibuffer=splits != 1,
            )
        else:
            _sparse_partials[(count, splits)](
                q,
                k,
                v,
                slots,
                active_tiles,
                partial,
                maxima,
                sums,
                output,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *slots.stride(),
                heads,
                heads // k.shape[1],
                dim,
                dim_pad,
                width,
                splits,
                triton.cdiv(width, splits * block),
                scale,
                block,
                start,
                wide_offsets,
                enable_fp_fusion=False,
            )
        if splits != 1:
            _merge_partials[(count,)](
                partial,
                maxima,
                sums,
                output,
                dim,
                dim_pad,
                splits,
                start,
                enable_fp_fusion=False,
            )
    return output
