"""Stage the scalar and slot inputs for a single-successor NPU draft graph."""

import triton
import triton.language as tl


@triton.jit
def _stage_draft_replay_inputs(
    seq,
    slots,
    pos,
    req,
    prob,
    token,
    dst_seq,
    dst_slots,
    dst_pos,
    dst_req,
    dst_prob,
    dst_token,
    count,
    count_lp,
    ROWS: tl.constexpr,
    SLOTS: tl.constexpr,
    COUNTS: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    row = i < ROWS
    tl.store(dst_seq + i, tl.load(seq + i * STRIDES[0], row, other=0), row)
    slot_mask = i < SLOTS
    slot_ids = tl.load(slots + i * STRIDES[1], slot_mask, other=0)
    tl.store(dst_slots + i, slot_ids, slot_mask)
    tl.store(dst_pos + i, tl.load(pos + i * STRIDES[2], row, other=0), row)
    tl.store(dst_req + i, tl.load(req + i * STRIDES[3], row, other=0), row)
    tl.store(dst_prob + i, tl.load(prob + i * STRIDES[4], row, other=0), row)
    tl.store(dst_token + i, tl.load(token + i * STRIDES[5], row, other=0), row)
    if COUNTS:
        tl.store(count + i, ROWS, i < COUNTS)
        tl.store(count_lp + i, ROWS, i < COUNTS)


def stage_draft_inputs(sources, destinations, counts):
    rows = sources[0].numel()
    slots = sources[1].numel()
    ncounts = counts[0].numel() if counts else 0
    _stage_draft_replay_inputs[(1,)](
        *sources,
        *destinations,
        *(counts or (destinations[3], destinations[3])),
        ROWS=rows,
        SLOTS=slots,
        COUNTS=ncounts,
        STRIDES=tuple(t.stride(0) for t in sources),
        BLOCK=triton.next_power_of_2(max(32, rows, slots, ncounts)),
    )
