"""Append the trailing sliding window to DSA top-k rows (Triton-Ascend).

The kernel writes each output row in three phases: an unmasked ``-1`` padding
fill over the full fixed width, a masked copy of the valid top-k prefix, and a
masked store of the window slots. Fill, prefix-copy and window phases are tiled
in fixed ``FILL_BLOCK``/``PREFIX_BLOCK``/``WINDOW_BLOCK`` chunks (at most 2048
lanes each), so large K, window or alignment values keep every live vector
within the unified-buffer budget. Full fill tiles are unmasked; tail tiles and
the prefix/window stores are masked. Prefix loads are masked by ``live`` so
graph-padding rows never read ``topk_slots`` (window loads are already masked
by the valid window length). This keeps the variable-length work on the top-k
and window tiles while avoiding per-lane ``where``.

Each program handles one query row, overwrites the whole row, and never reads
device values on the host, so graph capture and replay stay valid.
"""

import torch
import triton
import triton.language as tl

# Upper bound for the vector width of one fill, prefix or window tile. With
# int32/bool lanes this keeps each phase's live vectors well within the
# unified-buffer budget.
_MAX_TILE = 2048


@triton.jit(
    do_not_specialize=[
        "topk_stride",
        "page_table_stride",
        "out_stride",
        "live_rows",
    ]
)
def _append_window_to_topk_kernel(
    topk_ptr,
    seq_lens_ptr,
    page_table_ptr,
    page_rows_ptr,
    ragged_offsets_ptr,
    out_ptr,
    out_lengths_ptr,
    topk_stride,
    page_table_stride,
    out_stride,
    live_rows,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    HAS_PAGE_ROWS: tl.constexpr,
    RAGGED: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    FILL_BLOCK: tl.constexpr,
    PREFIX_BLOCK: tl.constexpr,
    WINDOW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)

    live = row < live_rows
    seq_len = tl.maximum(tl.load(seq_lens_ptr + row, mask=live, other=0), 0)
    topk_len = tl.minimum(tl.maximum(seq_len - WINDOW, 0), TOPK)
    window_len = tl.minimum(seq_len, WINDOW)
    end = topk_len + window_len

    # Padding fill: the whole fixed width, tiled in FILL_BLOCK-lane chunks.
    # Full chunks use unmasked stores; the tail chunk is masked to OUT_WIDTH.
    out_row = out_ptr + row * out_stride
    for block_idx in range(0, OUT_WIDTH // FILL_BLOCK):
        fill = block_idx * FILL_BLOCK + tl.arange(0, FILL_BLOCK)
        tl.store(out_row + fill, -1)
    if OUT_WIDTH % FILL_BLOCK > 0:
        fill = (OUT_WIDTH // FILL_BLOCK) * FILL_BLOCK + tl.arange(0, FILL_BLOCK)
        tl.store(out_row + fill, -1, mask=fill < OUT_WIDTH)

    # Copy the valid historical top-k into the first ``topk_len`` columns. The
    # load stays masked only by ``live`` for full tiles, so graph-padding rows
    # never read ``topk_slots``; the variable store is masked to ``topk_len``.
    if TOPK > 0:
        full_tiles = TOPK // PREFIX_BLOCK
        for block_idx in range(0, full_tiles):
            cols = block_idx * PREFIX_BLOCK + tl.arange(0, PREFIX_BLOCK)
            values = tl.load(topk_ptr + row * topk_stride + cols, mask=live, other=0)
            tl.store(out_row + cols, values, mask=cols < topk_len)
        if TOPK % PREFIX_BLOCK > 0:
            cols = full_tiles * PREFIX_BLOCK + tl.arange(0, PREFIX_BLOCK)
            values = tl.load(
                topk_ptr + row * topk_stride + cols,
                mask=live & (cols < TOPK),
                other=0,
            )
            tl.store(out_row + cols, values, mask=cols < topk_len)

    # Window slots are written directly after the valid top-k. The window is
    # tiled in WINDOW_BLOCK-lane chunks so large windows stay within UB.
    if RAGGED:
        offset = tl.load(ragged_offsets_ptr + row, mask=live, other=0)
    else:
        if HAS_PAGE_ROWS:
            page_row = tl.load(page_rows_ptr + row, mask=live, other=0).to(tl.int64)
        else:
            page_row = row
    for start in range(0, WINDOW, WINDOW_BLOCK):
        offs = start + tl.arange(0, WINDOW_BLOCK)
        valid = live & (offs < window_len)
        position = seq_len - window_len + offs
        if RAGGED:
            slot = offset + position
        else:
            if PAGE_SHIFT >= 0:
                page_id = position >> PAGE_SHIFT
                page_offset = position & (PAGE_SIZE - 1)
            else:
                page_id = position // PAGE_SIZE
                page_offset = position % PAGE_SIZE
            physical_page = tl.load(
                page_table_ptr + page_row * page_table_stride + page_id,
                mask=valid,
                other=0,
            )
            slot = physical_page * PAGE_SIZE + page_offset
        tl.store(out_row + topk_len + offs, slot, mask=valid)
    tl.store(out_lengths_ptr + row, end)


def append_window_to_topk(
    topk_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    window: int,
    page_size: int,
    alignment: int,
    page_rows: torch.Tensor | None = None,
    ragged_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(slots, lengths)`` for ``top-k + last window`` per query row."""
    num_rows, topk = topk_slots.shape
    live_rows = seq_lens.numel()
    out_width = (topk + window + alignment - 1) // alignment * alignment
    out = torch.empty(
        (num_rows, out_width), dtype=torch.int32, device=topk_slots.device
    )
    out_lengths = torch.empty(num_rows, dtype=torch.int32, device=topk_slots.device)
    if num_rows == 0:
        return out, out_lengths
    if live_rows == 0:
        # All rows are graph padding. On Triton-Ascend a masked load from a
        # zero-length tensor (``seq_lens``, ``page_table``, ...) still raises
        # an AI Core out-of-bounds exception, so write the empty result here.
        out.fill_(-1)
        out_lengths.zero_()
        return out, out_lengths

    fill_block = min(_MAX_TILE, triton.next_power_of_2(out_width))
    prefix_block = min(_MAX_TILE, triton.next_power_of_2(topk)) if topk > 0 else 1
    window_block = min(_MAX_TILE, triton.next_power_of_2(window))
    page_shift = page_size.bit_length() - 1 if page_size & (page_size - 1) == 0 else -1

    # Wrapper validation guarantees unit inner stride on topk_slots/page_table,
    # contiguous 1D metadata, live_rows <= num_rows, and non-empty page_table in
    # paged mode. Substitute a live dummy pointer (seq_lens) for unused empty
    # tensors in ragged or topk == 0 modes so Triton never binds a null pointer.
    ragged = ragged_offsets is not None
    topk_arg = topk_slots if topk > 0 else seq_lens
    if ragged:
        page_table_arg = seq_lens
        page_rows_arg = seq_lens
        ragged_offsets_arg = ragged_offsets
    else:
        page_table_arg = page_table
        page_rows_arg = page_rows if page_rows is not None else seq_lens
        ragged_offsets_arg = seq_lens

    _append_window_to_topk_kernel[(num_rows,)](
        topk_arg,
        seq_lens,
        page_table_arg,
        page_rows_arg,
        ragged_offsets_arg,
        out,
        out_lengths,
        topk_slots.stride(0),
        page_table.stride(0),
        out.stride(0),
        live_rows,
        TOPK=topk,
        WINDOW=window,
        PAGE_SIZE=page_size,
        PAGE_SHIFT=page_shift,
        HAS_PAGE_ROWS=page_rows is not None,
        RAGGED=ragged,
        OUT_WIDTH=out_width,
        FILL_BLOCK=fill_block,
        PREFIX_BLOCK=prefix_block,
        WINDOW_BLOCK=window_block,
    )
    return out, out_lengths
