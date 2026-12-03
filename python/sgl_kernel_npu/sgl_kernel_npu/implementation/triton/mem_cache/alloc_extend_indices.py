from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["max_num_extend_tokens"])
def alloc_extend_kernel(
    pre_lens_ptr,
    seq_lens_ptr,
    last_loc_ptr,
    free_page_ptr,
    out_indices,
    bs_upper: tl.constexpr,
    page_size: tl.constexpr,
    max_num_extend_tokens,
    BLOCK_SIZE: tl.constexpr = 2048,
):
    pid = tl.program_id(0)

    load_offset = tl.arange(0, bs_upper)
    seq_lens = tl.load(seq_lens_ptr + load_offset, mask=load_offset <= pid)
    pre_lens = tl.load(pre_lens_ptr + load_offset, mask=load_offset <= pid)
    extend_lens = seq_lens - pre_lens

    seq_len = tl.load(seq_lens_ptr + pid)
    pre_len = tl.load(pre_lens_ptr + pid)
    extend_len = seq_len - pre_len

    sum_extend_lens = tl.sum(extend_lens)
    output_start_loc = sum_extend_lens - extend_len

    num_pages_after = (seq_lens + page_size - 1) // page_size
    num_pages_before = (pre_lens + page_size - 1) // page_size
    num_new_pages = num_pages_after - num_pages_before

    num_page_start_loc_self = (seq_len + page_size - 1) // page_size - (
        pre_len + page_size - 1
    ) // page_size
    sum_num_new_pages = tl.sum(num_new_pages)
    new_page_start_loc = sum_num_new_pages - num_page_start_loc_self

    # Part 1: fill the old partial page
    last_loc = tl.load(last_loc_ptr + pid)
    num_part1 = (
        min(seq_len, (pre_len + page_size - 1) // page_size * page_size) - pre_len
    )
    offset_one_page = tl.arange(0, page_size)
    tl.store(
        out_indices + output_start_loc + offset_one_page,
        last_loc + 1 + offset_one_page,
        mask=offset_one_page < num_part1,
    )
    if pre_len + num_part1 == seq_len:
        return

    # Part 2: fill the new full pages
    num_part2 = (
        seq_len // page_size * page_size
        - (pre_len + page_size - 1) // page_size * page_size
    )

    num_loop = tl.cdiv(max_num_extend_tokens, BLOCK_SIZE)
    blk_offset = tl.arange(0, BLOCK_SIZE)
    for i in range(num_loop):
        offset_many_page = blk_offset + i * BLOCK_SIZE
        page_start = tl.load(
            free_page_ptr + new_page_start_loc + offset_many_page // page_size,
            mask=offset_many_page < num_part2,
        )
        tl.store(
            out_indices + output_start_loc + num_part1 + offset_many_page,
            page_start * page_size + offset_many_page % page_size,
            mask=offset_many_page < num_part2,
        )

    if pre_len + num_part1 + num_part2 == seq_len:
        return

    # Part 3: fill the new partial page
    num_part3 = seq_len - seq_len // page_size * page_size
    start_loc = tl.load(
        free_page_ptr + new_page_start_loc + num_page_start_loc_self - 1
    )
    tl.store(
        out_indices + output_start_loc + num_part1 + num_part2 + offset_one_page,
        start_loc * page_size + offset_one_page,
        mask=offset_one_page < num_part3,
    )


@triton.jit
def _preceding_counts(pre_ptr, seq_ptr, rows, request, PAGE_SIZE: tl.constexpr):
    pre = tl.load(pre_ptr + rows, rows < request, other=0).to(tl.int64)
    seq = tl.load(seq_ptr + rows, rows < request, other=0).to(tl.int64)
    growth = seq - pre
    tail = tl.minimum(growth, (PAGE_SIZE - pre % PAGE_SIZE) % PAGE_SIZE)
    return tl.sum(growth, 0), tl.sum(tl.cdiv(growth - tail, PAGE_SIZE), 0)


@triton.jit(do_not_specialize=["last_ptr", "free_ptr", "out_ptr"])
def _alloc_extend_pages_kernel(
    pre_ptr,
    seq_ptr,
    last_ptr,
    free_ptr,
    out_ptr,
    chunk_totals,
    PAGE_SIZE: tl.constexpr,
    BLOCK_PAGE: tl.constexpr,
    BLOCK_BATCH: tl.constexpr,
):
    request = tl.program_id(0)
    worker = tl.program_id(1)
    workers = tl.num_programs(1)
    rows = tl.arange(0, BLOCK_BATCH)
    chunk = request // BLOCK_BATCH
    out_start, page_start = _preceding_counts(
        pre_ptr, seq_ptr, chunk * BLOCK_BATCH + rows, request, PAGE_SIZE
    )
    if chunk_totals is not None:
        num_chunks = tl.cdiv(tl.num_programs(0), BLOCK_BATCH)
        for start in range(0, chunk, BLOCK_BATCH):
            ids = start + rows
            out_start += tl.sum(tl.load(chunk_totals + ids, ids < chunk, 0), 0)
            page_start += tl.sum(
                tl.load(chunk_totals + num_chunks + ids, ids < chunk, 0), 0
            )

    pre = tl.load(pre_ptr + request).to(tl.int64)
    growth = tl.load(seq_ptr + request).to(tl.int64) - pre
    tail = tl.minimum(growth, (PAGE_SIZE - pre % PAGE_SIZE) % PAGE_SIZE)
    slot = tl.arange(0, BLOCK_PAGE)
    if worker == 0 and tail > 0:
        last = tl.load(last_ptr + request).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + out_start + slot, last + 1 + slot, slot < tail)

    # Distribute each request's new pages across workers. Load each page ID once.
    remaining = growth - tail
    for page in range(worker, tl.cdiv(remaining, PAGE_SIZE), workers):
        page_id = tl.load(free_ptr + page_start + page).to(tl.int64)
        first_slot = (page_id * PAGE_SIZE).to(out_ptr.dtype.element_ty)
        offset = page.to(tl.int64) * PAGE_SIZE
        used = tl.minimum(remaining - offset, PAGE_SIZE).to(tl.int32)
        tl.store(
            out_ptr + out_start + tail + offset + slot,
            first_slot + slot,
            slot < used,
        )


@triton.jit(do_not_specialize=["batch"])
def _alloc_extend_chunk_totals(
    pre_ptr, seq_ptr, totals, batch, PAGE_SIZE: tl.constexpr, BLOCK_BATCH: tl.constexpr
):
    chunk = tl.program_id(0)
    rows = chunk * BLOCK_BATCH + tl.arange(0, BLOCK_BATCH)
    tokens, pages = _preceding_counts(pre_ptr, seq_ptr, rows, batch, PAGE_SIZE)
    tl.store(totals + chunk, tokens)
    tl.store(totals + tl.num_programs(0) + chunk, pages)


@lru_cache(maxsize=None)
def _is_910_93(device):
    return torch.npu.get_device_name(device).startswith("Ascend910_93")


def alloc_extend_indices(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
):
    batch = pre_lens.numel()
    if page_size in (96, 128) and batch and _is_910_93(pre_lens.device):
        # Bound the grid even when the caller supplies the whole batch's token count.
        workers = max(
            1, min(triton.cdiv(max_num_extend_tokens, page_size), 64 // batch)
        )
        block_batch = 32
        num_chunks = triton.cdiv(batch, block_batch)
        chunk_totals = None
        if num_chunks > 1:
            # Share completed chunks' token and page counts between requests.
            chunk_totals = torch.empty(
                (2, num_chunks), dtype=torch.int64, device=pre_lens.device
            )
            _alloc_extend_chunk_totals[(num_chunks,)](
                pre_lens, seq_lens, chunk_totals, batch, page_size, block_batch
            )
        _alloc_extend_pages_kernel[(batch, workers)](
            pre_lens,
            seq_lens,
            last_loc,
            free_pages,
            out_indices,
            chunk_totals,
            page_size,
            triton.next_power_of_2(page_size),
            block_batch,
        )
        return
    alloc_extend_kernel[(pre_lens.numel(),)](
        pre_lens,
        seq_lens,
        last_loc,
        free_pages,
        out_indices,
        triton.next_power_of_2(pre_lens.numel()),
        page_size,
        max_num_extend_tokens,
    )
