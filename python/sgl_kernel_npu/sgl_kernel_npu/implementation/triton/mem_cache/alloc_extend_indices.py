import torch
import triton
import triton.language as tl

# Up to 512 requests, the single-kernel chunked scan avoids eager cumsum launch
# overhead (13-44 us vs ~71 us on Ascend 950PR). Above 512 requests, the O(BS^2)
# per-program scan crosses over (106-947 us at BS=1024..4096 vs 70-122 us with
# precomputed prefix sums), so switch to a shared prefix sum + direct kernel.
_PRECOMPUTE_PREFIX_THRESHOLD = 512


@triton.jit(do_not_specialize=["bs_upper", "max_num_extend_tokens", "free_page_ptr"])
def alloc_extend_kernel(
    pre_lens_ptr,
    seq_lens_ptr,
    last_loc_ptr,
    free_page_ptr,
    out_indices,
    bs_upper,
    page_size: tl.constexpr,
    max_num_extend_tokens,
    BLOCK_SIZE: tl.constexpr = 2048,
):
    pid = tl.program_id(0)

    BLOCK_BS: tl.constexpr = 256
    load_offset = tl.arange(0, BLOCK_BS)
    seq_lens = tl.load(seq_lens_ptr + load_offset, mask=load_offset <= pid, other=0)
    pre_lens = tl.load(pre_lens_ptr + load_offset, mask=load_offset <= pid, other=0)
    extend_lens = seq_lens - pre_lens
    num_new_pages = (seq_lens + page_size - 1) // page_size - (
        pre_lens + page_size - 1
    ) // page_size
    for block_start in range(BLOCK_BS, pid + 1, BLOCK_BS):
        b_off = block_start + tl.arange(0, BLOCK_BS)
        b_seq = tl.load(seq_lens_ptr + b_off, mask=b_off <= pid, other=0)
        b_pre = tl.load(pre_lens_ptr + b_off, mask=b_off <= pid, other=0)
        extend_lens += b_seq - b_pre
        num_new_pages += (b_seq + page_size - 1) // page_size - (
            b_pre + page_size - 1
        ) // page_size

    seq_len = tl.load(seq_lens_ptr + pid)
    pre_len = tl.load(pre_lens_ptr + pid)
    extend_len = seq_len - pre_len

    sum_extend_lens = tl.sum(extend_lens)
    output_start_loc = sum_extend_lens - extend_len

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


@triton.jit(do_not_specialize=["max_num_extend_tokens", "free_page_ptr"])
def _alloc_extend_precomputed_kernel(
    pre_lens_ptr,
    seq_lens_ptr,
    last_loc_ptr,
    free_page_ptr,
    out_indices,
    output_starts_ptr,
    page_starts_ptr,
    page_size: tl.constexpr,
    max_num_extend_tokens,
    BLOCK_SIZE: tl.constexpr = 2048,
):
    pid = tl.program_id(0)

    seq_len = tl.load(seq_lens_ptr + pid)
    pre_len = tl.load(pre_lens_ptr + pid)
    output_start_loc = tl.load(output_starts_ptr + pid)
    new_page_start_loc = tl.load(page_starts_ptr + pid)

    num_page_start_loc_self = (seq_len + page_size - 1) // page_size - (
        pre_len + page_size - 1
    ) // page_size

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


def alloc_extend_indices(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
):
    bs = pre_lens.numel()
    if bs == 0:
        return
    if bs <= _PRECOMPUTE_PREFIX_THRESHOLD:
        alloc_extend_kernel[(bs,)](
            pre_lens,
            seq_lens,
            last_loc,
            free_pages,
            out_indices,
            triton.next_power_of_2(bs),
            page_size,
            max_num_extend_tokens,
        )
        return
    extend_lens = seq_lens - pre_lens
    num_new_pages = (seq_lens + page_size - 1) // page_size - (
        pre_lens + page_size - 1
    ) // page_size
    output_starts = torch.cumsum(extend_lens, dim=0) - extend_lens
    page_starts = torch.cumsum(num_new_pages, dim=0) - num_new_pages
    _alloc_extend_precomputed_kernel[(bs,)](
        pre_lens,
        seq_lens,
        last_loc,
        free_pages,
        out_indices,
        output_starts,
        page_starts,
        page_size,
        max_num_extend_tokens,
    )
