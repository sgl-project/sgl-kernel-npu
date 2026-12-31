# SPDX-License-Identifier: Apache-2.0

import torch


def prepare_paged_mqa_rows(final_lens, cu_query_lens, page_table, rows, compress_ratio):
    """Reference with one sentinel request for padded query rows."""
    seq = torch.arange(rows, device=final_lens.device, dtype=torch.int32)
    owners = torch.searchsorted(cu_query_lens[1:], seq, right=True)
    end = torch.nn.functional.pad(cu_query_lens[1:], (0, 1), value=rows)
    final = torch.nn.functional.pad(final_lens, (0, 1))
    visible = (final[owners] - (end[owners] - seq - 1)).clamp_min(0)
    pages = torch.nn.functional.pad(page_table[: final_lens.numel()], (0, 0, 0, 1))
    return (
        (visible // compress_ratio).to(torch.int32).view(-1, 1),
        owners.to(torch.int32),
        pages[owners].to(torch.int32),
    )
