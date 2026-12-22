"""Independent CPU FP64 per-row/head MQA reference; never a graph fallback."""

import math

import torch


def _validate_min_scored_len(min_scored_len):
    if (
        not isinstance(min_scored_len, int)
        or isinstance(min_scored_len, bool)
        or min_scored_len < 0
    ):
        raise ValueError(
            f"min_scored_len must be a non-negative int, got {min_scored_len!r}"
        )


def _score_row(q_row, selected):
    values = torch.zeros(selected.shape[0], dtype=torch.float64, device="cpu")
    for head in range(q_row.shape[0]):
        values += (selected @ q_row[head].double()).clamp_min(0)
    return values / math.sqrt(q_row.shape[-1])


def _ref_mqa_packed(q, k, starts, ends):
    q_cpu, k_cpu, starts_cpu, ends_cpu = (
        x.detach().cpu() for x in (q, k, starts, ends)
    )
    width = k_cpu.shape[0]
    out = torch.full(
        (q_cpu.shape[0], width), -float("inf"), dtype=torch.float64, device="cpu"
    )
    for row in range(q_cpu.shape[0]):
        start, end = int(starts_cpu[row]), int(ends_cpu[row])
        selected = k_cpu[start:end, 0].double()
        out[row, start:end] = _score_row(q_cpu[row], selected)
    return out.float().to(q.device)


def _ref_mqa_paged(q, cache, table, lengths, width, min_scored_len):
    rows = q.shape[0]
    if rows == 0 or width == 0:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )

    lengths_cpu = lengths.detach().cpu()
    scored_rows = []
    for row in range(rows):
        end = int(lengths_cpu[row])
        if end > 0 and not (min_scored_len > 0 and end <= min_scored_len):
            scored_rows.append((row, end))

    if not scored_rows:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )

    page_size = cache.shape[1]
    scored_indices = [row for row, _ in scored_rows]
    page_counts = [(end + page_size - 1) // page_size for _, end in scored_rows]
    max_pages = max(page_counts)

    table_row_ids = torch.tensor(scored_indices, dtype=torch.long, device=table.device)
    table_cpu = table.detach().index_select(0, table_row_ids)[:, :max_pages].cpu()

    per_row_pages = [
        table_cpu[idx, :count].long() for idx, count in enumerate(page_counts)
    ]
    unique_pages, inverse = torch.unique(torch.cat(per_row_pages), return_inverse=True)
    row_local_pages = inverse.split(page_counts)

    cache_cpu = cache.detach().index_select(0, unique_pages.to(cache.device)).cpu()
    q_row_ids = torch.tensor(scored_indices, dtype=torch.long, device=q.device)
    q_cpu = q.detach().index_select(0, q_row_ids).cpu()

    out = torch.full((rows, width), -float("inf"), dtype=torch.float64, device="cpu")
    for idx, (row, end) in enumerate(scored_rows):
        positions = torch.arange(end, device="cpu")
        local_pages = row_local_pages[idx][positions // page_size]
        selected = cache_cpu[local_pages, positions % page_size, 0].double()
        out[row, :end] = _score_row(q_cpu[idx], selected)
    return out.float().to(q.device)


def packed(q, k, starts, ends):
    return _ref_mqa_packed(q, k, starts, ends)


def paged(q, cache, table, lengths, width, min_scored_len=0):
    _validate_min_scored_len(min_scored_len)
    return _ref_mqa_paged(q, cache, table, lengths, width, min_scored_len)
