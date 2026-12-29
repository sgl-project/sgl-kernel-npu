# SPDX-License-Identifier: Apache-2.0
"""Eager reference for the fixed-width GLM KPool inputs."""

import torch


def prepare_hif8_qsmla(indices, query_ends, cu_q, used_q, lengths, empty_rows):
    rows = indices.shape[0]
    batch = query_ends.numel()
    if not batch or not rows or rows % batch:
        raise ValueError("Expected non-empty fixed-width query slots")
    # Physical offsets include graph padding. Only live query rows count keys.
    cu_q.copy_(
        torch.arange(batch + 1, device=indices.device, dtype=torch.int32)
        * (rows // batch)
    )
    used_q.copy_(torch.diff(query_ends, prepend=query_ends.new_zeros(1)))
    counts = (indices >= 0).sum(dim=-1, dtype=torch.int32)
    counts[torch.arange(rows, device=indices.device) >= query_ends[-1]] = 0
    lengths.copy_(counts.view_as(lengths))
    empty_rows.copy_((counts == 0).view_as(empty_rows))
