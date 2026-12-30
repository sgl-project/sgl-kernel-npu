# SPDX-License-Identifier: Apache-2.0
"""Independent eager reference for GLM's per-tensor HiF8 sparse MLA."""

import torch

from .dsv4_sparse_mla_metadata import DSV4SparseMLAMetadata
from .sparse_flash_mla import _softmax_with_sinks


def _hif8_table():
    # Ascend HiFloat8 Format for Deep Learning (arXiv:2409.16626), Tables 3-4.
    # Within each dot prefix, positive exponents precede negative ones.
    positive = [0.0] + [2.0**e for e in range(-22, -15)]
    for bits, exponents in (
        (3, (0, 1, -1, 2, 3, -2, -3)),
        (2, (*range(4, 8), *range(-4, -8, -1))),
        (1, (*range(8, 16), *range(-8, -16, -1))),
    ):
        for exponent in exponents:
            positive.extend(
                (1 + m / (1 << bits)) * 2.0**exponent for m in range(1 << bits)
            )
    positive[0x6F] = float("inf")
    return torch.tensor(
        positive + [float("nan")] + [-x for x in positive[1:]],
        device="cpu",
        dtype=torch.float32,
    )


def quant_sparse_flash_mla(
    q,
    *,
    q_descale,
    ori_kv,
    ori_kv_descale,
    ori_block_table,
    ori_sparse_indices,
    cu_seqlens_q,
    seqused_ori_kv,
    seqused_q=None,
    ori_topk_length=None,
    sinks=None,
    metadata=None,
    softmax_scale=1.0,
    return_softmax_lse=False,
    layout_q="TND",
    layout_kv="PA_BBND",
    topk_value_mode=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    cmp_ratio=1,
    ori_win_left=-1,
    ori_win_right=-1,
):
    """Evaluate explicit logical indices on CPU, independently of CANN tiling."""
    if (layout_q, layout_kv) != ("TND", "PA_BBND") or ori_kv.shape[2] != 1:
        raise NotImplementedError("Expected TND queries and one PA_BBND KV head")
    if (
        ori_mask_mode,
        cmp_mask_mode,
        cmp_ratio,
        ori_win_left,
        ori_win_right,
        topk_value_mode,
    ) != (0, 0, 1, -1, -1, 1):
        raise NotImplementedError("Only explicit original-KV indices are supported")
    if q.element_size() != 1 or ori_kv.element_size() != 1:
        raise ValueError("Expected byte-encoded HiF8 inputs")
    if isinstance(metadata, DSV4SparseMLAMetadata):
        for name, value in (
            ("num_heads_q", q.shape[1]),
            ("head_dim", q.shape[2]),
            ("batch_size", len(cu_seqlens_q) - 1),
            ("ori_topk", ori_sparse_indices.shape[-1]),
        ):
            if metadata.parameters.get(name, value) != value:
                raise ValueError(f"Metadata mismatch for {name}")

    table = _hif8_table()
    queries = table[q.view(torch.uint8).cpu().long()] * q_descale.item()
    # Decode only the selected rows of the paged cache.
    cache = ori_kv.view(torch.uint8).cpu()
    kv_scale = ori_kv_descale.item()
    pages = ori_block_table.cpu().long()
    indices = ori_sparse_indices.cpu().long()
    offsets = cu_seqlens_q.tolist()
    used = seqused_q.tolist() if seqused_q is not None else None
    lengths = ori_topk_length.cpu().reshape(-1) if ori_topk_length is not None else None
    sink = sinks.float().cpu() if sinks is not None else None
    output = torch.zeros_like(queries)
    lse = torch.zeros((1, *queries.shape[:2]), device="cpu", dtype=torch.float32)
    for b, kv_len in enumerate(seqused_ori_kv.tolist()):
        start = offsets[b]
        end = start + used[b] if used is not None else offsets[b + 1]
        for row in range(start, end):
            ids = indices[row, 0]
            if lengths is not None:
                ids = ids[: int(lengths[row])]
            ids = ids[(ids >= 0) & (ids < kv_len)]
            if not ids.numel():
                continue
            blocks = pages[b, ids // cache.shape[1]]
            keys = table[cache[blocks, ids % cache.shape[1], 0].long()] * kv_scale
            scores = (queries[row] @ keys.T) * softmax_scale
            probs, lse[0, row], _ = _softmax_with_sinks(scores, sink)
            output[row] = probs @ keys
    if not return_softmax_lse:
        lse = lse.new_empty(0)
    return output.to(device=q.device, dtype=torch.bfloat16), lse.to(q.device)
