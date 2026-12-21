"""Deduplicate ranked key offsets and recover logical token IDs on chip."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import extension as tx

from ..utils.triton_utils import get_device_properties
from .compact_indexer_pages import _first_occurrences


@triton.jit(do_not_specialize=["rows"])
def _unpack_indexer_topk_kernel(
    selected,
    order,
    logical,
    used,
    result,
    rows,
    WIDTH: tl.constexpr,
    PAGES: tl.constexpr,
):
    positions = tl.arange(0, WIDTH)
    output = tl.arange(0, WIDTH // 2)
    columns = tl.arange(0, PAGES)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        base = row.to(tl.int64)
        offset = base * WIDTH + positions
        slots = tl.load(selected + offset)
        permutation = tl.load(order + offset).to(tl.int32)
        ranked = tl.gather(slots, permutation, axis=0)
        limit = tl.minimum(tl.load(used + row), PAGES * 16)
        valid = (ranked >= 0) & (ranked < limit)
        tokens = tl.where(valid, ranked >> 1, PAGES * 8)
        ordered, rank, first = _first_occurrences(tokens, positions, WIDTH)
        keep = first & (ordered < PAGES * 8)
        ranks = tx.sort(tl.where(keep, rank, WIDTH).to(tl.float32), dim=0)
        chosen = tl.gather(ranks.to(tl.int32), output, axis=0)
        present = chosen < WIDTH
        token = tl.gather(tokens, tl.where(present, chosen, 0), axis=0)
        table = tl.load(logical + base * PAGES + columns)
        block = tl.gather(table, tl.where(present, token >> 3, 0), axis=0)
        index = tl.where(present, block * 8 + (token & 7), -1)
        tl.store(result + base * (WIDTH // 2) + output, index)


def unpack_indexer_topk(selected, scores, logical, used):
    if selected.device.type != "npu":
        raise ValueError("Triton candidate unpacking requires an NPU")
    rows, _, width = selected.shape
    result = selected.new_empty((rows, width // 2))
    if rows:
        with torch.npu.device(selected.device):
            _, cores = get_device_properties()
            order = scores[:, 0].argsort(dim=1, descending=True)
            _unpack_indexer_topk_kernel[(min(rows, cores),)](
                selected,
                order,
                logical,
                used,
                result,
                rows,
                WIDTH=width,
                PAGES=logical.shape[1],
            )
    return result
