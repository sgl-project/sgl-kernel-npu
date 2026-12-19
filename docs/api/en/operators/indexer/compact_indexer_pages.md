# compact_indexer_pages

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not supported |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.indexer import compact_indexer_pages

compact_indexer_pages(blocks, query_offsets, kv_lengths, block_table, num_key_pages, *, candidate_lengths=None, impl="auto")
```

## Description

Translate eight-key candidates from a 64-key paged pool into a per-query table for a virtual pool where each key occurs twice in adjacent slots. A virtual page holds 16 rows. This operator does not create the duplicated keys or run the indexer.

For a query row `r` of request `b`, the visible prefix ends at `kv_lengths[b] - query_offsets[b+1] + r + 1` (exclusive). Drop invalid candidates, out-of-range physical pages and later occurrences of the same logical block. Preserve candidate order among complete blocks. Place the one possible partial block last.

## Parameters and return values

All tensors are int32 on one device, contiguous except for the outer stride of `block_table`.

| Parameter | Type or shape | Meaning |
| --- | --- | --- |
| `blocks` | `[rows, 1, 2048]` | Logical eight-key block IDs. Negative entries are invalid. |
| `query_offsets` | `[requests + 1]` | Nondecreasing offsets from zero; rows after the final span are padding. |
| `kv_lengths` | `[requests]` | Final logical key counts for 1–64 requests. |
| `block_table` | `[requests, pages]` | Physical 64-key page IDs, 1–2048 columns. |
| `num_key_pages` | int | Physical page count, 1–4096. |
| `candidate_lengths` | `[rows, 1]` or None | Valid candidate prefix sizes. Omit when the producer reserves an empty length tensor and pads with -1. |
| `impl` | str | `auto` and `triton` require arch22, like the candidate producer. `torch_native` selects the reference. |

Returns `(logical, physical, used, launch)`. The first two are zero-padded `[rows, 2048]` block IDs and virtual page IDs. For block `b` on physical page `p`, the virtual page is `8*p + b%8`. Both lengths are `[rows]` in **duplicated rows**, not logical keys. `used` is zero on empty rows, `launch = max(used, 1)` permits a dummy read. Use `used`, not `launch`, to reject padding in results.

## triton backend

Sort block IDs with their original positions to find the first occurrence, then sort those positions by full, partial and invalid groups. All page lookups are bounded.

## torch_native backend

Uses stable sort, gather, cumulative counts and scatter to build both tables.

## Example

```python
import torch
from sgl_kernel_npu.operators.indexer import compact_indexer_pages

blocks = torch.full((1, 1, 2048), -1, device="npu", dtype=torch.int32)
blocks[0, 0, :3] = blocks.new_tensor([1, 0, 1])
logical, physical, used, launch = compact_indexer_pages(
    blocks, blocks.new_tensor([0, 1]), blocks.new_tensor([10]), blocks.new_tensor([[2]]), 3
)
assert logical[0, :2].tolist() == [0, 1]
assert physical[0, :2].tolist() == [16, 17]
assert used.item() == launch.item() == 20
```
