# alloc_extend_indices

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton_small_page` | Supported | Supported |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices


def alloc_extend_indices(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
    *,
    impl="auto",
    num_new_pages=None,
): ...
```

## Description

Fills packed slot indices for appended tokens, first using the old partial page and then consuming free page IDs in batch order. This interface returns no page-count buffer and does not mutate free_pages. It preserves the index dtypes of the caller-provided tensors.

## Parameters and return value

All tensors must be on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `pre_lens` | Tensor | `Required` | Contiguous INT32/INT64 [batch] existing sequence lengths. |
| `seq_lens` | Tensor | `Required` | Contiguous INT32/INT64 [batch] target lengths, at least pre_lens. |
| `last_loc` | Tensor | `Required` | Contiguous integer [batch] last occupied slot; -1 for empty prefixes. |
| `free_pages` | Tensor | `Required` | Contiguous integer [pages] free page IDs, sufficient for all extensions. |
| `page_size` | int | `Required` | Number of slots per page, greater than zero. |
| `out_indices` | Tensor | `Required` | Writable integer [sum(seq_lens-pre_lens)] packed slots. |
| `max_num_extend_tokens` | int | `Required` | Upper bound on each request's appended token count. The default Triton backend uses it to size its loop. |
| `impl` | str | `'auto'` | Selects `auto`, `triton`, `triton_small_page`, or `torch_native`. |
| `num_new_pages` | int or None | `None` | Total new KV pages required by the batch. With a count below 200, `auto` selects `triton_small_page`. With a count of 200 or more, or when omitted, it selects `triton`. |

| Return | Type | Description |
| --- | --- | --- |
| result | None | Writes out_indices in place. |

## triton backend

- Launches one program per request to fill the remaining positions in an existing page, new full pages, and the final partial page.
- Page sizes of 96 and 128 slots have been tested on arch22 with Triton-Ascend 3.6.0.

## triton_small_page backend

The 200-page threshold comes from SGLang's NPU allocator. [SGLang allocator source](https://github.com/sgl-project/sglang/blob/fc74f9527cfaaebb0f3ed64237cd8518fa187775/python/sglang/srt/hardware_backend/npu/allocator_npu.py#L57-L74)

Each request reads its growth from the length tensors. For a fixed page size and length dtype, the kernel reuses its compiled code across batch sizes, extension lengths, and offsets into the free-page and last-location tensors. Tested page sizes include 96 and 128 slots.

## torch_native backend

- Computes the remaining capacity and new-page requirements per request, using PyTorch arange and page indexing to form token locations.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

pre = torch.tensor([1], device="npu", dtype=torch.int32)
seq = torch.tensor([3], device="npu", dtype=torch.int32)
last = torch.tensor([0], device="npu", dtype=torch.int32)
pages = torch.tensor([4], device="npu", dtype=torch.int32)
out = torch.empty(2, device="npu", dtype=torch.int32)
alloc_extend_indices(pre, seq, last, pages, 16, out, 2, impl="triton")
```
