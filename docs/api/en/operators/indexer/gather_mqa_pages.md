# gather_mqa_pages

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import gather_mqa_pages

def gather_mqa_pages(cache, pages, *, impl="auto"):
    ...
```

## Description

Gather whole MXFP4 pages in the order given by `pages`. Each input page contains all S packed keys followed by all S scale vectors. For slot `s` on the i-th selected page, output row `i * S + s` holds slot `s` of physical page `pages[i]`. Repeated page IDs duplicate rows. The cache is read-only.

## Parameters and return value

Use contiguous tensors on the same Ascend 950 NPU.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `cache` | `torch.Tensor` | `[P, S * 68]` | `uint8` | Required | P physical pages with S = 64 or 128 slots. Each slot uses 64 key bytes and 4 scale bytes. |
| `pages` | `torch.Tensor` | `[M]` | `int32, int64` | Required | Physical page IDs in request order. Callers must ensure every ID is in `[0, P)`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"triton"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `keys` | `torch.Tensor` | `[N, 64]` | `uint8` | First tuple element. Contiguous packed keys with `N = M * S`. |
| `scales` | `torch.Tensor` | `[N, 4]` | `uint8` | Second tuple element. Contiguous E8M0 scales in the same row order. |

## triton backend

Triton copies the two byte ranges of each page into separate outputs. Pass the visible bounds to [prefill_mqa_logits](prefill_mqa_logits.md) to exclude unused slots at the end of each request.

## torch_native backend

Use `impl="torch_native"` to check the output against PyTorch page selection and splitting.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import gather_mqa_pages

cache = torch.full((4, 64 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 64 * 64:] = 127
pages = torch.tensor([1, 3, 1, 0], dtype=torch.int32, device="npu")
keys, scales = gather_mqa_pages(cache, pages, impl="auto")
assert keys.shape == (256, 64) and scales.shape == (256, 4)
```
