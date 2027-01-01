# candidate_block_max

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unsupported |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

The default `impl="auto"` uses Triton on arch22 and TileLang-Ascend with SimdVF on arch35 when available. It falls back to `torch_native` when TileLang is disabled or unavailable on arch35.

## Signature

`candidate_block_max(logits, lengths, block_size, *, impl="auto") -> (scores, counts)`

## Description

Reduce each visible block to its maximum for C1 candidate selection. The newest visible block always scores positive infinity, even when it is full. Earlier blocks saturate at the largest finite BF16 value. A row of length zero has no valid scores.

## Parameters

| Name | Type | Shape | Dtype | Default | Description |
| --- | --- | --- | --- | --- | --- |
| `logits` | torch.Tensor | [R, W] | BF16 | Required | NPU tensor with contiguous columns. Gaps between rows are allowed. |
| `lengths` | torch.Tensor | [R] | INT32 | Required | Contiguous on the same NPU. The caller must ensure each length is in [0, W]. |
| `block_size` | int | — | — | Required | 8 or 16 |
| `impl` | str | — | — | `"auto"` | Keyword only. May also be `triton`, `tilelang`, or `torch_native`. |

## Returns

| Name | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `scores` | torch.Tensor | [R, P] | BF16 | P is ceil(W / block_size) rounded up to a multiple of 512 for 1024-byte row alignment. |
| `counts` | torch.Tensor | [R] | INT32 | ceil(lengths / block_size) before TopK selection. |

Both outputs stay on the input device. Only read `scores[r, :counts[r]]`. Pass `counts` as the exclusive row ends to TopK. The suffix may contain data from an earlier graph replay.

## tilelang

Set `SGL_NPU_DISABLE_TILELANG=1` before capture to disable TileLang. Explicit `tilelang` raises when unavailable. Compilation and execution errors propagate.

## torch_native

Uses PyTorch on the same NPU. Select explicitly to compare results or performance.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import candidate_block_max

logits = torch.arange(24, device="npu").to(torch.bfloat16).reshape(1, 24)
lengths = torch.tensor([16], dtype=torch.int32, device="npu")
scores, counts = candidate_block_max(logits, lengths, 8)
# counts = [2], scores[0, :2] = [7, +inf]
```
