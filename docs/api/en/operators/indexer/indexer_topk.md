# indexer_topk

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepselect` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import indexer_topk

def indexer_topk(logits, lengths, k, *, impl="auto"):
    ...
```

## Description

Select the k highest scores within each visible row prefix. Output columns are sorted by increasing index. Ties at the cutoff can produce different valid selections. For sparse scores, pass the compact lengths.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `logits` | `torch.Tensor` | `[R, W]` | `bfloat16` | Required | Contiguous columns and DeepSelect-aligned row strides. |
| `lengths` | `torch.Tensor` | `[R]` | `int32` | Required | Visible column counts in `[0, W]`. |
| `k` | `int` | — | — | Required | Positive output width. For nonempty inputs, `min(k, W) <= 4096`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepselect"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[R, k]` | `int32` | Selected columns followed by -1 padding, including when k exceeds W. |

## deepselect backend

Calls DeepSelect with `sorted_index=True` and a selection width of `min(k, W)`. Empty inputs produce only -1 padding.

## torch_native backend

Runs PyTorch Top-K on each CPU prefix, sorts indices and copies them back to the NPU.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import indexer_topk

scores = torch.zeros(2, 512, device="npu", dtype=torch.bfloat16)
scores[:, 1] = 3
scores[:, 4] = 5
lengths = torch.tensor([5, 1], device="npu", dtype=torch.int32)
ids = indexer_topk(scores, lengths, 2, impl="auto")
assert ids.tolist() == [[1, 4], [0, -1]]
```
