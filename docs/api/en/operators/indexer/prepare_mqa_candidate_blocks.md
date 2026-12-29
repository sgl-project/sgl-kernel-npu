# prepare_mqa_candidate_blocks

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import prepare_mqa_candidate_blocks

def prepare_mqa_candidate_blocks(candidates, counts, lengths, block_size, *, impl="auto"):
    ...
```

## Description

Pad sorted request-local block IDs with `INT32_MAX` and count visible tokens in compact order. Only the last visible block may be partial.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `candidates` | `torch.Tensor` | `[R, C]` | `int32` | Required | C > 0. Each valid prefix contains strictly increasing visible block IDs. Strided input is allowed. |
| `counts` | `torch.Tensor` | `[R]` | `int32` | Required | Valid prefix lengths in `[0, C]`. Strided input is allowed. |
| `lengths` | `torch.Tensor` | `[R]` | `int32` | Required | Causal token lengths before block selection. |
| `block_size` | `int` | — | — | Required | Number of tokens per block, 8 or 16. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"triton"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `blocks` | `torch.Tensor` | `[R, C]` | `int32` | Contiguous, padded logical block IDs. |
| `compact_lens` | `torch.Tensor` | `[R]` | `int32` | Valid score counts for [indexer_topk](indexer_topk.md). |

## triton backend

Triton checks whether the last selected block contains the causal boundary and deducts any missing tokens.

## torch_native backend

Sums the visible width of each selected block with PyTorch.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import prepare_mqa_candidate_blocks

candidates = torch.tensor([[2, 5, 9], [1, -1, -1]], dtype=torch.int32, device="npu")
counts = torch.tensor([3, 1], dtype=torch.int32, device="npu")
lengths = torch.tensor([75, 16], dtype=torch.int32, device="npu")
blocks, compact_lens = prepare_mqa_candidate_blocks(candidates, counts, lengths, 8, impl="auto")
assert compact_lens.tolist() == [19, 8]
assert blocks[1, 1].item() == torch.iinfo(torch.int32).max
```
