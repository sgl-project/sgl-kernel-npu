# restore_mqa_indices

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import restore_mqa_indices

def restore_mqa_indices(indices, blocks, block_size, *, impl="auto"):
    ...
```

## Description

Map each compact index j to `blocks[r, j // block_size] * block_size + j % block_size` in place. Negative indices, out-of-range block columns and padded blocks yield -1.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[R, K]` | `int32` | Required | Writable [indexer_topk](indexer_topk.md) output with contiguous columns and nonoverlapping rows. |
| `blocks` | `torch.Tensor` | `[R, C]` | `int32` | Required | Request-local IDs from [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md), C > 0. |
| `block_size` | `int` | — | — | Required | Number of tokens per block, 8 or 16. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"tilelang"` when TileLang-Ascend SimdVF is available with 8-element aligned row strides and `C <= 4096`, otherwise `"triton"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[R, K]` | `int32` | The input tensor updated with logical token positions. |

## tilelang backend

Uses a persistent SimdVF TileLang kernel with vectorized `vgather2` over UB-resident candidate blocks when row strides are 8-element aligned and `C <= 4096`.

## triton backend

Triton looks up the block and writes the logical index back to the same row.

## torch_native backend

Uses PyTorch gather and a validity mask, then copies the result into `indices`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import restore_mqa_indices

ids = torch.tensor([[0, 10, 18, -1]], dtype=torch.int32, device="npu")
blocks = torch.tensor([[2, 5, 9]], dtype=torch.int32, device="npu")
output = restore_mqa_indices(ids, blocks, 8, impl="auto")
assert output.data_ptr() == ids.data_ptr()
assert ids.tolist() == [[16, 42, 74, -1]]
```
