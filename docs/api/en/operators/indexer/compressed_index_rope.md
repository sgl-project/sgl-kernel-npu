# compressed_index_rope

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import compressed_index_rope

def compressed_index_rope(latent, positions, slots, cos_table, sin_table, *, impl="auto"):
    ...
```

## Description

Look up the cosine and sine rows once for compressed KV and Index-K. Rotate the last 64 channels in interleaved pairs and copy the leading D − 64 channels unchanged. The input stays intact, including when T is zero.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `latent` | `torch.Tensor` | `[T, D]` | `bfloat16` | Required | Compressed KV with `64 <= D <= 1024`. |
| `positions` | `torch.Tensor` | `[T]` | `int32, int64` | Required | Offsets outside `[0, P)` select row zero and set the output slot to -1. |
| `slots` | `torch.Tensor` | `[T]` | `int32, int64` | Required | Index-K write slots. A padding slot of -1 preserves the requested position. |
| `cos_table` | `torch.Tensor` | `[P, 64]` | `float32` | Required | Cosine table with P > 0. Repeat each coefficient twice. |
| `sin_table` | `torch.Tensor` | `[P, 64]` | `float32` | Required | Matching sine table. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"triton"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `kv` | `torch.Tensor` | `[T, D]` | `bfloat16` | Rotated compressed KV. |
| `cos` | `torch.Tensor` | `[T, 64]` | `float32` | Original cosine rows for Index-K. |
| `sin` | `torch.Tensor` | `[T, 64]` | `float32` | Original sine rows for Index-K. |
| `index_slots` | `torch.Tensor` | `[T]` | `int64` | Write slots after position validation. |

## triton backend

The fused kernel rounds the coefficients to BF16 for the KV rotation, computes in FP32 and stores BF16. Index-K retains the original FP32 coefficients.

## torch_native backend

Uses PyTorch table lookup and explicit pairwise rotation for comparison.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import compressed_index_rope

latent = torch.randn(3, 512, device="npu", dtype=torch.bfloat16)
positions = torch.tensor([2, 0, 5], device="npu", dtype=torch.int32)
slots = torch.tensor([7, -1, 9], device="npu", dtype=torch.int64)
angles = torch.randn(4, 32, dtype=torch.float32).repeat_interleave(2, -1)
kv, cos, sin, index_slots = compressed_index_rope(
    latent, positions, slots, angles.cos().npu(), angles.sin().npu(), impl="auto"
)
assert index_slots.tolist() == [7, -1, -1]
assert torch.equal(kv[:, :448], latent[:, :448])
```
