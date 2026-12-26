# ssd_bmm_chunk_fwd

Compute the chunk-local pairwise products used by the Mamba2 SSD scan.

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

def ssd_bmm_chunk_fwd(
    a, b, chunk_size, seq_idx=None, causal=False, output_dtype=None, *, impl="auto",
): ...
```

`auto` selects Triton.

## Description

For each chunk and group, compute `a @ b.T` with FP32 accumulation. Tail padding and pairs with different request IDs produce zero in the computed region. With `causal=True`, the diagonal and lower triangle are defined. Tiles wholly above the diagonal may be skipped.

## Parameters and return value

Tensors reside on the same NPU. Ordinary strided views are supported with the layout handling described below.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `a`, `b` | floating Tensor | required | Matching `[B, L, F]` or `[B, L, G, F]`. Dot operands use BF16 if either input is BF16, otherwise FP16 if either is FP16, otherwise FP32. |
| `chunk_size` | int | required | Positive chunk length `K` |
| `seq_idx` | integer Tensor | `None` | `[B, L]` request ID per token; uint8/16/32/64 or int8/16/32/64, on the same device as `a` |
| `causal` | bool | `False` | Fifth positional argument. Allows skipping tiles wholly above the diagonal. |
| `output_dtype` | torch.dtype | `None` | Defaults to `a.dtype`. This is the sixth positional argument, after `causal`. |
| `impl` | str | `auto` | `auto`, `triton`, or `torch_native` |


| Return | Shape and type | Description |
| --- | --- | --- |
| `out` | `[B, C, K, K]` or `[B, C, G, K, K]` | Chunk-local products in the requested dtype |

## triton backend

Copies input layouts with neither a unit-stride feature dimension nor a unit-stride sequence dimension before running the tiled dot. With `causal=True`, only the lower triangle including the diagonal is guaranteed to be defined; tiles wholly above the diagonal may be skipped.

## torch_native backend

Computes the full dense block with PyTorch; all entries are defined even when `causal=True`.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

a = torch.ones(1, 129, 2, 128, device="npu", dtype=torch.bfloat16)
b = torch.ones_like(a)
cb = ssd_bmm_chunk_fwd(a, b, 128, output_dtype=torch.float32, causal=True, impl="triton")
```
