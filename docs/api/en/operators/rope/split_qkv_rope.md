# split_qkv_rope

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.rope import split_qkv_rope


def split_qkv_rope(projection, cos, sin, *, out, head_first=False, impl="auto"): ...
```

`auto` selects `triton`.

## Description

Split each row into Q, K, V or K, V. Rotate each Q/K head in FP32 as `(a*c - b*s, b*c + a*s)`, where a and b are the first and second halves. Copy V unchanged.

## Parameters

Use contiguous tensors on the same NPU. Dimensions must be positive and the input matrix must contain fewer than `2**31` elements. The output buffers must be disjoint from each other and from all inputs. Slicing the projection into output buffers can overwrite K or V before it is read.

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `projection` | BF16 Tensor `[T,P*H*D]` | P = 2 (KV) or 3 (QKV). H heads of size D ≥ 4. H*D must be a power of two ≤ 1024. |
| `cos, sin` | FP32 Tensor `[T,D/2]` or `[T,D]` | Same shape. Use the first D/2 columns of both tables. |
| `out` | tuple of P BF16 Tensors `[T,H,D]` or `[H,T,D]` | Preallocated buffers in projection order. |
| `head_first` | bool | Defaults to `False`. Set `True` to write contiguous `[H,T,D]` buffers, one sequence per head. Projection and rotary table layouts stay unchanged. |
| `impl` | str | Default `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `out` | tuple | The same buffers with rotated Q/K and original V. |

## triton

One launch splits projections, applies half-split RoPE and writes separate buffers.

## torch_native

Unbind the projection and concatenate the rotated halves.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.rope import split_qkv_rope

projection = torch.randn(32, 3072, device="npu", dtype=torch.bfloat16)
angle = torch.randn(32, 32, device="npu", dtype=torch.float32)
cos, sin = angle.cos(), angle.sin()
out = tuple(projection.new_empty(32, 16, 64) for _ in range(3))
q, k, v = split_qkv_rope(projection, cos, sin, out=out)

by_head = tuple(projection.new_empty(16, 32, 64) for _ in range(3))
split_qkv_rope(projection, cos, sin, out=by_head, head_first=True)
for actual, token_first in zip(by_head, (q, k, v)):
    torch.testing.assert_close(actual, token_first.transpose(0, 1), atol=0, rtol=0)
```
