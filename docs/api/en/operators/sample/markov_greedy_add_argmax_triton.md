# markov_greedy_add_argmax_triton

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

The default `impl="auto"` selects the same implementation as `"triton"`.

## Signature

```python
from sgl_kernel_npu.operators.sample import markov_greedy_add_argmax_triton

def markov_greedy_add_argmax_triton(*, base_logits, bias, impl="auto"):
    ...
```

## Description

Computes `(base_logits + bias).argmax(dim=-1)` with exact promoted dtype
rounding, without materializing the intermediate `[B, V]` sum tensor in HBM.
Useful when `bias` is produced by a quantized projection (e.g. online MXFP8).
Ties select the lowest vocabulary index, and the first NaN takes precedence
over finite values.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `base_logits` | `torch.Tensor` | `[B, V]`, FP32/FP16/BF16 | Required | Base logits; `V > 0` and unit column stride. |
| `bias` | `torch.Tensor` | `[B, V]`, FP32/FP16/BF16 | Required | Pre-projected Markov bias with matching shape and unit column stride. |
| `impl` | `str` | - | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape / dtype | Description |
| --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[B]`, `torch.int64` | Newly allocated vocabulary indices on the input device. `B` may be zero. |

## triton backend

Streams `[B, V]` rows through Triton-Ascend vector kernels without writing the
intermediate sum tensor to HBM. Small batches split each row across 4096-token
tiles followed by a combine pass to saturate vector cores; larger batches use a
persistent single-pass row-scan kernel with dynamic row count (zero per-batch
recompilation). Promoted FP16/BF16 rounding matches PyTorch semantics on both
Triton-Ascend 3.2 and 3.6.

## torch_native backend

Computes `torch.argmax(base_logits + bias, dim=-1)` directly in PyTorch as an
independent accuracy reference.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.sample import markov_greedy_add_argmax_triton

base_logits = torch.randn(16, 151936, dtype=torch.bfloat16, device="npu")
bias = torch.randn(16, 151936, dtype=torch.bfloat16, device="npu")
indices = markov_greedy_add_argmax_triton(base_logits=base_logits, bias=bias)
```
