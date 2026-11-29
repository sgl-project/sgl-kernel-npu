# markov_greedy_add_argmax_triton

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |
| `tilelang` | Not implemented | Not implemented |
| `ascendc` | Not implemented | Not implemented |

The default `impl="auto"` selects the same implementation as `"triton"`.

## Signature

```python
from sgl_kernel_npu.operators.sample import markov_greedy_add_argmax_triton

def markov_greedy_add_argmax_triton(*, base_logits, bias, impl="auto", **kwargs):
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
