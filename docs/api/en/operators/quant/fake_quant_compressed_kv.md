# fake_quant_compressed_kv / fake_quant_compressed_kv_pair

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

def fake_quant_compressed_kv(x, *, impl="auto"):
    ...

def fake_quant_compressed_kv_pair(k, v, *, impl="auto"):
    ...
```

`auto` dispatches to `triton`. `torch_native` is an independent PyTorch reference used for accuracy comparison.

## Description

Applies per-16 E4M3FN-scaled FP4 E2M1 round-trip fake quantization to compressed QSA KV tensors with IEEE round-to-nearest-even rounding:

1. Reshapes the trailing dimension into groups of 16 elements and computes `scale = clamp(amax / 6.0, 2**-9, 448.0)` rounded to `float8_e4m3fn`.
2. Quantizes `clamp(x / scale, -6.0, 6.0)` onto the FP4 E2M1 grid with round-to-nearest-even and rescales back to the input dtype (`bfloat16` or `float16`).
3. `fake_quant_compressed_kv_pair(k, v)` fuses both K and V round-trips into a single Triton AIV launch when `k` and `v` are 2D tensors sharing row count and dtype.

## Arguments

- `x` (`torch.Tensor`): Input tensor (`bfloat16` or `float16`), last dimension divisible by `16`.
- `k`, `v` (`torch.Tensor`): 2D input tensors (`[N, Dk]`, `[N, Dv]`) with matching dtype (`bfloat16` or `float16`) and trailing dimensions divisible by `16`.
- `impl` (`str`, default `"auto"`): Backend implementation (`"auto"`, `"triton"`, or `"torch_native"`).

## Returns

- `fake_quant_compressed_kv`: Tensor with the same shape and dtype as `x`.
- `fake_quant_compressed_kv_pair`: Tuple `(k_out, v_out)` with the same shapes and dtypes as `(k, v)`.
