# fake_quant_compressed_kv / fake_quant_compressed_kv_pair

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` → `triton`.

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

## Description

Applies per-16 E4M3FN-scaled FP4 E2M1 round-trip fake quantization to compressed QSA KV tensors with exact IEEE round-to-nearest-even rounding:

1. Groups the trailing dimension into blocks of 16 elements and computes `scale = clamp(amax / 6.0, 2**-9, 448.0)` rounded to `float8_e4m3fn`.
2. Quantizes `clamp(x / scale, -6.0, 6.0)` onto the FP4 E2M1 grid with round-to-nearest-even and rescales back to the input dtype (`bfloat16`, `float16`, or `float32`).
3. `fake_quant_compressed_kv_pair(k, v)` fuses both K and V round-trips into a single Triton AIV kernel launch when `k` and `v` share device and dtype.

Inputs are not modified; empty tensors return empty outputs of the same shape and dtype.

## Parameters and return value

### fake_quant_compressed_kv

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `x` | Tensor | `[..., D]`, BF16/FP16/FP32 | required | NPU; `ndim >= 1` and `D % 16 == 0`; non-contiguous inputs are copied before launch. |
| `impl` | str | — | `"auto"` | Keyword-only: `auto`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | Same as `x` | Same as `x` | Input NPU; contiguous, newly allocated. |

### fake_quant_compressed_kv_pair

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `k` | Tensor | `[..., Dk]`, BF16/FP16/FP32 | required | NPU; `ndim >= 1` and `Dk % 16 == 0`; non-contiguous inputs are copied before launch. |
| `v` | Tensor | `[..., Dv]`, same dtype as `k` | required | Same NPU and dtype as `k`; `ndim >= 1` and `Dv % 16 == 0`; non-contiguous inputs are copied before launch. |
| `impl` | str | — | `"auto"` | Keyword-only: `auto`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `(k_out, v_out)` | tuple[Tensor, Tensor] | Same as `(k, v)` | Same as `(k, v)` | Input NPU; contiguous, newly allocated. |

## triton

Default implementation. Validates tensor device, dtype, rank, and divisibility by 16 before launch. Computes bit-exact IEEE round-to-nearest-even E4M3FN scales and FP4 E2M1 quantization in a single vector-core-bounded AIV kernel launch (including paired K+V fusion). Supports ACL Graph capture and replay without host synchronization.

## torch_native

Independent PyTorch reference implementation for accuracy comparison outside graph capture (rounds `float8_e4m3fn` scales on CPU for arch22 compatibility and returns tensors on the input device). Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

k = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
v = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
k_single = fake_quant_compressed_kv(k, impl="auto")
k_out, v_out = fake_quant_compressed_kv_pair(k, v, impl="auto")
```
