# fake_quant_compressed_kv / fake_quant_compressed_kv_pair

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

def fake_quant_compressed_kv(x, *, impl="auto"): ...
def fake_quant_compressed_kv_pair(k, v, *, impl="auto"): ...
```

## Description

Apply FP4 fake quantization to Qwen4 compressed KV. Partition the last dimension into groups of 16 consecutive elements, independently for K and V. For each group compute

```text
s = E4M3FN_RNE(clamp(max(abs(x)) * (1/6), 2^-9, 448))
y = s * E2M1_RNE(clamp(x / s, -6, 6))
```

Both conversions round to nearest with ties to even. Zero groups remain zero. Outputs retain the input dtype and shape. No packed FP4 cache is produced.

## Parameters and return values

| Parameter | Type | Default | Constraints |
| --- | --- | --- | --- |
| `x`, `k`, `v` | Tensor | Required | NPU, shape `[..., D]` with D a positive multiple of 16. Finite FP16, BF16 or FP32 values. Strided views are accepted. K and V may differ in shape but must share device and dtype. |
| `impl` | str | `"auto"` | `auto`, `triton`, `torch_native` |

| Return value | Type | Description |
| --- | --- | --- |
| `out` | Tensor | Same shape, dtype and device as x. |
| `(ko, vo)` | tuple[Tensor, Tensor] | Each output matches its input in shape, dtype and device. |

## triton backend

Emulate E4M3FN rounding in FP32, compare against scaled E2M1 midpoints and dequantize. Nonempty contiguous K and V share one kernel launch. Noncontiguous inputs are copied to contiguous buffers first.

## torch_native backend

On arch35, PyTorch casts each scale to E4M3FN and back to FP32. On arch22, it emulates E4M3FN rounding in FP32. Use device-local PyTorch operations and round by the E2M1 interval spacing. K and V are processed separately.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

k = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
out = fake_quant_compressed_kv(k, impl="torch_native")
ko, vo = fake_quant_compressed_kv_pair(k, v, impl="triton")
```
