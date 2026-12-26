# fake_quant_compressed_kv

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.quant import fake_quant_compressed_kv

def fake_quant_compressed_kv(k, v=None, *, impl="auto"): ...
```

## Description

Apply FP4 fake quantization to Qwen4 compressed KV. Partition the last dimension into groups of 16 consecutive elements, independently for K and V. For each group `x`, compute

```text
s = E4M3FN_RNE(clamp(max(abs(x)) * (1/6), 2^-9, 448))
y = s * E2M1_RNE(clamp(x / s, -6, 6))
```

Both conversions round to nearest with ties to even. Zero groups remain zero. Outputs retain the input dtype and shape. No packed FP4 cache is produced.

## Parameters and return values

| Parameter | Type | Default | Constraints |
| --- | --- | --- | --- |
| `k` | Tensor | Required | Single input or keys. Finite FP16, BF16 or FP32 NPU tensor of shape `[..., D]` with D a positive multiple of 16. Strided views are accepted. |
| `v` | Tensor or None | `None` | Optional values with the same constraints, dtype and device as `k`. The shape may differ. |
| `impl` | str | `"auto"` | `auto`, `triton`, `torch_native` |

| Return value | Type | Description |
| --- | --- | --- |
| `out` | Tensor | When `v` is `None`, the output matches `k` in shape, dtype and device. |
| `(ko, vo)` | tuple[Tensor, Tensor] | When `v` is provided, each output matches its input in shape, dtype and device. |

## triton backend

Emulate E4M3FN rounding in FP32, compare against scaled E2M1 midpoints and dequantize. Nonempty contiguous K and V share one kernel launch. Noncontiguous inputs are copied to contiguous buffers first.

## torch_native backend

On arch35, PyTorch casts each scale to E4M3FN and back to FP32. On arch22, it emulates E4M3FN rounding in FP32. Use device-local PyTorch operations and round by the E2M1 interval spacing. K and V are processed separately.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.quant import fake_quant_compressed_kv

k = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
out = fake_quant_compressed_kv(k, impl="torch_native")
ko, vo = fake_quant_compressed_kv(k, v, impl="triton")
```
