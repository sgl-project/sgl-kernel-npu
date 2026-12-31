# fused_index_qw

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import fused_index_qw

def fused_index_qw(q, cos, sin, w, weight_scale, *, native_weights=False, impl="auto"):
    ...
```

## Description

Apply interleaved RoPE to the last 64 channels of Index-Q, round to BF16 and quantize all 128 channels in groups of 32. Scale each head weight and round it to BF16 before the optional FP32 cast. Inputs remain unchanged. T can be zero.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[T, 32, 128]` | `bfloat16` | Required | Finite activations in the MXFP4 range. The last two strides are 128 and 1. Row stride may exceed 4096. |
| `cos` | `torch.Tensor` | `[T, 64]` | `bfloat16` | Required | Repeat each cosine twice for interleaved pairs. |
| `sin` | `torch.Tensor` | `[T, 64]` | `bfloat16` | Required | Sine rows with the same pairing. |
| `w` | `torch.Tensor` | `[T, 32]` | `bfloat16` | Required | Unscaled head weights. |
| `weight_scale` | `float, int` | — | — | Required | Finite multiplicative factor. |
| `native_weights` | `bool` | — | — | `False` | Keyword-only. Set to `True` for BF16 DeepGEMM weights. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"tilelang"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `packed` | `torch.Tensor` | `[T, 32, 64]` | `uint8` | Two E2M1 values per byte, first value in the low nibble. |
| `scales` | `torch.Tensor` | `[T, 32, 2, 2]` | `uint8` | Four E8M0 exponents per head. |
| `weights` | `torch.Tensor` | `[T, 32]` | `float32, bfloat16` | Scaled weights. The default is FP32. |

## tilelang backend

Requires TileLang-Ascend with SimdVF. Rotation uses FP32 arithmetic. Quantization uses a power-of-two scale, nearest-even E2M1 rounding and saturation at ±6 without a zero point.

## torch_native backend

Computes the rotation and quantization on CPU and returns the results on the input NPU. Use outside graph capture.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import fused_index_qw

q = torch.randn(8, 32, 128, dtype=torch.bfloat16, device="npu")
w = torch.randn(8, 32, dtype=torch.bfloat16, device="npu")
angles = torch.randn(8, 32).repeat_interleave(2, -1)
cos, sin = angles.cos().bfloat16().npu(), angles.sin().bfloat16().npu()
packed, scales, weights = fused_index_qw(
    q, cos, sin, w, (128 * 32) ** -0.5, native_weights=True, impl="auto"
)
assert packed.shape == (8, 32, 64) and scales.shape == (8, 32, 2, 2)
assert weights.dtype == torch.bfloat16
```
