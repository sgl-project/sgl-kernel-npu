# fused_index_qw

For DeepSeek-V4.1 on Ascend 950 (arch35). The `auto` and `tilelang` backends
require TileLang-Ascend. Use `torch_native` only for comparison outside a graph.
This CPU reference transfers results back to the input NPU.

```python
from sgl_kernel_npu.operators.indexer import fused_index_qw

packed, scales, weights = fused_index_qw(
    q, cos, sin, w, weight_scale, native_weights=False, impl="auto"
)
```

| Argument | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `q` | BF16 | [T,32,128] | Projected queries with strides [R,128,1], R ≥ 4096 |
| `cos`, `sin` | BF16 | [T,64] | Interleaved RoPE rows, each angle repeated twice |
| `w` | BF16 | [T,32] | Projected head weights before scaling |
| `weight_scale` | float | scalar | Finite multiplier for all heads |
| `native_weights` | bool | scalar | Select BF16 weights instead of the default FP32 |

All tensors are on one NPU. Only `q` can be noncontiguous. T may be zero.
Inputs are unchanged. Use finite data in the normal MXFP4 activation range.

Rotate the last 64 features in pairs with FP32 accumulation. Round to BF16
before quantizing all 128 features in groups of 32. Each group uses an E8M0 byte
`max(0, exponent_bits(max(abs(group))) - 2)`. Normalize by the corresponding
power of two, round to nearest even E2M1, and saturate at ±6 without a zero point.
The first value occupies the low nibble. Returns UINT8 packed queries [T,32,64],
UINT8 scales [T,32,2,2] and weights [T,32]. Round the scaled weights to BF16
before the optional FP32 cast.
