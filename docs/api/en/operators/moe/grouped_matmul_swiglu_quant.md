# Grouped matmul, SwiGLU and quantization

## Hardware support

| Implementation | Ascend A2/A3 |
| --- | --- |
| `ascendc` | Supported with the native CANN 9.2 operator |
| `torch_native` | Supported as an eager reference |

## Signature

```python
from sgl_kernel_npu.operators.moe import grouped_matmul_swiglu_quant

grouped_matmul_swiglu_quant(
    x, weight, weight_scale, x_scale, group_list, swiglu_limit=0.0,
    *, weight_assist_matrix=None, impl="auto",
)
```

## Computation

Let row `r` belong to expert `e`, and let `j` index the `N` output channels
before SwiGLU. With activation scale `sx[r]` and unpacked integer weight `W`:

- W8A8: `z[r,j] = sx[r] * weight_scale[e,j] * sum_k(x[r,k] * W[e,k,j])`.
- W4A8: `W_deq[e,k,j] = W[e,k,j] * scale[e,group(k),j]` and
  `z[r,j] = sx[r] * (sum_k((x[r,k] - 8) * W_deq[e,k,j]) + B[e,j])`.
  To cancel the activation shift, set `B[e,j] = 8 * sum_k(W_deq[e,k,j])`.

Split `z` into `gate` and `up` along the channel dimension. A positive limit
sets `gate = min(gate, limit)` and `up = clamp(up, -limit, limit)`. Then
`v = silu(gate) * up` and `y_scale[r] = max_j(abs(v[r,j])) / 127`.
Quantization divides by the row scale, rounds and saturates to INT8.

## Parameters

All tensors must be on the same NPU. `R` is the allocated row count, `E` is
the weight expert count, and `N` is the unpacked width before SwiGLU.

| Name | Dtype and shape | Default | Contract |
| --- | --- | --- | --- |
| `x` | INT8 `[R,K]` | Required | ND activations |
| `weight` | W8A8 INT8 `[E,K,N]` or W4A8 packed INT32 `[E,K,N/8]` | Required | Fractal NZ. The native entry requires `0 < N <= 10240` and a multiple of 32 for W8A8 or 64 for W4A8. |
| `weight_scale` | W8A8 FP32, FP16 or BF16 `[E,N]`. W4A8 INT64 `[E,N]` or `[E,K_groups,N]`. | Required | W4A8 uses an unsigned 64-bit field per scale. Encode the FP32 bit pattern in the low 32 bits and set the upper bits to zero. Groups partition `K` into equal contiguous slices. |
| `x_scale` | FP32 `[R]` | Required | Activation dequantization scale |
| `group_list` | INT64 `[G]` | Required | Nondecreasing cumulative row ends on device. `G <= E` and the last end is at most `R`. Repeated ends represent empty experts. |
| `swiglu_limit` | Float | `0.0` | A positive value enables clipping. Zero disables clipping. |
| `weight_assist_matrix` | FP32 `[E,N]` | `None` | Compensation `B` is required for W4A8. Omit it for W8A8. |
| `impl` | String | `"auto"` | `auto` selects `ascendc`. `torch_native` explicitly selects the reference. |

## Return values

| Name | Dtype and shape | Contract |
| --- | --- | --- |
| `y` | INT8 `[R,N/2]` | Quantized SwiGLU output |
| `y_scale` | FP32 `[R]` | Per-row dequantization scale |

Only rows before the final cumulative end are valid. An empty list defines
zero valid rows. The remaining output rows have unspecified contents.

## Ascend C

The native path supports NPU graph capture and replay with changed inputs.
Its vector conversion uses FP32-to-FP16 and FP16-to-INT8 casts with
`CAST_RINT`. To prepare weights with `torch_npu`, enable internal formats
before casting to Fractal NZ (format 29). For W4A8, pack consecutive signed
INT4 values into the low and high nibbles of an INT8 tensor, cast to NZ, then
view the result as INT32.

## Torch native

The eager reference reads the expert ends on the host. It uses
`floor(v / max(y_scale, 1e-30) + 0.5)` before saturation. Integer codes can
differ near rounding boundaries. Compare dequantized values on valid rows.

## Example

Run the [shared example](../../../examples/grouped_matmul_swiglu_quant.py)
from the repository root with the native operator installed.

```bash
python docs/api/examples/grouped_matmul_swiglu_quant.py --quant w4a8 --impl ascendc
```
