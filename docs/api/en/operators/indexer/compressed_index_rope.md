# compressed_index_rope

On Ascend 950 (arch35), gather the same RoPE rows for compressed KV and Index-K.
The default implementation is Triton. Use `impl="torch_native"` for comparison.

```python
from sgl_kernel_npu.operators.indexer import compressed_index_rope

kv, cos, sin, index_slots = compressed_index_rope(
    latent, positions, slots, cos_table, sin_table, impl="auto"
)
```

All inputs are contiguous tensors on one NPU. Inputs are unchanged.

| Argument | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `latent` | BF16 | [T,D] | Normalized compressed rows, 64 ≤ D ≤ 1024 |
| `positions` | INT32 or INT64 | [T] | RoPE row indices |
| `slots` | INT32 or INT64 | [T] | Index-K destinations, including -1 padding |
| `cos_table`, `sin_table` | FP32 | [P,64] | Interleaved coefficients, P > 0 |

The output KV has the input shape and dtype. The leading D−64 channels pass through unchanged.
Interleaved RoPE on the last 64 channels rounds the coefficients to BF16, computes in FP32 and stores BF16.
Index-K receives the original FP32 cosine and sine rows [T,64] and INT64 slots [T].
Positions outside [0,P) select row zero and set the returned slot to -1.
A -1 input slot alone preserves the requested RoPE row. T may be zero.
