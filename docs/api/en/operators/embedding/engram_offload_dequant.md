# engram_offload_dequant

On Ascend 950 (ARCH35), `impl="auto"` selects `triton`. Use `impl="torch_native"` for comparison. Keep tensors on one NPU and use separate output buffers.

```python
from sgl_kernel_npu.operators.embedding import engram_offload_dequant

engram_offload_dequant(staging, scale, ids, out, num_embed=scale.shape[0])
```

Decode gathered E4M3FN bytes in lookup order. IDs select scale rows only.
Each group of 32 values shares a byte exponent e. Multiply in FP32 by
2^(e−127) and round to BF16. Use finite codes and exponents 0 through 254.
IDs outside [0, num_embed) produce zero rows.

| Argument | Contract |
| --- | --- |
| staging | Contiguous uint8 [T×C×D] gathered codes |
| scale | Contiguous uint8 [num_embed, D/32] E8M0 bytes |
| ids | Strided int64 [T, C] |
| out | Contiguous BF16 [T, C, D], power-of-two D ≥ 32 |
| num_embed | Positive number of scale rows |

Returns `None`. Writes directly into `out`. The reference decodes on CPU
and copies the result back to the NPU.
