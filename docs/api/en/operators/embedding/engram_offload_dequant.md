# engram_offload_dequant

## Hardware support

| Implementation | arch22 | arch35 (Ascend 950) |
| --- | --- | --- |
| `triton` | Unsupported | Registered, device validation pending |
| `torch_native` | Unsupported | Registered, device validation pending |

## Function signature

The default `impl="auto"` selects `triton`. There is no automatic fallback to `torch_native`.

```python
from sgl_kernel_npu.operators.embedding import engram_offload_dequant

def engram_offload_dequant(staging, scale, ids, out, *, num_embed, impl="auto"):
    ...
```

## Operation

Decode gathered Engram rows in lookup order. For `j = t*C + c`, column `d` uses the E4M3FN value `x` at `staging[j*D + d]`. The ID selects only the scale row. If `i = ids[t, c]` is outside `[0, num_embed)`, the whole output row is zero.

Each group of 32 columns shares one E8M0 byte `e = scale[i, d // 32]`. Compute `x * 2**(e - 127)` in FP32 and round to BF16. Exponent 0 represents `2**-127`. There is no zero point or extra clipping. Use finite codes and exponents from 0 through 254.

## Parameters and return value

Keep all tensors on the same NPU. Output buffers must be disjoint from inputs and from each other. `T=0` is allowed.

| Parameter | Type and shape | Default | Description and constraints |
| --- | --- | --- | --- |
| `staging` | uint8 `[T*C*D]` | Required | Contiguous gathered E4M3FN bytes, without scales. |
| `scale` | uint8 `[num_embed, D/32]` | Required | Contiguous E8M0 bytes in logical ID order. |
| `ids` | int64 `[T, C]` | Required | Scale row IDs. Strided layer slices are allowed. |
| `out` | bfloat16 `[T, C, D]` | Required | Contiguous destination. `D` must be a power of two of at least 32. |
| `num_embed` | `int` | Required | Required keyword. Positive number of scale rows. |
| `impl` | `str` | `"auto"` | Keyword only. Choose `"auto"`, `"triton"` or `"torch_native"`. |

| Return value | Type | Description |
| --- | --- | --- |
| `None` | `NoneType` | Writes `out` in place. No writes for empty IDs. |

## triton backend

Processes at most 512 columns per program. Wider rows use multiple tiles aligned to 32-column scale groups. The tests include widths from 32 to 2048. For exponent zero, halving the code value before multiplying by `2**-126` avoids a subnormal scale operand.

## torch_native backend

Selects the required scale rows on the input device, decodes the bytes on the CPU using PyTorch FP8 conversion and `exp2`, then copies BF16 results back to the NPU. Run the reference outside graph capture.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.embedding import engram_offload_dequant

ids = torch.tensor([[1, 0, -1]], dtype=torch.int64, device="npu")
staging = torch.full((3 * 32,), 0x38, dtype=torch.uint8, device="npu")
scale = torch.tensor([[127], [128]], dtype=torch.uint8, device="npu")
out = torch.empty((1, 3, 32), dtype=torch.bfloat16, device="npu")
engram_offload_dequant(staging, scale, ids, out, num_embed=2, impl="auto")
assert out[0, :, 0].tolist() == [2.0, 1.0, 0.0]
```
