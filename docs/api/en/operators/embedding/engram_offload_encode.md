# engram_offload_encode

## Hardware support

| Implementation | arch22 | arch35 (Ascend 950) |
| --- | --- | --- |
| `triton` | Unsupported | Registered, device validation pending |
| `torch_native` | Unsupported | Registered, device validation pending |

## Function signature

The default `impl="auto"` selects `triton`. There is no automatic fallback to `torch_native`.

```python
from sgl_kernel_npu.operators.embedding import engram_offload_encode

def engram_offload_encode(
    ids, owners, out, count_ptr, *, table_rows, rows_per_slot, block_off, impl="auto"
):
    ...
```

## Operation

Encode a layer's Engram IDs before gathering host table entries. For a nonnegative ID `i`, let `q, r = divmod(i, table_rows)`. Use `rank = q` for identity mapping or `rank = owners[q]` for an explicit mapping. Write `rank * rows_per_slot + block_off + r` in row-major order.

Negative IDs and chunks outside an explicit owner map produce entry zero. With `owners=None` the caller must ensure every nonnegative chunk is a valid rank. The caller supplies valid ranks and results that fit in int64.

## Parameters and return value

Keep all tensors on the same NPU. Output buffers must be disjoint from inputs and from each other. `T=0` is allowed.

| Parameter | Type and shape | Default | Description and constraints |
| --- | --- | --- | --- |
| `ids` | int64 `[T, C]` | Required | Logical IDs. Strided layer slices are allowed. `T*C` must fit in int32. |
| `owners` | int64 `[N]` or `None` | Required | Contiguous nonempty chunk-to-rank map. Pass `None` for identity. |
| `out` | int64 `[capacity]` | Required | Contiguous destination with `capacity >= T*C`. |
| `count_ptr` | int32 `[1]` | Required | Receives `T*C`, including invalid IDs. |
| `table_rows` | `int` | Required | Positive number of rows per chunk. |
| `rows_per_slot` | `int` | Required | Number of entries per rank, at least `table_rows`. |
| `block_off` | `int` | Required | Entry offset in the slot. `0 <= block_off <= rows_per_slot - table_rows`. |
| `impl` | `str` | `"auto"` | Keyword only. Choose `"auto"`, `"triton"` or `"torch_native"`. |

| Return value | Type | Description |
| --- | --- | --- |
| `None` | `NoneType` | Updates `out[:T*C]` and `count_ptr` in place. Preserves the unused tail. |

## triton backend

Reads both strides of `ids` and fuses owner lookup, entry writes and the count update. With no IDs, only the count is reset to zero.

## torch_native backend

Flattens the IDs and computes quotient, remainder and masked owner lookup with PyTorch. Use this backend for comparison.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.embedding import engram_offload_encode

ids = torch.tensor([[0, 4, -1, 8]], dtype=torch.int64, device="npu")
owners = torch.tensor([2, 0], dtype=torch.int64, device="npu")
out = torch.full((5,), -1, dtype=torch.int64, device="npu")
count = torch.zeros(1, dtype=torch.int32, device="npu")
engram_offload_encode(
    ids, owners, out, count, table_rows=4, rows_per_slot=16, block_off=3, impl="auto"
)
assert out.tolist() == [35, 3, 0, 0, -1]
assert count.item() == 4
```
