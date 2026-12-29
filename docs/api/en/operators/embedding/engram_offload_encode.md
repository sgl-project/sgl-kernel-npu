# engram_offload_encode

On Ascend 950 (ARCH35), `impl="auto"` selects `triton`. Use `impl="torch_native"` for comparison. Keep tensors on one NPU and use separate output buffers.

```python
from sgl_kernel_npu.operators.embedding import engram_offload_encode

engram_offload_encode(
    ids, owners, out, count_ptr, table_rows=1009, rows_per_slot=9000, block_off=123
)
```

Encode logical IDs before an Engram host-table gather. For each ID, divide by
`table_rows` to obtain the chunk and remainder. The entry is
`rank * rows_per_slot + block_off + remainder`. Use the chunk as the rank
unless `owners` supplies a mapping. Negative IDs or missing owner indices map
to entry zero. The caller supplies valid ranks and offsets that fit int64.

| Argument | Contract |
| --- | --- |
| ids | int64 [T, C], including strided layer slices |
| owners | Contiguous int64 rank vector or `None` for identity |
| out | Contiguous int64 [capacity], capacity ≥ T×C |
| count_ptr | int32 [1], receives T×C including zero |
| table_rows | Positive rows per chunk |
| rows_per_slot | Entries per rank, at least table_rows |
| block_off | Nonnegative entry offset with block_off + table_rows ≤ rows_per_slot |

Returns `None`. Writes the first T×C entries in row-major order and preserves
the unused tail. T×C must fit int32.
