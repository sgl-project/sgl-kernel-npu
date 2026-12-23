# longcat_inverse

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.moe import longcat_inverse

def longcat_inverse(ids, *, impl='auto'): ...
```

Map contiguous int32 or int64 route IDs [16,12] to a flat int32 inverse permutation [192]. Expert e in [0,10) for token t maps to row 16 × e + t. Other IDs map to zero row 160. Only use this layout for all-expert routing with 10 compute and 2 identity experts. The caller handles identity contributions separately.
