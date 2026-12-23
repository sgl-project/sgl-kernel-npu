# stage_draft_inputs

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.speculative import stage_draft_inputs

def stage_draft_inputs(sources, destinations, counts, *, impl='auto'): ...
```

Refresh six exact-size Top-1 graph inputs in one launch. Pass lengths, flattened write slots, positions, request IDs, probabilities and token IDs in that order. Each input is [B] or [B,1] except for the flat slot vector. Sources may be strided. Contiguous destinations must have sufficient space. Pass an empty tuple or two contiguous count buffers to fill with B. Limit each field to 4096 elements on one device. Buffers must not overlap. Writes in place and returns None.
