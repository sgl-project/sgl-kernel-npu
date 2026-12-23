# longcat_swiglu_quant

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.moe import longcat_swiglu_quant

def longcat_swiglu_quant(gate_up, *, impl='auto'): ...
```

Read contiguous BF16 [16,40960] as 10 gate/up pairs per token. Round SwiGLU to BF16 before the per-128 E4M3 conversion. Return expert-major E4M3 [160,2048] and FP32 scales [160,16]. An all-zero block has zero scale and zero data.
