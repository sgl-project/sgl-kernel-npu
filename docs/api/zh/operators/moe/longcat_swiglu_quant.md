# longcat_swiglu_quant

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## 接口

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.moe import longcat_swiglu_quant

def longcat_swiglu_quant(gate_up, *, impl='auto'): ...
```

输入为连续 BF16 [16,40960]，每行包含 10 组门控和升维投影。SwiGLU 结果先舍入至 BF16，再按每 128 个元素一组做 E4M3 量化。输出按专家排列的 E4M3 [160,2048] 和 FP32 缩放因子 [160,16]。全零块的数据和缩放因子均为零。
