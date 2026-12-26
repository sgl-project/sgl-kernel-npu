# longcat_inverse

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## 接口

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.moe import longcat_inverse

def longcat_inverse(ids, *, impl='auto'): ...
```

将连续的 int32 或 int64 路由编号 [16,12] 转为 int32 逆映射 [192]。第 t 个 token 的计算专家 e 对应 16 × e + t 行，其他编号指向全零的第 160 行。仅适用于 10 个计算专家和 2 个恒等专家全部选中的情形。调用方单独计算恒等专家贡献。
