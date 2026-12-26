# stage_draft_inputs

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## 接口

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.speculative import stage_draft_inputs

def stage_draft_inputs(sources, destinations, counts, *, impl='auto'): ...
```

一次提交刷新 Top-1 草稿图的六个字段。源和目标依次为长度、展平的写入槽位、位置、请求编号、概率和 token 编号。除槽位外各输入形状为 [B] 或 [B,1]。源可有行跨度，目标需连续且空间充足。counts 传空元组或两个连续计数缓冲区，后者会写入 B。每个字段最多 4096 个元素，所有缓冲区在同一设备且互不重叠。原地写入并返回 None。
