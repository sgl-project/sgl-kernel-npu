# longcat_restore_windows

```python
from sgl_kernel_npu.operators.indexer import longcat_restore_windows

positions = longcat_restore_windows(indices, scores, visible, impl="auto")
```

Ascend 950（arch35）上 `auto` 选择 `ascendc`，参考实现为 `torch_native`。
使用 `python3 setup.py --arch-version 3510 --ops longcat_restore_windows` 构建。

输入为同一设备上的连续张量。LightningIndexerV2 的索引（int32）和分数（float32）形状为
`[rows, 1, 1024]`，每行可见长度（int32）形状为 `[rows]`。有效候选不重复，分数有限，
无效索引用 -1。返回 `[rows, 2048]` 的 int32 逻辑位置。可见长度不超过 1040 时按顺序
输出全部位置。更长的行依次保留开头 16 个、最近 1024 个位置，再按分数降序选取至多
1008 个其余历史位置。同分次序可能变化，缺失位置补 -1。
