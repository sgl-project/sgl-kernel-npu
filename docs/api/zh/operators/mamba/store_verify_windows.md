# store_verify_windows

将 PLE 短卷积在推测解码验证阶段的四个历史窗口写入中间缓存。
对每一行，从第 0 步开始，将 `source[row, :, s+1:s+10]` 写入目标缓存槽位的第 `s` 步。
无效步写零，其他槽位和后续步保持原值。最终状态由后续的接受逻辑更新。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.mamba import store_verify_windows

source = torch.randn(1, 10240, 13, device="npu", dtype=torch.bfloat16)
valid = torch.tensor([[True, True, True, False]], device="npu")
cache = torch.empty(1, 4, 10240, 9, device="npu", dtype=torch.float32)
store_verify_windows(source, valid, cache, 4, None, impl="auto")
```

## 参数

所有张量须位于同一张 NPU 上。算子原地更新 `cache`，返回 `None`。

| 参数 | 说明 |
| --- | --- |
| `source` | 连续 BF16 张量 `[R, C, 13]`，C 为 128 的正整数倍。 |
| `valid` | 连续布尔掩码，按行排列，共 `4 * R` 个元素。 |
| `cache` | BF16 或 FP32 张量 `[slots, steps, C, 9]`，至少有四步，最后两维连续。不同槽位或步骤的窗口不得重叠，允许填充。 |
| `width` | 固定为 4。 |
| `destinations` | 传入 `None` 时写入前 R 个槽位。也可使用连续的 int32 或 int64 张量 `[R]`，槽位索引须互不重复且不越界。 |
| `skip_slot_zero` | 仅限关键字传参，默认为 `False`。开启后，显式索引 0 可重复，槽位 0 保持原值，其余索引仍须互不重复。`destinations=None` 时无效。 |
| `impl` | 仅限关键字传参，默认为 `auto`。 |

## 后端

| 架构 | 默认实现（`auto`） | 参考实现 |
| --- | --- | --- |
| A3 (ARCH22) | `triton` | `torch_native` |
| A5 (ARCH35) | `triton` | `torch_native` |
