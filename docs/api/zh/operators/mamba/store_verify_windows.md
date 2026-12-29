# store_verify_windows

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

`auto` 默认选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import store_verify_windows


def store_verify_windows(
    source, valid, cache, width, destinations, *, skip_slot_zero=False, impl="auto"
): ...
```

## 功能描述

将 PLE 短卷积在推测解码验证阶段的四个历史窗口写入中间缓存。
对每一行，从第 0 步开始，将 `source[row, :, s+1:s+10]` 写入目标缓存槽位的第 `s` 步。
无效步写零，其他槽位和后续步保持原值。最终状态由后续的接受逻辑更新。

## 参数与返回值

所有张量须位于同一张 NPU 上。算子原地更新 `cache`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `source` | Tensor | 必填 | 连续 BF16 张量 `[R, C, 13]`，C 为 128 的正整数倍。 |
| `valid` | Tensor | 必填 | 连续布尔掩码，形状为 `[R, 4]` 或按行展平的 `[4 * R]`。下标 `4 * row + s` 对应第 `row` 行的第 `s` 步。 |
| `cache` | Tensor | 必填 | BF16 或 FP32 张量 `[slots, steps, C, 9]`，至少有四步，最后两维连续。不同槽位或步骤的窗口不得重叠，允许填充。 |
| `width` | int | 必填 | 固定为 4。 |
| `destinations` | Tensor or None | 必填 | 传入 `None` 时写入前 R 个槽位。也可使用连续的 int32 或 int64 张量 `[R]`，槽位索引须互不重复且不越界。 |
| `skip_slot_zero` | bool | `False` | 开启后，索引写入会跳过所有指向槽位 0 的行，即使步骤有效也不写入。此时索引 0 可重复。直接写入仍使用槽位 0。 |
| `impl` | str | `"auto"` | 可选 `auto`、`triton` 或 `torch_native`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `None` | NoneType | 从 `cache` 读取更新后的窗口。 |

## triton 后端

单个核函数提取四个重叠窗口，处理无效步，并按 `cache` 的槽位和步长维度对应的 stride 写入。

## torch_native 后端

PyTorch 参考实现使用 `unfold` 和 `where` 生成窗口，再直接复制或按索引赋值。开启 `skip_slot_zero` 后，索引写入前会过滤显式索引 0。

## 示例

```python
import torch
from sgl_kernel_npu.operators.mamba import store_verify_windows

source = torch.randn(1, 10240, 13, device="npu", dtype=torch.bfloat16)
valid = torch.tensor([[True, True, True, False]], device="npu")
cache = torch.empty(1, 4, 10240, 9, device="npu", dtype=torch.float32)
store_verify_windows(source, valid, cache, 4, None, impl="auto")
```
