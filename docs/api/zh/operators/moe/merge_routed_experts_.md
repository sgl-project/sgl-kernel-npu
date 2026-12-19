# merge_routed_experts_

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.moe import merge_routed_experts_

merge_routed_experts_(shared, routed, scale, *, impl="auto")
```

## 功能说明

将路由专家输出缩放后原地累加到共享专家输出。缩放系数、乘积和最终结果依次舍入到 BF16，并非 FP32 融合乘加。如果路由权重已包含缩放系数，请勿重复缩放。

## 参数与返回值

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `shared` | BF16 `[tokens, hidden]` | 连续可写矩阵，元素数小于 2^31。 |
| `routed` | BF16 `[tokens, hidden]` | 同设备连续矩阵，不与 `shared` 重叠。 |
| `scale` | float | BF16 范围内的有限主机标量，图回放期间固定。 |
| `impl` | str | `auto` 选择 `triton`，`torch_native` 为参考实现。 |

返回 `None`，仅修改 `shared`。仅支持推理，空输入不启动设备计算。

## triton 实现

两个输入各读取一次，在加法前将缩放后的路由结果舍入到 BF16，不分配临时输出。

## torch_native 实现

使用已舍入到 BF16 的系数进行乘法，再将 BF16 乘积原地相加。

## 示例

```python
import torch
from sgl_kernel_npu.operators.moe import merge_routed_experts_

shared = torch.ones((8, 4096), device="npu", dtype=torch.bfloat16)
routed = torch.full_like(shared, 2)
merge_routed_experts_(shared, routed, 2.5)
assert shared[0, 0].item() == 6
```
