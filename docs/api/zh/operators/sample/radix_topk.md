# radix_topk

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepselect` | 不支持 | 支持 |
| `torch_native` | 未验证 | 支持 |

## 接口签名

```python
from sgl_kernel_npu.operators.sample import radix_topk

def radix_topk(
    scores: torch.Tensor,
    k: int,
    *,
    sorted: bool = True,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## 接口说明

按行选取 `scores` 中最大的 `k` 个值及其对应的 `int64` 列索引（`sorted=True` 时按降序排列）。

在 NPU `arch35` 上，`impl="auto"` 会在首次调用时懒加载独立安装的 `deep_select` 包（要求稳定版本 `>= 1.1.0`，拒绝 `rc`/`dev` 预发布版本），对满足条件的二维 `float32` 分数矩阵（如大词表贪心投机采样 logprobs）走 DeepSelect 基数选择加速；当 `deep_select` 不可用或输入不满足约束时，自动回退到 `torch_native`（`torch.topk`）。

当存在并列值（tie）时，`deepselect` 返回的索引顺序可能与 `torch.topk` 不同，但数值逐比特一致。对于包含 `NaN` 的行（例如包含 `+inf` 或全 `-inf` 的行经过 `log_softmax` 后整行变为 `NaN`），`deepselect` 以 `abort_when_nan_found=False` 执行并在原地对输出索引执行 `clamp_(max=V - 1)`，在零 host 同步的前提下避免返回越界哨兵值。

## 参数与返回值

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, V]`（`deepselect`） | `float32`（`deepselect`） | 必填 | NPU 上的按行分数矩阵。`deepselect` 要求非空二维 `float32`，`V < 2**21`，且 `V * 4 % input_alignment == 0`。非连续或基址/步长未对齐的输入会自动转为 `.contiguous()`。 |
| `k` | `int` | — | — | 必填 | 每行选取的元素数量，需满足 `k >= 0`；`deepselect` 要求 `0 < k <= min(4096, V)`。 |
| `sorted` | `bool` | — | — | `True` | 仅关键字参数。控制每行输出是否按降序排列。 |
| `impl` | `str` | — | — | `"auto"` | 仅关键字参数。`"auto"` 在 `arch35` 上优先走 `"deepselect"` 并在不满足条件时自动回退 `"torch_native"`；`"deepselect"` 严格校验所有约束；`"torch_native"` 直接调用 `torch.topk`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `values` | `torch.Tensor` | `[..., k]` | 与 `scores` 相同 | 每行选出的前 `k` 大数值。 |
| `indices` | `torch.Tensor` | `[..., k]` | `int64` | 对应列索引，范围在 `[0, V - 1]` 内。 |

## deepselect 后端

首次调用时懒加载 `deep_select`（`>= 1.1.0` 稳定版），不引入强制安装依赖。调用 `deep_select.topk(..., sorted=sorted, indices_type=torch.int64, abort_when_nan_found=False)` 后执行原地 `indices.clamp_(max=vocab_size - 1)`。

## torch_native 后端

直接调用 `torch.topk(scores, k, dim=-1, sorted=sorted)`。

## 使用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.sample import radix_topk

scores = torch.randn(32, 129280, device="npu", dtype=torch.float32)
values, indices = radix_topk(scores, 5, sorted=True, impl="auto")
assert values.shape == (32, 5)
assert indices.dtype == torch.int64
```
