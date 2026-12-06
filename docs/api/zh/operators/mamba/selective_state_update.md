# selective_state_update

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import selective_state_update


def selective_state_update(
    state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False,
    state_batch_indices=None, pad_slot_id=-1, out=None, disable_state_update=False,
    intermediate_states_buffer=None, cache_steps=None, retrieve_parent_token=None,
    intermediate_state_indices=None, *, impl="auto",
): ...
```

## 功能说明

按 token 以 FP32 递推 `s = s × exp(A × dt) + x × dt × B`，再计算
`y = sum(s × C)`。提供 `D` 时加 `x × D`，提供 `z` 时乘 `SiLU(z)`。
递推前先应用可选的 `dt_bias` 和 softplus，输出与状态按目标缓冲区的 dtype 写回。

省略映射时使用持久池前 `Bsz` 行。padding 或越界的持久槽从零状态计算输出，对持久池和中间池跳过写入。无效中间槽跳过对应快照。一次调用内的有效可写槽应互不重叠。

## 参数与返回值

所有张量必须在同一设备。H 为 head 数，P 为 head 维度，N 为状态维度，G 为 B/C 的组数，G 必须整除 H。x、dt、z 和 out 的三维形式为 `[Bsz, H, P]`（T=1），二维形式为 `[Bsz, P]`（T=H=1）。B、C 对应的布局为 `[Bsz, G, N]` 和 `[Bsz, N]`。T > 1 时，即使只有一个 head 或 group，也须保留四个维度。Triton 支持常见的带 stride 布局及 A/dt/D/dt_bias 的零 stride 广播。

head 数、head 维度和状态维度必须为正数。只有一个 head 时，`state` 可以使用 `[slots, P, N]`，`A` 可以使用 `[P, N]`，`D` 和 `dt_bias` 可以使用 `[P]`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `state` | Tensor | 必填 | FP32 或 BF16 持久池 `[slots, H, P, N]`，可原地更新。 |
| `x`、`dt` | Tensor | 必填 | 浮点输入和步长 `[Bsz, T, H, P]`。 |
| `A` | Tensor | 必填 | FP32 衰减系数 `[H, P, N]`。 |
| `B`、`C` | Tensor | 必填 | 浮点系数 `[Bsz, T, G, N]`。连续的 `H/G` 个 head 共用一组。 |
| `D` | Tensor | `None` | 浮点跳连系数 `[H, P]`。 |
| `z` | Tensor | `None` | 浮点门控，形状同 `x`。 |
| `dt_bias` | Tensor | `None` | 浮点步长偏置 `[H, P]`。 |
| `dt_softplus` | bool | `False` | 对加偏置后的步长应用 softplus。 |
| `state_batch_indices` | Tensor | `None` | `int32` 或 `int64` 的持久槽映射 `[Bsz]`，支持非连续视图。 |
| `pad_slot_id` | int | `-1` | padding 槽标记。 |
| `out` | Tensor | `None` | 必须传入的预分配浮点输出，形状同 `x`。 |
| `disable_state_update` | bool | `False` | 保留持久状态，供 MTP verify 使用。 |
| `intermediate_states_buffer` | Tensor | `None` | 连续浮点快照池 `[slots, cache_steps, H, P, N]`。仅在有持久槽映射时写快照。 |
| `cache_steps` | int | `None` | 快照池步数。提供快照池时必填且至少为 `T`。 |
| `retrieve_parent_token` | Tensor | `None` | `int32` 或 `int64` 父步索引 `[Bsz, T]`，用于 `torch_native`。需要快照池和持久槽映射。根节点之后，非负值指向先前的步，负值沿用当前工作状态。 |
| `intermediate_state_indices` | Tensor | `None` | `int32` 或 `int64` 的快照槽映射 `[Bsz]`，缺省时沿用持久槽映射。 |
| `impl` | str | `"auto"` | 可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| — | `None` | 原地写 `out`、可选快照池以及启用写回时的持久状态。 |

## triton 后端

在 NPU 上融合逐 token 递推。固定形状的 NPU Graph 可在重放时更新槽映射。树 draft 的父步索引由上游回退或 `torch_native` 处理。

## torch_native 后端

用 PyTorch 逐步计算 FP32 参考结果。传入父步索引时需要有效的快照池和已经生成的父快照。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import selective_state_update

device = "npu"
state = torch.zeros(2, 2, 16, 16, device=device, dtype=torch.float32)
x = torch.ones(1, 2, 16, device=device, dtype=torch.bfloat16)
dt = torch.ones_like(x, dtype=torch.float32)
A = -torch.ones(2, 16, 16, device=device, dtype=torch.float32)
B = C = torch.ones(1, 1, 16, device=device, dtype=torch.bfloat16)
slots = torch.tensor([1], device=device, dtype=torch.int32)
out = torch.empty_like(x)

selective_state_update(state, x, dt, A, B, C, state_batch_indices=slots, out=out, impl="triton")
```
