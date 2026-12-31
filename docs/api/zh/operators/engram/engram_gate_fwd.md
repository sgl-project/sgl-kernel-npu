# engram_gate_fwd

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `auto` | 支持（使用 `torch_native`） | 支持（可用时使用 `tilelang`） |
| `torch_native` | 支持 | 支持 |

在 arch35（Ascend 950）且已安装的 TileLang 提供 arch35 SimdVF API、输入满足
kernel 布局约束时，`auto` 选择 TileLang-Ascend，否则选择 `torch_native`。设置
`SGL_NPU_DISABLE_TILELANG=1` 可让 `auto` 跳过 TileLang 而使用 `torch_native`
（显式 `impl="tilelang"` 不受该开关影响）。显式 `impl="tilelang"` 需要 arch35
及 TileLang-Ascend 工具链。

## 接口

```python
from sgl_kernel_npu.operators.engram import engram_gate_fwd

def engram_gate_fwd(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
    impl="auto",
):
    ...
```

## 说明

在 Ascend 950 上计算融合的 Engram gate forward。对每个 token 的每个 hc 分支
`h`（`0 <= h < 4`），计算 `x` 与 key 向量的 RMSNorm、带权点积、带符号开方和
sigmoid，再把门控后的共享 value 加到 `hidden_states`：

```text
rstd_x = rsqrt(mean(x^2) + eps)
rstd_k = rsqrt(mean(k^2) + eps)
raw_dot = sum((x * weight_xk_fused[h]) * k)
dot = raw_dot * (rstd_x * rstd_k) * hidden_size**-0.5
root = sqrt(max(abs(dot), clamp_value))
gate = sigmoid(-root if dot < 0 else root)
out = x + gate * value
```

若提供 `weight_value`，共享 value 先做 RMSNorm 并乘以 `weight_value`，再参与
门控加法；此时 `rstd_kv` 的 shape 为 `[T, 5]` 而非 `[T, 4]`。`image_token_mask`
为可选 bool `[T]` mask，`True` 的行保持 `hidden_states` 不变。内部计算均为
FP32，并按 `hidden_states.dtype` 写回。

## 参数

| 名称 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `hidden_states` | Tensor | 必填 | 连续 NPU `[T, 4, D]`，BF16 或 FP32；TileLang 要求 `D % 128 == 0` |
| `kv` | Tensor | 必填 | 连续 NPU BF16 `[T, 5, D]`：4 个 hc 分支的 key 加一个共享 value |
| `weight_xk_fused` | Tensor | 必填 | 连续 NPU FP32 `[4, D]`，预融合的 gate 权重 |
| `weight_value` | Tensor 或 None | 必填 | 可选连续 NPU `[D]` BF16/FP32 value RMSNorm 权重 |
| `eps` | float | 必填 | 正且有限的 RMSNorm epsilon |
| `clamp_value` | float | 必填 | 非负且有限的带符号开方前 clamp 值 |
| `save_for_backward` | bool | `True` | 是否返回 backward 中间量；不能与 `inplace=True` 同时使用 |
| `image_token_mask` | Tensor 或 None | `None` | 可选连续 NPU bool `[T]` mask；`True` 行绕过 gate |
| `inplace` | bool | `False` | 将结果写回 `hidden_states`；不能与 `save_for_backward=True` 同时使用 |
| `impl` | str | `"auto"` | 仅限关键字：`auto`、`tilelang` 或 `torch_native` |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| `output` | Tensor | `[T, 4, D]`，dtype/device 与 `hidden_states` 相同；`inplace=True` 时与 `hidden_states` 别名 |
| `dot` | Tensor 或 None | `[T, 4]` FP32 原始带权点积；`save_for_backward=False` 时为 `None` |
| `gate_score` | Tensor 或 None | `[T, 4]` FP32 sigmoid gate；`save_for_backward=False` 时为 `None` |
| `rstd_x` | Tensor 或 None | `[T, 4]` FP32 输入 RMS 倒数；`save_for_backward=False` 时为 `None` |
| `rstd_kv` | Tensor 或 None | `[T, 4]` 或 `[T, 5]` FP32 key/value RMS 倒数；`save_for_backward=False` 时为 `None` |

## tilelang 后端

使用 Ascend 950 AIV SimdVF kernel，通过 `T.Persistent` 任务切分和多级 UB 缓冲
执行。支持 BF16/FP32 `hidden_states`、BF16 `kv`、FP32 `weight_xk_fused`、可选
BF16/FP32 `weight_value`、可选 bool `image_token_mask`、`save_for_backward` 和
`inplace`。kernel 按 `(D, eps, clamp_value, dtype, mask/value/inplace 标志)`
编译，并按 `T` 动态切分，因此图 replay 不需要按 token 数重新编译。显式
`impl="tilelang"` 对不满足约束的输入抛出 `ValueError`，不回退到其他后端。

## torch_native 后端

独立 PyTorch 实现，用于精度对比和回退；与 TileLang 后端使用相同的输入校验契约，
并支持相同的可选参数。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.engram import engram_gate_fwd

hidden = torch.randn(8, 4, 5120, device="npu", dtype=torch.bfloat16)
kv = torch.randn(8, 5, 5120, device="npu", dtype=torch.bfloat16)
weight = torch.randn(4, 5120, device="npu", dtype=torch.float32)
image_mask = torch.zeros(8, device="npu", dtype=torch.bool)

out = engram_gate_fwd(
    hidden,
    kv,
    weight,
    None,
    1e-6,
    1e-6,
    save_for_backward=False,
    image_token_mask=image_mask,
)[0]
```
