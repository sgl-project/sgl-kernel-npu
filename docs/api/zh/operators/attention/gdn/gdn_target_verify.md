# gdn_target_verify

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify


def gdn_target_verify(
    *,
    A_log=None,
    dt_bias=None,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    scale=None,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    gates_are_preactivated=None,
    z=None,
    norm_weight=None,
    norm_eps=1e-6,
    gate_act="silu",
    impl="auto",
): ...
```

## 功能描述

执行固定步数 Gated DeltaNet（GDN）投机验证：可选对 Q/K 执行 L2 归一化，按 value 头对 FP32 递推状态执行标量衰减与门控 delta 更新，将每步更新后的状态投影到 Q，并可选融合执行 `silu` 或 `sigmoid` 门控 RMSNorm。初始状态只读；逐步快照写入指定暂存槽（支持零拷贝 ping-pong 提交），负源索引表示零初态，负目标索引跳过快照写入。支持原始或预激活门控、分组 Q/K 头以及非连续步幅的 QKV/Z/状态视图。

## 参数与返回值

所有张量须位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `A_log` | Tensor or None | `None` | 浮点衰减权重 `[Hv]`（或等价单维扩展形状）；`gates_are_preactivated=False` 时必填。 |
| `dt_bias` | Tensor or None | `None` | 浮点门控偏置 `[Hv]`；`gates_are_preactivated=False` 时必填。 |
| `q` | Tensor | `Required` | 浮点查询张量 `[1,tokens,Hq,K]`，支持带步幅视图。 |
| `k` | Tensor | `Required` | 浮点键张量 `[1,tokens,Hk,K]`，支持带步幅视图。 |
| `v` | Tensor | `Required` | 浮点值张量 `[1,tokens,Hv,V]`，`Hv` 须能被 `Hq`、`Hk` 整除。 |
| `a` | Tensor | `Required` | 浮点衰减门控 `[tokens,Hv]`，可与 `b` 同时带前导单维。 |
| `b` | Tensor | `Required` | 浮点 beta 门控 `[tokens,Hv]`，可与 `a` 同时带前导单维。 |
| `initial_state_source` | Tensor | `Required` | 只读 FP32/BF16/FP16 初态 `[pool,Hv,V,K]`，支持带步幅 V/K。 |
| `initial_state_indices` | Tensor | `Required` | INT32/INT64 源槽索引 `[batch]`，负值表示零初态。 |
| `intermediate_states_buffer` | Tensor | `Required` | 可写快照缓冲区 `[scratch,cache_steps,Hv,V,K]`，须与初态同 dtype 且不重叠。 |
| `intermediate_state_indices` | Tensor | `Required` | INT32/INT64 目标槽索引 `[batch]`，负值跳过写入。 |
| `cache_steps` | int | `Required` | 每个请求的正步数，`tokens` 须能被其整除。 |
| `scale` | float or None | `None` | Q 缩放因子；默认 `K**-0.5`，要求为正。 |
| `use_qk_l2norm` | bool | `True` | 是否在核内执行 Q/K L2 归一化。 |
| `l2norm_eps` | float | `1e-6` | Q/K L2 归一化防除零极小值。 |
| `gates_are_preactivated` | bool or None | `None` | True 表示 `a` 为对数衰减、`b` 为 sigmoid 输出；None 在二者均有前导单维时推断为 True。 |
| `z` | Tensor or None | `None` | 可选输出门控 `[1,tokens,Hv,V]`，传入时启用融合门控 RMSNorm。 |
| `norm_weight` | Tensor or None | `None` | 可选 RMSNorm 权重 `[V]`，须与 `z` 同时提供。 |
| `norm_eps` | float | `1e-6` | 融合门控 RMSNorm 极小值。 |
| `gate_act` | str | `'silu'` | 融合门控 RMSNorm 激活函数，支持 `'silu'` 或 `'sigmoid'`。 |
| `impl` | str | `'auto'` | `auto` 选择 `triton`；可显式指定后端。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor | `[1,tokens,Hv,V]`，与 `v` 同类型、同设备；原地更新快照缓冲区。 |

## triton 后端

- 单次持久化 1D 网格发射融合 Q/K L2 归一化、逐头门控、`cache_steps` 步 FP32 递推与逐步快照写入，单块状态 UB 严格控制在 `<= 32 KiB`（原生适配 Atlas A2/A3 `192 KiB` UB 与 `NPUGraph`）。
- 传入 `z` 与 `norm_weight` 且 `K <= 128`、偶数 `V <= 128` 时，调度单次发射两趟 `V/2` 融合门控 RMSNorm 核，同时支持 `silu` 与 `sigmoid`。
- 使用显式步幅与 `int64` 外层状态池寻址，零拷贝兼容非连续 QKV/Z 与 V/K 转置状态缓存。

## torch_native 后端

- 使用 FP32 归一化、softplus/sigmoid 门控、einsum 递推与可选门控 RMSNorm 逐请求逐步计算。
- 递推中间状态保持 FP32，写入输出与快照缓冲区时转换至目标 dtype。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify

q = torch.randn(1, 4, 16, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(1, 4, 32, 128, device="npu", dtype=torch.bfloat16)
z = torch.randn_like(v)
a = torch.randn(4, 32, device="npu", dtype=torch.bfloat16)
b = torch.randn(4, 32, device="npu", dtype=torch.bfloat16)
initial = torch.zeros(2, 32, 128, 128, device="npu", dtype=torch.float32)
snapshots = torch.empty(2, 4, 32, 128, 128, device="npu", dtype=torch.float32)
slot = torch.tensor([0], device="npu", dtype=torch.int32)
y = gdn_target_verify(
    A_log=torch.zeros(32, device="npu", dtype=torch.float32),
    dt_bias=torch.zeros(32, device="npu", dtype=torch.float32),
    q=q,
    k=k,
    v=v,
    a=a,
    b=b,
    initial_state_source=initial,
    initial_state_indices=slot,
    intermediate_states_buffer=snapshots,
    intermediate_state_indices=slot,
    cache_steps=4,
    gates_are_preactivated=False,
    z=z,
    norm_weight=torch.ones(128, device="npu", dtype=torch.float32),
    gate_act="sigmoid",
    impl="triton",
)
```
