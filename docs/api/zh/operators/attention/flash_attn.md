# flash_attn

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## 函数签名

```python
from typing import Optional, Tuple
import torch
from sgl_kernel_npu.operators.attention import flash_attn

def flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    softmax_scale: float = 1.0,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    layout_out: str = "BSND",
    return_softmax_lse: bool = False,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]: ...
```

昇腾 950（arch35）上，`auto` 选择 `cann_ops_transformer`。

## 功能说明

计算非量化分组查询注意力。每个 KV 头供连续的 Hq/Hkv 个查询头使用。设缩放系数为 s，掩码 M 在可见位置为零，在屏蔽位置为负无穷。不使用 sinks 时，计算公式为

$$S = s Q K^\top + M, \qquad O = \operatorname{softmax}(S)V, \qquad \mathrm{LSE}_i = \log\sum_j e^{S_{ij}}.$$

模式 3 下，每条请求内第 i 个查询可以访问满足 j ≤ i + KV 长度 − Q 长度的键 j。

B 为请求数，S 为每条序列的长度，T 为拼接后的 token 总数，N 为头数，D 为头维度。分页 KV 包含 P 个物理页，每页 L 个 token。张量参数均位于 NPU 上。

| 布局 | 形状 |
| --- | --- |
| BSND / BNSD / TND | [B, S, N, D] / [B, N, S, D] / [T, N, D] |
| PA_BBND / PA_BNBD | [P, L, Hkv, D] / [P, Hkv, L, D] |
| PA_NZ | [P, Hkv, D/16, L, 16] |

## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `q` | `torch.Tensor` | 必填 | FP16 或 BF16 查询张量，布局为 layout_q，头数为 Hq。 |
| `k` | `torch.Tensor` | 必填 | 键张量，布局为 layout_kv，头数为 Hkv，类型与 q 相同。 |
| `v` | `torch.Tensor` | 必填 | 值张量，布局、形状和类型与 k 相同。 |
| `block_table` | `Optional[torch.Tensor]` | `None` | 分页 KV 必须提供 int32 [B, max_pages] 页表，每行将逻辑页映射到物理页号。 |
| `cu_seqlens_q` | `Optional[torch.Tensor]` | `None` | int32 [B+1] 的 Q 累积边界，首项为零，仅在 Q 为 TND 时必传。 |
| `cu_seqlens_kv` | `Optional[torch.Tensor]` | `None` | int32 [B+1] 的 KV 累积边界，首项为零。CANN 仅在 KV 为 TND 时使用。 |
| `seqused_q` | `Optional[torch.Tensor]` | `None` | int32 [B]，各请求实际使用的 Q 长度，不改变存储跨度。 |
| `seqused_kv` | `Optional[torch.Tensor]` | `None` | int32 [B]，各请求实际使用的 KV 长度，分页时不计末页填充。 |
| `sinks` | `Optional[torch.Tensor]` | `None` | FP32 [Hq]，每个查询头的 sink 分数，参与 softmax 归一化。 |
| `attn_mask` | `Optional[torch.Tensor]` | `None` | CANN 在模式 3 和 4 下要求 int8 [2048, 2048] 压缩掩码，模式 0 不传。 |
| `metadata` | `Optional[torch.Tensor]` | `None` | CANN 必须传入 [flash_attn_metadata](flash_attn_metadata.md) 生成的 int32 调度张量，长度由后端决定。 |
| `softmax_scale` | `float` | `1.0` | softmax 前乘在 QKᵀ 上的系数。标准缩放需显式传入 `head_dim**-0.5`。 |
| `mask_mode` | `int` | `0` | 0 为全量注意力，3 为右对齐因果注意力，4 为窗口注意力。 |
| `win_left` | `int` | `-1` | 窗口左侧 token 范围。-1 表示无限制，模式 0 和 3 必须取 -1。 |
| `win_right` | `int` | `-1` | 窗口右侧 token 范围。-1 表示无限制，模式 0 和 3 必须取 -1。 |
| `max_seqlen_q` | `int` | `-1` | 单条 Q 序列的长度上限，-1 表示未指定。 |
| `max_seqlen_kv` | `int` | `-1` | 单条 KV 序列的长度上限，-1 表示未指定。 |
| `layout_q` | `str` | `'BSND'` | Q 布局可选 BSND、BNSD 或 TND。 |
| `layout_kv` | `str` | `'BSND'` | 连续 KV 与 layout_q 一致，分页 KV 可选 PA_BBND、PA_BNBD 或 PA_NZ。 |
| `layout_out` | `str` | `'BSND'` | 通常与 layout_q 一致，BNSD 查询还可选择 BSND 输出。 |
| `return_softmax_lse` | `bool` | `False` | 是否返回每行的 FP32 log-sum-exp。 |
| `impl` | `str` | `'auto'` | `auto`, `cann_ops_transformer`, `torch_native` |

## 返回值

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| output | Tensor | 类型和设备与 q 一致，按 layout_out 排列，头数为 Hq。 |
| lse | Tensor | 与 q 同设备的 FP32 张量。开启时 TND 返回 [Hq, T]，其他布局返回 [B, Hq, S]。关闭时，CANN 9.2 B069 和 torch_native 返回形状为 [0] 的空张量。 |

## cann_ops_transformer 后端

`auto` 与显式选择 CANN 均要求 CANN 9.2.x 和配套扩展，其他 SDK 版本会抛出 `RuntimeError`。接口遵循 [CANN 9.2 中文文档](https://gitcode.com/cann/ops-transformer/blob/v9.2.0/attention/flash_attn/docs/torchapi_flash_attn.md)，不包含 9.3 新增参数。

## torch_native 后端

指定 `impl="torch_native"` 可使用 CPU FP32 独立参考实现。该实现忽略调度表和最大长度提示，支持 TND 查询及输出、PA_BBND 或 PA_BNBD 分页 KV、模式 0 和 3，仅支持默认窗口且不支持 sinks。需要提供页表、Q 累积边界和 KV 有效长度。参考实现按长度重建因果掩码，将结果返回查询张量所在设备。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata

device = "npu:0"
num_heads_q, num_heads_kv, head_dim = 8, 2, 128
attrs = dict(
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
    seqused_kv=torch.tensor([65], dtype=torch.int32, device=device),
    max_seqlen_q=1,
    mask_mode=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
)
schedule = flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim, impl="auto", **attrs
)
q = torch.randn(1, num_heads_q, head_dim, dtype=torch.float16, device=device)
k = torch.randn(1, 128, num_heads_kv, head_dim, dtype=q.dtype, device=device)
v = torch.randn_like(k)
block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
output, lse = flash_attn(
    q, k, v, block_table=block_table, metadata=schedule,
    softmax_scale=head_dim**-0.5, return_softmax_lse=True, impl="auto", **attrs,
)
```
