# flash_attn_metadata

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | Unsupported | Supported |

## 函数签名

```python
from typing import Optional
import torch
from sgl_kernel_npu.operators.attention import flash_attn_metadata

def flash_attn_metadata(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    layout_out: str = "BSND",
    impl: str = "auto",
) -> torch.Tensor: ...
```

昇腾 950（arch35）上，`auto` 选择 `cann_ops_transformer`。

## 功能说明

根据本地头数、长度、布局和掩码设置，为 [flash_attn](flash_attn.md) 生成设备调度表。执行注意力时必须使用相同的配置。KV 页地址由主算子的页表提供。

B 为请求数，S 为每条序列的长度，T 为拼接后的 token 总数，N 为头数，D 为头维度。分页 KV 包含 P 个物理页，每页 L 个 token。张量参数均位于 NPU 上。

| 布局 | 形状 |
| --- | --- |
| BSND / BNSD / TND | [B, S, N, D] / [B, N, S, D] / [T, N, D] |
| PA_BBND / PA_BNBD | [P, L, Hkv, D] / [P, Hkv, L, D] |
| PA_NZ | [P, Hkv, D/16, L, 16] |

## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `num_heads_q` | `int` | 必填 | 本地查询头数 Hq，必须是 Hkv 的整数倍。 |
| `num_heads_kv` | `int` | 必填 | 本地 K 和 V 共用的头数 Hkv。 |
| `head_dim` | `int` | 必填 | 每个头的通道数 D。 |
| `cu_seqlens_q` | `Optional[torch.Tensor]` | `None` | int32 [B+1] 的 Q 累积边界，首项为零，仅在 Q 为 TND 时必传。 |
| `cu_seqlens_kv` | `Optional[torch.Tensor]` | `None` | int32 [B+1] 的 KV 累积边界，首项为零。CANN 仅在 KV 为 TND 时使用。 |
| `seqused_q` | `Optional[torch.Tensor]` | `None` | int32 [B]，各请求实际使用的 Q 长度，不改变存储跨度。 |
| `seqused_kv` | `Optional[torch.Tensor]` | `None` | int32 [B]，各请求实际使用的 KV 长度，分页时不计末页填充。 |
| `batch_size` | `Optional[int]` | `-1` | 请求数 B。取 -1 时可由 cu_seqlens_q 或 seqused_q 推断。缺少两者时请显式传入 B。 |
| `max_seqlen_q` | `int` | `-1` | 单条 Q 序列的长度上限，-1 表示未指定。 |
| `max_seqlen_kv` | `int` | `-1` | 单条 KV 序列的长度上限，-1 表示未指定。 |
| `mask_mode` | `int` | `0` | 0 为全量注意力，3 为右对齐因果注意力，4 为窗口注意力。 |
| `win_left` | `int` | `-1` | 窗口左侧 token 范围。-1 表示无限制，模式 0 和 3 必须取 -1。 |
| `win_right` | `int` | `-1` | 窗口右侧 token 范围。-1 表示无限制，模式 0 和 3 必须取 -1。 |
| `layout_q` | `str` | `'BSND'` | Q 布局可选 BSND、BNSD 或 TND。 |
| `layout_kv` | `str` | `'BSND'` | 连续 KV 与 layout_q 一致，分页 KV 可选 PA_BBND、PA_BNBD 或 PA_NZ。 |
| `layout_out` | `str` | `'BSND'` | 通常与 layout_q 一致，BNSD 查询还可选择 BSND 输出。 |
| `impl` | `str` | `'auto'` | `auto`, `cann_ops_transformer` |

## 返回值

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| schedule | Tensor | NPU 上长度动态的 int32 一维张量。将其作为 `metadata` 传给 `flash_attn`，无需解析。 |

## cann_ops_transformer 后端

`auto` 与显式选择 CANN 均要求 CANN 9.2.x 和配套扩展，其他 SDK 版本会抛出 `RuntimeError`。接口遵循 [CANN 9.2 中文文档](https://gitcode.com/cann/ops-transformer/blob/v9.2.0/attention/flash_attn/docs/torchapi_flash_attn.md)，不包含 9.3 新增参数。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import flash_attn_metadata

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
```
