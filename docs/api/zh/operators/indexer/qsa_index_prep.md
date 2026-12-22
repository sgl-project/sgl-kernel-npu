# qsa_index_q_norm_rope_store / qsa_index_k_compress_store / qsa_logical_to_physical

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 签名

`auto` → `triton`。

```python
from sgl_kernel_npu.operators.indexer import (
    qsa_index_q_norm_rope_store,
    qsa_index_k_compress_store,
    qsa_logical_to_physical,
)

def qsa_index_q_norm_rope_store(
    qk,
    positions,
    cos_sin_cache,
    axis_map,
    weight,
    cache_loc,
    key_state_buffer,
    rope_position_buffer,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    out_dtype=None,
    *,
    impl="auto",
):
    ...

def qsa_index_k_compress_store(
    key_state_buffer,
    group_locs,
    rope_position_buffer,
    cos_sin_cache,
    axis_map,
    weight,
    write_locs,
    compressed_k_buffer,
    compress_ratio,
    rotary_dim,
    eps,
    is_neox_style,
    *,
    impl="auto",
):
    ...

def qsa_logical_to_physical(
    logical_indices,
    sequence_ids,
    sequence_lengths,
    table,
    row_req_pool_indices=None,
    *,
    query_positions=None,
    dense_prefix_limit=0,
    block_compress_ratio=1,
    impl="auto",
):
    ...
```

## 说明

融合 QSA 稀疏索引预处理与逻辑-物理槽位映射算子。所有张量均位于同一 NPU，默认 `triton` 后端支持 ACL Graph 捕获且无 Host 同步。

### qsa_index_q_norm_rope_store

将 Q 拆分 + GemmaRMSNorm（`1 + weight` 缩放）+ 1D/3D (M)RoPE（支持 NeoX 与 interleaved 布局及 `fp32`/`bf16`/`fp16` `cos_sin_cache`）与原始 K、3 轴 RoPE 位置原地写入 pending ring 缓冲区（`key_state_buffer[cache_loc]` 与 `rope_position_buffer[cache_loc]`）融合。当 `num_q_heads == 0` 时走纯 K 融合写入路径，返回 `[N, 0, D]` 空张量且不计算 Q。

### qsa_index_k_compress_store

将 pending ring 键聚集（每组 `compress_ratio` 个 token）+ FP32 分组均值压缩 + GemmaRMSNorm + 1D/3D (M)RoPE（使用 `group_locs[:, 0]` 对应的位置）+ 原地写入 `compressed_k_buffer[write_locs]` 融合为单次 kernel 启动。

### qsa_logical_to_physical

带 `sequence_lengths` 越界保护的逻辑到物理 KV 槽位翻译，负数或越界索引输出 `-1`。支持 eager `token_slot_table`（`row_req_pool_indices=None`）与图模式 `req_to_token`（传入 `row_req_pool_indices`）。当 `block_compress_ratio > 1` 时，将块展开、局部尾部 token 与物理槽位查表融合为一次操作。

## 参数与返回值

### qsa_index_q_norm_rope_store

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `qk` | Tensor | `[N, >= (H+1)*D]`, BF16/FP16 | 必填 | NPU；非连续输入在启动前转为连续；`H = num_q_heads`，`D = weight.shape[0]`。 |
| `positions` | Tensor | `[N]`、`[1, N]` 或 `[3, N]`, int32/int64 | 必填 | 同设备；1D 广播至全部 3 个 RoPE 轴。 |
| `cos_sin_cache` | Tensor | `[Cap, >= rotary_dim]`, FP32/BF16/FP16 | 必填 | 同设备；前 `rotary_dim // 2` 列为 `cos`，后 `rotary_dim // 2` 列为 `sin`；更宽行按 `stride(0)` 索引。 |
| `axis_map` | Tensor | `[>= rotary_dim // 2]`, int32/int64 | 必填 | 同设备；取值 `{0, 1, 2}`，指定每个旋转对使用的位置轴。 |
| `weight` | Tensor | `[D]`, BF16/FP16/FP32 | 必填 | 同设备；1D GemmaRMSNorm 权重（`1 + weight`），定义 `head_dim = D`。 |
| `cache_loc` | Tensor | `[N]`, int32/int64 | 必填 | 同设备；目标槽位编号，范围 `[0, slots)`。 |
| `key_state_buffer` | Tensor | `[slots, D]`, BF16/FP16 | 必填 | 同设备；原地输出，要求 2D 行连续（`stride(1) == 1`）且末维严格等于 `D`。 |
| `rope_position_buffer` | Tensor | `[slots, 3]`, int32/int64 | 必填 | 同设备；原地输出，要求连续且形状严格为 `[key_state_buffer.shape[0], 3]`。 |
| `num_q_heads` | int | — | 必填 | `>= 0`；`0` 表示纯 K 融合写入模式。 |
| `rotary_dim` | int | — | 必填 | 偶数且满足 `0 < rotary_dim <= D`（`num_q_heads > 0` 时检查）。 |
| `eps` | float | — | 必填 | GemmaRMSNorm 正数值稳定项。 |
| `is_neox_style` | bool | — | 必填 | `True` 为 NeoX 半分布局，`False` 为 interleaved 交错布局。 |
| `q_heads_padded` | int or None | — | `None` | 若指定需满足 `>= num_q_heads`，多出的头补零；`None` 默认等于 `num_q_heads`。 |
| `out_dtype` | dtype or None | — | `None` | 输出 Q 类型（`None` 默认为 `qk.dtype`）；`triton` 在 `num_q_heads > 0` 时要求 `out_dtype == qk.dtype`。 |
| `impl` | str | — | `"auto"` | 仅关键字参数：`auto`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `q_out` | Tensor | `[N, q_heads_padded, D]`（`num_q_heads == 0` 时为 `[N, 0, D]`） | `out_dtype` | 输入设备；新分配的连续张量，并原地更新 `key_state_buffer` 与 `rope_position_buffer`。 |

### qsa_index_k_compress_store

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `key_state_buffer` | Tensor | `[slots, D]`, BF16/FP16 | 必填 | NPU；2D 行连续（`stride(1) == 1`）且末维严格等于 `D = weight.shape[0]`。 |
| `group_locs` | Tensor | `[G, compress_ratio]`, int32/int64 | 必填 | 同设备；`key_state_buffer` 中的槽位编号，`group_locs[:, 0]` 同时用于索引 `rope_position_buffer`。 |
| `rope_position_buffer` | Tensor | `[slots, 3]`, int32/int64 | 必填 | 同设备；形状必须严格为 `[key_state_buffer.shape[0], 3]`。 |
| `cos_sin_cache` | Tensor | `[Cap, >= rotary_dim]`, FP32/BF16/FP16 | 必填 | 同设备；更宽行按 `stride(0)` 索引。 |
| `axis_map` | Tensor | `[>= rotary_dim // 2]`, int32/int64 | 必填 | 同设备；取值 `{0, 1, 2}`。 |
| `weight` | Tensor | `[D]`, BF16/FP16/FP32 | 必填 | 同设备；1D GemmaRMSNorm 权重（`1 + weight`），定义 `head_dim = D`。 |
| `write_locs` | Tensor | `[G]`, int32/int64 | 必填 | 同设备；`compressed_k_buffer` 中的目标槽位编号。 |
| `compressed_k_buffer` | Tensor | `[comp_slots, D]`, 与 `key_state_buffer` 同类型 | 必填 | 同设备；原地输出，要求 2D 行连续（`stride(1) == 1`）且末维严格等于 `D`。 |
| `compress_ratio` | int | — | 必填 | 分组大小，要求 `>= 2`。 |
| `rotary_dim` | int | — | 必填 | 偶数且满足 `0 < rotary_dim <= D`。 |
| `eps` | float | — | 必填 | GemmaRMSNorm 正数值稳定项。 |
| `is_neox_style` | bool | — | 必填 | `True` 为 NeoX 布局，`False` 为 interleaved 布局。 |
| `impl` | str | — | `"auto"` | 仅关键字参数：`auto`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `None` | NoneType | — | — | 原地更新 `compressed_k_buffer[write_locs]`。 |

### qsa_logical_to_physical

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `logical_indices` | Tensor | `[R, C]`, int32/int64 | 必填 | NPU；`block_compress_ratio == 1` 时为逻辑 token 索引，`> 1` 时为压缩块索引。 |
| `sequence_ids` | Tensor | `[R]`, int32/int64 | 必填 | 同设备；每行对应的序列编号，用于索引 `sequence_lengths`。 |
| `sequence_lengths` | Tensor | `[S]`, int32/int64 | 必填 | 同设备；每个序列的有效逻辑长度。 |
| `table` | Tensor | `[table_rows, table_cols]`, int32/int64 | 必填 | 同设备；物理 KV 槽位表（`token_slot_table` 或 `req_to_token`）。 |
| `row_req_pool_indices` | Tensor or None | `[S]`, int32/int64 | `None` | 同设备；使用 `req_to_token` 时将序列编号映射至 `table` 行号。 |
| `query_positions` | Tensor or None | `[>= R]`, int32/int64 | `None` | 仅关键字参数；同设备。`block_compress_ratio > 1` 时必填；配合 `dense_prefix_limit > 0` 启用连续稠密前缀快路径。 |
| `dense_prefix_limit` | int | — | `0` | 仅关键字参数；配合 `query_positions`，对 `seq_len <= dense_prefix_limit` 且 `seq_len <= table_cols` 的行执行连续拷贝。 |
| `block_compress_ratio` | int | — | `1` | 仅关键字参数；`>= 1`。大于 `1` 时融合块展开、尾部 token 与槽位查表。 |
| `impl` | str | — | `"auto"` | 仅关键字参数：`auto`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `[R, C]`（`block_compress_ratio > 1` 时为 `[R, C*ratio + ratio - 1]`） | `int32` | 输入设备；新分配的连续张量，越界或负索引输出 `-1`。 |

## triton 后端

默认实现。启动前检查输入形状、数据类型、步长与缓冲区宽度/槽位数约束，并以向量核上限驱动持久化 Triton 循环，支持 ACL Graph 捕获与重放且无 Host 同步。在 Triton-Ascend `< 3.3`（arch22 / CANN 9.1.0）环境下，当 `is_neox_style=False` 且 `rotary_dim // 2` 非 2 的幂时，为规避编译器 `hfusion-simplify-ops` 限制会自动委派至 `torch_native`。当 `block_compress_ratio > 1` 时，`qsa_logical_to_physical` 每行输出与 `expand_qsa_blocks` 后查表完全一致的物理槽位多重集，并按块内偏移连续排布以提升向量访存效率。

## torch_native 后端

独立 PyTorch 参考实现，仅用于图外精度校验，通过 `impl="torch_native"` 显式选择。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_logical_to_physical,
)

num_tokens, num_q_heads, head_dim, rotary_dim, slots = 4, 4, 128, 64, 16
qk = torch.randn(num_tokens, (num_q_heads + 1) * head_dim, device="npu", dtype=torch.bfloat16)
positions = torch.arange(num_tokens, device="npu", dtype=torch.int64)
cos_sin = torch.randn(64, rotary_dim, device="npu", dtype=torch.float32)
axis_map = torch.zeros(rotary_dim // 2, device="npu", dtype=torch.int32)
weight = torch.zeros(head_dim, device="npu", dtype=torch.bfloat16)
cache_loc = torch.arange(num_tokens, device="npu", dtype=torch.int32)
key_buf = torch.zeros(slots, head_dim, device="npu", dtype=torch.bfloat16)
rope_buf = torch.zeros(slots, 3, device="npu", dtype=torch.int64)

q_out = qsa_index_q_norm_rope_store(
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf,
    num_q_heads, rotary_dim, 1e-6, True, impl="auto",
)

comp_buf = torch.zeros(slots, head_dim, device="npu", dtype=torch.bfloat16)
group_locs = torch.arange(4, device="npu", dtype=torch.int32).view(1, 4)
write_locs = torch.zeros(1, device="npu", dtype=torch.int32)
qsa_index_k_compress_store(
    key_buf, group_locs, rope_buf, cos_sin, axis_map, weight, write_locs, comp_buf,
    4, rotary_dim, 1e-6, True, impl="auto",
)

logical = torch.tensor([[0, 1, 2, -1]], device="npu", dtype=torch.int32)
seq_ids = torch.zeros(1, device="npu", dtype=torch.int32)
seq_lens = torch.tensor([3], device="npu", dtype=torch.int32)
table = torch.arange(16, device="npu", dtype=torch.int32).view(1, 16)
physical = qsa_logical_to_physical(logical, seq_ids, seq_lens, table, impl="auto")
```
