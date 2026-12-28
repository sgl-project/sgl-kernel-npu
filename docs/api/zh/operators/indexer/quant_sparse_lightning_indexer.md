# quant_sparse_lightning_indexer

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `auto`（计算和调度） | Ascend A3，CANN 9.2.0 | 不支持 |
| `cann_ops_transformer_a3_int8`（计算和调度） | Ascend A3，CANN 9.2.0 | 不支持 |
| `torch_native`（仅计算） | CPU 参考实现，接受 NPU 输入 | CPU 参考实现，设备传输未验证 |

## 接口

```python
from sgl_kernel_npu.operators.indexer import (
    quant_sparse_lightning_indexer,
    quant_sparse_lightning_indexer_metadata,
)

def quant_sparse_lightning_indexer_metadata(
    num_heads_q, num_heads_k, head_dim, topk, quant_mode, *,
    candidate_block_length, candidate_block_size=8, impl="auto", **kwargs,
): ...
def quant_sparse_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, *,
    candidate_block_indices, candidate_block_length, candidate_block_size=8,
    impl="auto", **kwargs,
): ...
```

两个接口的 `auto` 均选择 `cann_ops_transformer_a3_int8`。设备或 SDK 版本不匹配时会报错。运行参考计算需显式指定 `torch_native`。

## 说明

[源索引器](quant_lightning_indexer.md)发布候选块。消费层使用自己的查询和权重，对候选块中的键重新打分。逻辑块 `b` 包含位置 `8b` 到 `8b+7`，再由页表将逻辑位置映射到物理键。

对查询 `t`，只取候选表中前 `candidate_block_length[t,0]` 个块号，排除超出序列长度或因果边界的键。对剩余的每个键 `j` 计算以下分数。

```text
Q[t,h] = float(q[t,h]) * q_scale[t,h]
K[j]   = float(k[page,slot,0]) * k_scale[page,slot,0]
score(t,j) = sum_h weights[t,h] * max(0, dot(Q[t,h], K[j]))
```

返回分数最高的 `topk` 个位置。输入张量只读。

## 参数

以下说明适用于 TND 查询和分页键。`B` 是请求数，`T` 是所有请求的查询总行数，`H` 是查询头数，`P` 是物理页数，`S` 是每页的键数。CANN 实现使用同一 NPU 上的连续张量。示例采用 DeepSeek-V4.1 的维度。

| 参数 | 类型和默认值 | 含义与约束 |
| --- | --- | --- |
| `num_heads_q`、`num_heads_k`、`head_dim` | 必填整数，调度 | 查询头数 `H`，一个共享键头，头维度 128。示例中 `H=32`。 |
| `q`、`k` | 必填 INT8 张量，计算 | `q[T,H,128]`、`k[P,S,1,128]`。 |
| `weights`、`q_scale`、`k_scale` | 必填 FP16 张量，计算 | 头权重和查询缩放系数均为 `[T,H]`，键缩放系数为 `[P,S,1]`。 |
| `topk`、`quant_mode` | 必填整数 | 两次调用保持一致。示例中的 A3 INT8 路径分别取 512、2。 |
| `candidate_block_indices` | 必填 INT32 张量，计算 | `[T,1,2048]` 逻辑块号，每行只使用有效前缀。 |
| `candidate_block_length` | 必填 INT32 张量 | `[T,1]` 每行有效块数，范围 `[0,2048]`。调度和计算传同一份长度。 |
| `candidate_block_size` | 整数，`8` | 每块固定 8 个逻辑键，与页长 `S` 无关。 |
| `impl` | 字符串，`"auto"` | 仅限关键字传参，选择实现。 |

以下选项通过 `**kwargs` 传递。此路径需显式指定布局和掩码。

| 关键字 | 类型和默认值 | 含义与约束 |
| --- | --- | --- |
| `layout_q`、`layout_k` | 字符串，CANN 调度默认 `None`，计算默认 `"BSND"` | 两次调用均传 `"TND"` 和 `"PA_BBND"`。 |
| `cu_seqlens_q`、`seqused_k` | INT32 张量，`None` | 本路径必传。从 0 开始的累计查询偏移 `[B+1]`，实际键长度 `[B]`。 |
| `batch_size` | 整数，`None`，调度 | 填请求数 `B`。 |
| `block_table` | INT32 张量，`None`，计算 | 分页键必传。`[B,max_pages]` 将各请求的逻辑页映射到物理页。 |
| `mask_mode`、`cmp_ratio` | 整数，CANN 调度默认 `None`，计算分别默认 `0`、`1` | 因果掩码取 `3`，C1 压缩比取 `1`。模式 `0` 不使用因果掩码。 |
| `cmp_residual_k` | INT32 张量，`None` | 压缩比大于 1 时每个请求未完成配对的 token 数，形状 `[B]`。 |
| `metadata` | INT32 张量，`None`，计算 | 传入根据本轮有效长度生成的消费层调度表。 |
| `max_seqlen_q`、`max_seqlen_k` | 整数，调度默认 `None` | 可选长度上界。计算仅接受 `max_seqlen_q`，默认 `-1`。 |
| `cu_seqlens_k`、`seqused_q`、`output_idx_offset` | 张量，`None` | 本例保持空值。`output_idx_offset` 仅用于计算。 |
| `return_value` | 整数，`0`，计算 | A3 仅支持输出索引。 |

## 返回值

| 接口 | 返回结果 | 含义 |
| --- | --- | --- |
| 调度 | NPU 上的 INT32 张量 `[1024]` | 本轮候选重排使用的设备调度数据。 |
| 计算 | 查询所在设备上的 `(indices, values)` | INT32 逻辑位置 `[T,1,topk]`，不足处填 `-1`，以及空 BF16 张量 `[0]`。位置顺序未指定。 |

## cann_ops_transformer_a3_int8

两个接口均使用 CANN 9.2.0 的 DSV4 算子包。根据本轮源层输出的有效长度重新生成消费层调度表。复用源层调度表或上一批长度可能导致访问错误的键集合。

## torch_native

独立参考实现按页表读取逻辑候选，在 CPU 上以 FP32 计算分数。支持 TND 查询、PA_BBND 键、掩码 0 和 3，不接受输出偏移。参考计算忽略设备调度数据，将结果放回查询所在设备。调度接口没有参考实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    quant_sparse_lightning_indexer,
    quant_sparse_lightning_indexer_metadata,
)

device = "npu"
q = torch.ones((1, 32, 128), dtype=torch.int8, device=device)
k = torch.ones((9, 64, 1, 128), dtype=torch.int8, device=device)
weights = torch.ones((1, 32), dtype=torch.float16, device=device)
k_scale = torch.ones((9, 64, 1), dtype=torch.float16, device=device)
blocks = torch.full((1, 1, 2048), -1, dtype=torch.int32, device=device)
blocks[0, 0, :64] = torch.arange(1, 65, dtype=torch.int32, device=device)
blocks[0, 0, 64] = 0
common = dict(
    candidate_block_length=torch.tensor([[64]], dtype=torch.int32, device=device),
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
    seqused_k=torch.tensor([520], dtype=torch.int32, device=device),
    layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
)
meta = quant_sparse_lightning_indexer_metadata(
    32, 1, 128, 512, 2, batch_size=1, **common,
)
indices, values = quant_sparse_lightning_indexer(
    q, k, weights, torch.ones_like(weights), k_scale, 512, 2,
    candidate_block_indices=blocks, metadata=meta, impl="auto",
    block_table=torch.arange(9, dtype=torch.int32, device=device).view(1, 9),
    **common,
)
assert torch.equal(indices.cpu().flatten().sort().values, torch.arange(8, 520, dtype=torch.int32, device="cpu"))
assert values.numel() == 0
```

前 64 项恰好选中 512 个键。第 0 块在有效前缀之外，结果中不能出现位置 0 到 7。
