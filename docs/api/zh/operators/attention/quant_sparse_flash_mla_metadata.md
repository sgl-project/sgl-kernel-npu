# quant_sparse_flash_mla_metadata

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| cann_ops_transformers_cann920 | 不支持 | 支持 |
| torch_native | 不支持 | 支持 |

## 接口

`auto` 选择 `cann_ops_transformers_cann920`。

```python
from sgl_kernel_npu.operators.attention import quant_sparse_flash_mla_metadata

def quant_sparse_flash_mla_metadata(*, impl="auto", **kwargs): ...
```

## 功能说明

生成 [quant_sparse_flash_mla](quant_sparse_flash_mla.md) 的分核信息。两次调用的长度、布局和 TopK 宽度需一致。

## 参数

以下为 GLM KPool 的参数，均通过关键字传入。张量需在同一张 NPU 上。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `num_heads_q` / `num_heads_kv` / `head_dim` | int | 查询头数、共享 KV 头数 1、头维度 512。 |
| `batch_size` / `max_seqlen_q` / `max_seqlen_ori_kv` | int | 批大小 B、Q 和 KV 的最大长度。 |
| `ori_topk` | int | 索引宽度 K，包含填充。 |
| `has_ori_kv` / `has_cmp_kv` | bool | GLM KPool 设为 True / False。 |
| `cu_seqlens_q` / `seqused_q` / `seqused_ori_kv` | int32 [B+1] / [B] / [B] | Q 偏移、有效 Q 长度和 KV 长度。 |
| `ori_topk_length` | int32 [T, 1] | 每条查询的有效索引数。 |
| `layout_q` / `layout_kv` | str | 分页 Decode 设为 TND / PA_BBND。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `metadata` | NPU 上的连续 int32 分核数据，或参考实现使用的描述符。 |

## cann_ops_transformers_cann920

支持 CANN 9.2.x 和 9.3.x。用 `get_quant_sparse_flash_mla_metadata_size(device)` 查询 int32 元素个数。

## torch_native

复用 DSV4 描述符，通过配套 Attention 的输出验证正确性。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators import attention

def i32(values):
    return torch.tensor(values, dtype=torch.int32, device="npu")

common = dict(
    cu_seqlens_q=i32([0, 1]), seqused_q=i32([1]), seqused_ori_kv=i32([128]),
    ori_topk_length=i32([[1]]), layout_q="TND", layout_kv="PA_BBND",
)
plan = attention.quant_sparse_flash_mla_metadata(
    num_heads_q=16, num_heads_kv=1, head_dim=512, batch_size=1,
    max_seqlen_q=1, max_seqlen_ori_kv=128, ori_topk=2048,
    has_ori_kv=True, has_cmp_kv=False, impl="auto", **common,
)
assert plan.numel() == attention.get_quant_sparse_flash_mla_metadata_size(plan.device)
```
