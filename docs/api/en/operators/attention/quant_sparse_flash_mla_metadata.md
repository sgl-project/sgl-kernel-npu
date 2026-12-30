# quant_sparse_flash_mla_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| cann_ops_transformers_cann920 | Unsupported | Supported |
| torch_native | Unsupported | Supported |

## Signature

`auto` selects `cann_ops_transformers_cann920`.

```python
from sgl_kernel_npu.operators.attention import quant_sparse_flash_mla_metadata

def quant_sparse_flash_mla_metadata(*, impl="auto", **kwargs): ...
```

## Description

Build the plan for [quant_sparse_flash_mla](quant_sparse_flash_mla.md). Use the same lengths, layouts and TopK width for both calls.

## Parameters

GLM KPool arguments use tensors on the same NPU. Pass all arguments by keyword.

| Parameter | Type and shape | Description |
| --- | --- | --- |
| `num_heads_q` / `num_heads_kv` / `head_dim` | int | Query heads, one shared KV head and head dimension 512. |
| `batch_size` / `max_seqlen_q` / `max_seqlen_ori_kv` | int | Batch size and upper bounds for Q and KV lengths. |
| `ori_topk` | int | Physical index width K, including padding. |
| `has_ori_kv` / `has_cmp_kv` | bool | Use True / False for GLM KPool. |
| `cu_seqlens_q` / `seqused_q` / `seqused_ori_kv` | int32 [B+1] / [B] / [B] | Q offsets, live Q lengths and KV lengths. |
| `ori_topk_length` | int32 [T, 1] | Number of live keys per query. |
| `layout_q` / `layout_kv` | str | Set TND / PA_BBND for paged decode. |

## Return value

| Name | Description |
| --- | --- |
| `metadata` | Contiguous int32 plan on NPU or an eager reference descriptor. |

## cann_ops_transformers_cann920

CANN 9.2.x / 9.3.x. Use `get_quant_sparse_flash_mla_metadata_size(device)` for the int32 element count.

## torch_native

Reuses the DSV4 descriptor. Check the paired attention output instead of comparing plan bytes.

## Example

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
