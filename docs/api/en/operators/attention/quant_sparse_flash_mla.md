# quant_sparse_flash_mla

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| cann_ops_transformers_cann920 | Unsupported | Supported |
| torch_native | Unsupported | Supported |

## Signature

`auto` selects `cann_ops_transformers_cann920`.

```python
from sgl_kernel_npu.operators.attention import quant_sparse_flash_mla

def quant_sparse_flash_mla(q, *, impl="auto", **kwargs): ...
```

## Description

Decode HiF8 Q and shared KV with per-tensor scales. For the selected rows X, compute `softmax(scale * Q @ X.T) @ X`.

## Parameters

GLM KPool arguments use tensors on the same NPU. Pass all arguments after `q` by keyword.

| Parameter | Type and shape | Description |
| --- | --- | --- |
| `q` / `ori_kv` | HiF8 [T, H, 512] / [P, S, 1, 512] | Query and paged KV bytes. P pages of S tokens. |
| `q_descale` / `ori_kv_descale` | float32 [1] | Q and KV dequantization multipliers. |
| `ori_block_table` | int32 [B, pages] | Logical to physical page IDs. |
| `ori_sparse_indices` / `ori_topk_length` | int32 [T, 1, K] / [T, 1] | Logical token indices padded with -1 and valid counts. |
| `cu_seqlens_q` / `seqused_q` / `seqused_ori_kv` | int32 [B+1] / [B] / [B] | Q offsets and live Q/KV lengths. |
| `layout_q` / `layout_kv` | str | Set TND / PA_BBND. |
| `metadata` | Tensor / descriptor | Plan from [quant_sparse_flash_mla_metadata](quant_sparse_flash_mla_metadata.md). |
| `softmax_scale` / `sinks` | float / float32 [H] | Score multiplier and per-head sink logits. CANN 9.2.0 requires `sinks`. Fill with the FP32 minimum to disable sinks. |
| `return_softmax_lse` | bool | Return log-sum-exp (default False). |

## Return value

| Name | Description |
| --- | --- |
| `out` | BF16 [T, H, 512] on the query device. |
| `lse` | FP32 [1, T, H] when enabled. Ignore otherwise. |

## cann_ops_transformers_cann920

Uses the paired CANN 9.2.x / 9.3.x binding with `quant_mode=1`.

## torch_native

Decodes HiF8 bytes and evaluates explicit original-KV indices in FP32 on CPU.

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
scale = torch.ones(1, dtype=torch.float32, device="npu")
def encode(shape):
    x = torch.ones(shape, dtype=torch.bfloat16, device="npu")
    return torch_npu.npu_quantize(x, scale.bfloat16(), None, torch_npu.hifloat8, -1, False)

out, _ = attention.quant_sparse_flash_mla(
    encode((1, 16, 512)), q_descale=scale,
    ori_kv=encode((1, 128, 1, 512)), ori_kv_descale=scale,
    ori_block_table=i32([[0]]), ori_sparse_indices=i32([[[0] + [-1] * 2047]]),
    sinks=torch.full((16,), torch.finfo(torch.float32).min, dtype=torch.float32, device="npu"),
    metadata=plan, softmax_scale=512**-0.5, impl="auto", **common,
)
torch.testing.assert_close(out, torch.ones_like(out))
```
