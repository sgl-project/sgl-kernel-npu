# quant_sparse_flash_mla

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| cann_ops_transformers_cann920 | 不支持 | 支持 |
| torch_native | 不支持 | 支持 |

## 接口

`auto` 选择 `cann_ops_transformers_cann920`。

```python
from sgl_kernel_npu.operators.attention import quant_sparse_flash_mla

def quant_sparse_flash_mla(q, *, impl="auto", **kwargs): ...
```

## 功能说明

用逐张量 scale 反量化 HiF8 Q 和共享 KV。对选中的 KV 行 X 计算 `softmax(scale * Q @ X.T) @ X`。

## 参数

以下为 GLM KPool 的参数。张量均在同一张 NPU 上，除 q 外通过关键字传入。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `q` / `ori_kv` | HiF8 [T, H, 512] / [P, S, 1, 512] | 查询与分页 KV 的字节数据，P 页，每页 S 个 token。 |
| `q_descale` / `ori_kv_descale` | float32 [1] | Q 和 KV 的反量化乘数。 |
| `ori_block_table` | int32 [B, pages] | 逻辑页到物理页的映射。 |
| `ori_sparse_indices` / `ori_topk_length` | int32 [T, 1, K] / [T, 1] | 逻辑 token 索引及有效数量，填充值为 -1。 |
| `cu_seqlens_q` / `seqused_q` / `seqused_ori_kv` | int32 [B+1] / [B] / [B] | Q 偏移和有效 Q、KV 长度。 |
| `layout_q` / `layout_kv` | str | 设为 TND / PA_BBND。 |
| `metadata` | Tensor / descriptor | 由 [quant_sparse_flash_mla_metadata](quant_sparse_flash_mla_metadata.md) 生成。 |
| `softmax_scale` / `sinks` | float / float32 [H] | 分数乘数和逐头 sink 分数。CANN 9.2.0 必须传入 `sinks`，不使用时填 FP32 最小值。 |
| `return_softmax_lse` | bool | 是否返回 log-sum-exp，默认 False。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `out` | 查询所在设备上的 BF16 张量 [T, H, 512]。 |
| `lse` | 启用时为 FP32 [1, T, H]，关闭时忽略。 |

## cann_ops_transformers_cann920

使用配套的 CANN 9.2.x 或 9.3.x 实现，固定 `quant_mode=1`。

## torch_native

在 CPU 上解码 HiF8 字节，按显式索引选取原始 KV 并用 FP32 计算。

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
