# fused_quant_scatter_copy_sparse_flash_attention_v2

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 不支持 | 未验证 |
| `torch_native` | 不支持 | 支持 |

目标设备为 Ascend 950，3510 wheel 构建及 Meta 调度验证已通过。

## 函数签名

```python
def fused_quant_scatter_copy_sparse_flash_attention_v2(
    query_nope,
    query_rope,
    hbm_kv_bytes,
    dram_kv_bytes,
    dram_kv_dev_ptr,
    hbm_block_table,
    dram_block_table,
    topk_dst_slots,
    topk_src_ids,
    topk_miss_counts,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    num_cache_tokens,
    miss_src_ids,
    miss_dst_slots,
    miss_counts,
    scale_value,
    attention_out,
    *,
    current=None,
    positions=None,
    current_valid=None,
    request_slots=None,
    req_to_token=None,
    resident_end=None,
    native_lim_plan=False,
    impl="auto",
) -> None: ...
```

## 功能

在 Ascend950 上为稀疏注意力准备 packed C8 KV。算子原地更新 HBM 缓冲区、注意力输出和可选的 resident 长度。每条 656 字节的 KV 记录包含 FP8 NoPE、BF16 RoPE 和四个 FP32 scale。每条 query route 通过 HBM 页表读取调用者提供的目标槽位。

`auto` 选择 `ascendc`。`torch_native` 在 CPU 上执行整份请求拷贝计划和注意力计算，直接读取 `dram_kv_bytes`。六个可选的 resident staging 张量需要一起传入。

完整参数约定见[算子说明](../../../../../csrc/attention/fused_quant_scatter_copy_sparse_flash_attention/README.md)。

AscendC 后端在调用方当前 NPU stream 上提交。跨流使用时，调用方须保证访问顺序，并在算子用完张量前保持其底层存储有效。

## 参数和返回值

| 参数 | 说明 |
| --- | --- |
| `query_nope`, `query_rope` | 形状为 [T,H,512] 和 [T,H,64] 的 BF16 或 FP16 查询张量。 |
| `hbm_kv_bytes`, `dram_kv_bytes`, `dram_kv_dev_ptr` | 形状为 [pages,128,1,656] 的打包 KV 缓冲区及 AscendC 使用的 Host 注册内存设备地址。 |
| `hbm_block_table`, `dram_block_table` | 将逻辑 KV 页映射到物理页的块表。 |
| `topk_dst_slots`, `topk_src_ids`, `topk_miss_counts` | 每个查询的目标槽位、源 ID 和缺失计数。 |
| `actual_seq_lengths_query`, `actual_seq_lengths_kv`, `num_cache_tokens` | 累计查询结束位置、KV 调度长度和可见缓存容量。 |
| `miss_src_ids`, `miss_dst_slots`, `miss_counts` | 每个请求的源和目标列表，形状为 [B,32768]，以及有效计数。 |
| `scale_value`, `attention_out` | 注意力缩放因子和调用方分配的 [T,H,512] 输出。 |
| `current`, `positions`, `current_valid`, `request_slots`, `req_to_token`, `resident_end` | 可选的驻留预置输入及原地更新的驻留范围，六个张量须一同传入。 |
| `native_lim_plan` | 用于普通缺失条目在前、刷新条目在后的原生 LIM 计划。 |
| `impl` | 后端选择，默认 auto。 |

AscendC 支持 H 为 8、16、32、64、128。B 个请求须满足 B ≤ T ≤ 16B，块表列数为 1–2048。驻留预置所用张量须在查询设备上连续存放，包括 INT8 current [T,656]、INT64 positions [T]、BOOL current_valid [T]，以及 INT32 request_slots [B]、req_to_token [R,S] 和 resident_end [R]。

返回 `None`，原地更新调用方提供的输出张量。

## 示例

```python
import torch

from sgl_kernel_npu.operators.attention.fused_quant_scatter_copy_sparse_flash_attention_v2 import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)

impl = "torch_native"  # Use "ascendc" with device="npu" to run the kernel.
device = "cpu"
def ids(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

query = torch.zeros((1, 8, 512), dtype=torch.bfloat16, device=device)
rope = torch.zeros((1, 8, 64), dtype=query.dtype, device=device)
hbm = torch.zeros((1, 128, 1, 656), dtype=torch.int8, device=device)
host = hbm.clone()
slots = ids([[[0] + [-1] * 2047]])
empty_plan = ids([[-1] * 32768])
result = torch.empty_like(query)
fused_quant_scatter_copy_sparse_flash_attention_v2(
    query, rope, hbm, host, host.data_ptr(), ids([[0]]), ids([[0]]),
    slots, slots, ids([0]), ids([1]), ids([1]), ids([0]),
    empty_plan, empty_plan, ids([0]), 576**-0.5, result,
    impl=impl,
)
assert result.shape == (1, 8, 512)
```
