# fused_quant_scatter_copy_sparse_flash_attention_v2

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数签名

`auto` 选择 `ascendc`。

```python
from sgl_kernel_npu.operators.attention import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)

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

在 950DT 上为稀疏注意力准备 packed C8 KV。算子原地更新 HBM 缓冲区、注意力输出和可选的 resident 长度。每条 656 字节的 KV 记录包含 FP8 E4M3FN NoPE、BF16 RoPE 和四个 FP32 scale。每条 query route 通过 HBM 页表读取调用者提供的目标槽位。

每组 128 个 NoPE 值先从 FP8 转为 FP32，再乘该组的 FP32 scale，偏移为零。结果按就近舍入、中点取偶转换为查询 dtype（BF16 或 FP16）。AscendC 转换使用非饱和模式。每个选中 KV 行的注意力分数为 `scale_value * (q_nope · k_nope + q_rope · k_rope)`，输出为反量化 NoPE 值的 softmax 加权和。启用驻留预置时须同时传入六个相关张量。

完整参数约定见[算子说明](../../../../../csrc/attention/fused_quant_scatter_copy_sparse_flash_attention/README.md)。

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

AscendC 要求所有张量连续存放。`dram_kv_bytes` 可位于查询所在的 NPU 或已注册的 CPU 内存，其余张量均须位于查询所在的 NPU。`dram_kv_dev_ptr` 须为 DRAM 缓冲区的有效设备可见地址，且大于零。

- 两个查询张量及 `attention_out` 的类型须一致，均为 BF16 或 FP16。`H` 可取 8、16、32、64 或 128。对于 `B > 0` 个请求，查询行数须满足 `B ≤ T ≤ 16B`。两个 KV 缓冲区均为 INT8，物理页数均大于零。行数 `T` 和物理页数均须能用 `uint32` 表示。`scale_value` 转换为 FP32 后须为有限值。
- HBM 和 DRAM 块表均为 INT32，形状分别为 `[B,P_hbm]` 和 `[B,P_dram]`，列数独立且均大于零。`P_hbm * 128` 和 `P_dram` 均须能用 `uint32` 表示。每个有效槽位和源 ID 都须映射到有效的物理页。TopK 槽位和源 ID 为 INT32，形状为 `[T,1,2048]`，计数形状为 `[T]`。请求长度、容量和缺失计数均为 INT32，形状为 `[B]`。两个请求级缺失列表均为 INT32，形状为 `[B,32768]`。
- 驻留预置要求同时提供六个可选张量，包括 INT8 的 `current[T,656]`、INT64 的 `positions[T]`、BOOL 的 `current_valid[T]`，以及 INT32 的 `request_slots[B]`、`req_to_token[R,S]` 和 `resident_end[R]`。行列数须满足 `2 ≤ R ≤ UINT32_MAX`、`1 ≤ S ≤ UINT32_MAX`。

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `None` | `NoneType` | 原地更新 `hbm_kv_bytes`、`attention_out` 和传入的 `resident_end`。 |

## ascendc 后端

原生 LIM 计划可通过 `native_lim_plan=True` 启用按来源读取的 gather 路径。 AscendC 后端在调用方当前 NPU stream 上提交。跨流使用时，调用方须保证访问顺序，并在算子用完张量前保持其底层存储有效。

## torch_native 后端

eager PyTorch 参考实现执行整份请求拷贝计划并在 CPU 上计算注意力。它直接读取 `dram_kv_bytes`，无需注册后的设备地址。

## 示例

```python
import torch

from sgl_kernel_npu.operators.attention import (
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

## validate_fused_fp8_kv_layout

`validate_fused_fp8_kv_layout(*, kv_lora_rank: int, qk_rope_head_dim: int, index_head_dim: int, page_size: int) -> None`

在 arch35 上分配 FP8 KV 池前，可用此函数检查 Copy-SFA 和量化 LIM 所需的布局。Copy-SFA 要求 NoPE 和 RoPE 维度分别为 512 和 64，LIM 要求索引维度为 128，二者每页均为 128 个 token。校验通过时返回 `None`，任一参数不匹配时抛出 `ValueError`。

```python
from sgl_kernel_npu.operators.attention.fused_quant_scatter_copy_sparse_flash_attention_v2 import (
    validate_fused_fp8_kv_layout,
)

validate_fused_fp8_kv_layout(
    kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, page_size=128
)
```
