# convert_kv_index

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

`impl="auto"` 在 arch35 上优先使用 `tilelang`（TileLang-Ascend 工具链就绪时），TileLang 不可用或被 `SGL_NPU_DISABLE_TILELANG=1` 禁用时回退到 `torch_native`。在 arch22 上所有实现均抛出 `UnsupportedGenerationError`。测试要求 arch35 与 CANN 9.3.x。

## 函数签名

```python
from sgl_kernel_npu.operators.attention import convert_kv_index


def convert_kv_index(
    topk_idxs,
    block_size,
    context_lens,
    block_tables,
    *,
    impl="auto",
):
    ...
```

## 功能描述

原地将逻辑 top-k token 索引映射为物理 KV 缓存槽号。对 `topk_idxs[b, s, :]`，位置 `i < context_lens[b, s]` 的逻辑索引为 `logical_idx = topk_idxs[b, s, i]`，映射结果为 `block_tables[b, logical_idx // block_size] * block_size + (logical_idx % block_size)`；大于等于 `context_lens[b, s]` 的位置写为 `-1`。输入 `topk_idxs` 会被原地修改，函数返回 `None`。

## 参数与返回值

所有张量须位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `topk_idxs` | Tensor | 必填 | 连续 int32 `[bsz, seqlen_q, topk_tokens]`，原地重映射；超出有效长度或无效位置写为 `-1`。 |
| `block_size` | int | 必填 | 正整数页大小。 |
| `context_lens` | Tensor | 必填 | 连续 int32 `[bsz, seqlen_q]` 有效长度。 |
| `block_tables` | Tensor | 必填 | 连续 int32 `[bsz, max_num_blocks]` 逻辑到物理页表。 |
| `impl` | str | `"auto"` | 仅限关键字传参；可选 `auto`、`tilelang`、`torch_native`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | None | 原地更新 `topk_idxs`。 |

## tilelang 后端

- 仅支持 arch35，生成向量化索引转换内核。
- 支持 NPU 图捕获与回放（原地更新 `context_lens` 或 `block_tables` 后重放）。
- 显式 `impl="tilelang"` 在 arch22 上报 `UnsupportedGenerationError`，工具链不可用时报 `RuntimeError`。
- 非法元数据（`block_size` 非正、dtype/形状/连续性或设备不匹配等）抛出 `ValueError`。

## torch_native 后端

- 纯 PyTorch 参考实现，不依赖 `tile_kernels`，仅支持 arch35。
- 计算映射后将结果拷贝回 `topk_idxs`，返回值与原地修改语义一致。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import convert_kv_index

topk_idxs = torch.tensor(
    [[[0, 1, 2, 5]]], device="npu", dtype=torch.int32
)
context_lens = torch.tensor([[4]], device="npu", dtype=torch.int32)
block_tables = torch.tensor(
    [[3, 7, 0, 0]], device="npu", dtype=torch.int32
)
convert_kv_index(topk_idxs, 2, context_lens, block_tables)
# topk_idxs -> [[[6, 7, 14, 15]]]; entries >= context_lens become -1
```
