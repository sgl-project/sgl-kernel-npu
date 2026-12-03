# alloc_extend_indices

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton_small_page` | 支持 | 未验证 |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices


def alloc_extend_indices(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
    *,
    impl="auto",
    num_new_pages=None,
): ...
```

## 功能描述

为追加 token 填充打包的槽位索引，先利用原有未满页，再按批次顺序使用空闲页 ID。本接口不返回页数缓冲区，也不修改 free_pages，保留调用方索引张量的数据类型。

## 参数与返回值

所有张量须位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `pre_lens` | Tensor | `Required` | 连续 INT32/INT64 原序列长度 [batch]。 |
| `seq_lens` | Tensor | `Required` | 连续 INT32/INT64 目标长度 [batch]，不小于 pre_lens。 |
| `last_loc` | Tensor | `Required` | 连续整数末尾占用槽 [batch]，空前缀使用 -1。 |
| `free_pages` | Tensor | `Required` | 连续整数空闲页 ID [pages]，须满足所有追加需求。 |
| `page_size` | int | `Required` | 每页的槽位数，须大于零。 |
| `out_indices` | Tensor | `Required` | 可写整数打包槽 [sum(seq_lens-pre_lens)]。 |
| `max_num_extend_tokens` | int | `Required` | 每个请求追加 token 数的上界，默认 Triton 后端用它确定循环次数。 |
| `impl` | str | `'auto'` | 可选值为 `auto`、`triton`、`triton_small_page` 或 `torch_native`。 |
| `num_new_pages` | int 或 None | `None` | 整个批次需要的新 KV 页数。小于 200 时，`auto` 选择 `triton_small_page`；达到 200 或省略此参数时选择 `triton`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | None | 原地写入 out_indices。 |

## triton 后端

- 先填充已有页的剩余位置，再按批次顺序填充新页。910_93 系列可使用多个 program 并行填充同一请求的不同页。
- 已在 arch22、Triton-Ascend 3.6.0 上验证每页 96 和 128 个槽位。

## triton_small_page 后端

200 页这个阈值来自 SGLang 的 NPU 分配器。[SGLang 分配器源码](https://github.com/sgl-project/sglang/blob/fc74f9527cfaaebb0f3ed64237cd8518fa187775/python/sglang/srt/hardware_backend/npu/allocator_npu.py#L57-L74)

每个请求从长度张量读取实际追加的 token 数。页大小和长度类型固定时，不同批大小、追加长度以及空闲页和末尾位置张量的指针偏移均可复用同一份编译结果。已测试每页 96 和 128 个槽位。

## torch_native 后端

- 逐请求计算已有页剩余容量及新增页需求，用 PyTorch arange 和页表索引生成 token 位置。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

pre = torch.tensor([1], device="npu", dtype=torch.int32)
seq = torch.tensor([3], device="npu", dtype=torch.int32)
last = torch.tensor([0], device="npu", dtype=torch.int32)
pages = torch.tensor([4], device="npu", dtype=torch.int32)
out = torch.empty(2, device="npu", dtype=torch.int32)
alloc_extend_indices(pre, seq, last, pages, 16, out, 2, impl="triton")
```
