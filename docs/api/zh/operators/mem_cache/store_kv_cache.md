# store_kv_cache

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

`impl="auto"` 在 arch35 上优先使用 `tilelang`（TileLang-Ascend 工具链就绪时），TileLang 不可用或被 `SGL_NPU_DISABLE_TILELANG=1` 禁用时回退到 `torch_native`。在 arch22 上所有实现均抛出 `UnsupportedGenerationError`。测试要求 arch35 与 CANN 9.3.x。

## 函数签名

```python
from sgl_kernel_npu.operators.mem_cache import store_kv_cache


def store_kv_cache(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
    impl="auto",
):
    ...
```

## 功能描述

将 BF16 源行量化后写入分页 KV 缓存。支持 DSV4.1 的三种缓存格式：主/SWA `e4m3 + ue8m0`、主缓存 `e2m1 + e4m3` 和索引缓存 `e2m1 + ue8m0`。`slot_mapping` 中的 `-1` 表示跳过该行；可选 SWA 参数按滑动窗口尾部调度和 CP all-gather rank 顺序选择物理源行。

不传 `layout` 时从 `kv_cache` 的 dtype/shape 推断布局，也可显式传入 `KVCacheFormat`。原地更新选中缓存槽位，返回 `None`。

## 参数与返回值

所有张量须位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `kv` | Tensor | 必填 | BF16 源行 `[kv_rows, ..., num_elements]`，尾部维度展平为一个缓存 token。 |
| `kv_cache` | Tensor | 必填 | 可写 uint8 分页缓存 `[num_blocks, block_size, 1, bytes_per_token]`，token 宽由布局决定。 |
| `slot_mapping` | Tensor | 必填 | 连续 int32 `[n]` 目标槽号，`-1` 跳过对应行。 |
| `layout` | KVCacheFormat | `None` | 可选显式缓存布局；省略时从 `kv_cache` 推断。 |
| `swa_cu_seqlens` | Tensor | `None` | 可选连续 int32 `[num_seqs + 1]`，SWA 尾部调度的查询边界。 |
| `swa_row_mapping` | Tensor | `None` | 可选连续 int32 `[n]`，将逻辑查询行映射到 CP rank 顺序中的物理 KV 行；需同时提供 `swa_cu_seqlens`。 |
| `impl` | str | `"auto"` | 仅限关键字传参；可选 `auto`、`tilelang`、`torch_native`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | None | 原地写入选中的缓存槽位。 |

## tilelang 后端

- 仅支持 arch35，按缓存布局生成 SimdVF 量化与分散写入内核。
- 显式 `impl="tilelang"` 在 arch22 上报 `UnsupportedGenerationError`，工具链不可用时报 `RuntimeError`。
- 对无法推断或与缓存不匹配的布局/元数据抛出 `ValueError`。

## torch_native 后端

- 纯 PyTorch 参考实现，不依赖 `tile_kernels`，仅支持 arch35，可用于精度和性能对比。
- 支持相同的三种缓存布局与 SWA 语义；元数据错误时抛出 `ValueError`。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    V41_FORMAT,
    alloc_kv_cache,
)
from sgl_kernel_npu.operators.mem_cache import store_kv_cache

kv = torch.randn(4, 512, device="npu", dtype=torch.bfloat16)
cache = alloc_kv_cache(V41_FORMAT, 2, 64, device="npu")
slots = torch.tensor([0, 1, -1, 64], device="npu", dtype=torch.int32)
store_kv_cache(kv, cache, slots, layout=V41_FORMAT)
```
