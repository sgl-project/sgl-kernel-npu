# load_paged_kv_cache

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

`impl="auto"` 在 arch35 上优先使用 `tilelang`（TileLang-Ascend 工具链就绪时），TileLang 不可用或被 `SGL_NPU_DISABLE_TILELANG=1` 禁用时回退到 `torch_native`。在 arch22 上所有实现均抛出 `UnsupportedGenerationError`。测试要求 arch35 与 CANN 9.3.x。

## 函数签名

```python
from sgl_kernel_npu.operators.mem_cache import load_paged_kv_cache


def load_paged_kv_cache(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
    impl="auto",
):
    ...
```

## 功能描述

从分页 KV 缓存中按物理块范围加载紧凑输出。`load_segments` 每行描述 `[src_block_id, src_begin, src_end, dst_offset]`；`src_block_id == -1` 的区间输出零，各区间输出范围不得重叠。输出 token 数由 `total_k` 指定。

主/SWA 布局反量化到 BF16 并返回 `KVCacheTensors(quantized_data=None, sf_data=None, bf16_data=...)`；索引布局返回紧凑的量化数据与打包 scale，`bf16_data=None`。对主/SWA 布局可传入预分配的 BF16 `out`，此时结果视图复用该内存；空 segment 不修改 `out`。

## 参数与返回值

所有张量须位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `kv_cache` | Tensor | 必填 | uint8 分页缓存 `[num_blocks, block_size, 1, bytes_per_token]`，token 宽推断布局。 |
| `load_segments` | Tensor | 必填 | 连续 int32 `[num_segments, 4]`，每行为 `[src_block_id, src_begin, src_end, dst_offset]`；`src_block_id == -1` 写零。 |
| `total_k` | int | 必填 | 逻辑输出 token 数，须非负。 |
| `out` | Tensor | `None` | 可选连续 BF16 `[total_k, num_elements]` 预分配输出，仅用于反量化到 BF16 的布局。 |
| `layout` | KVCacheFormat | `None` | 可选显式缓存布局；省略时从 `kv_cache` 推断。 |
| `sf_format` | str | `None` | 可选 `"ue8m0"` 或 `"e4m3"`，仅用于消除推断布局时的歧义。 |
| `impl` | str | `"auto"` | 仅限关键字传参；可选 `auto`、`tilelang`、`torch_native`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | KVCacheTensors | NamedTuple `(quantized_data, sf_data, bf16_data)`；主/SWA 布局填充 `bf16_data`，索引布局填充 `quantized_data` 与 `sf_data`。 |

## tilelang 后端

- 仅支持 arch35，按布局与区间模式生成加载/反量化或拷贝内核。
- 支持 NPU 图捕获与回放（缓存或 segment 原地更新后重放）。
- 显式 `impl="tilelang"` 在 arch22 上报 `UnsupportedGenerationError`，工具链不可用时报 `RuntimeError`。
- 非法元数据（total_k 负数、segment 形状/类型/布局、缓存与 `out` 不匹配等）抛出 `ValueError`。

## torch_native 后端

- 纯 PyTorch 参考实现，不依赖 `tile_kernels`，仅支持 arch35。
- 返回相同的 `KVCacheTensors` 结构，可用于精度和性能对比。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    V41_FORMAT,
    alloc_kv_cache,
)
from sgl_kernel_npu.operators.mem_cache import (
    load_paged_kv_cache,
    store_kv_cache,
)

cache = alloc_kv_cache(V41_FORMAT, 2, 64, device="npu")
kv = torch.randn(4, 512, device="npu", dtype=torch.bfloat16)
slots = torch.tensor([0, 1, 64, 65], device="npu", dtype=torch.int32)
store_kv_cache(kv, cache, slots, layout=V41_FORMAT)
segments = torch.tensor([[0, 0, 4, 0]], device="npu", dtype=torch.int32)
loaded = load_paged_kv_cache(cache, segments, 4, layout=V41_FORMAT)
print(loaded.bf16_data.shape)  # [4, 512]
```
