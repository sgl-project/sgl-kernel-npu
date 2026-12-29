# fused_norm_rope_cast_store_kvcache

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

`impl="auto"` 在 arch35 上优先使用 `tilelang`（TileLang-Ascend 工具链就绪时），TileLang 不可用或被 `SGL_NPU_DISABLE_TILELANG=1` 禁用时回退到 `torch_native`。在 arch22 上所有实现均抛出 `UnsupportedGenerationError`。测试要求 arch35 与 CANN 9.3.x。

## 函数签名

```python
from sgl_kernel_npu.operators.mem_cache import (
    CastArgs,
    ContiguousOutArgs,
    KVCacheFormat,
    KVCacheOutArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_cast_store_kvcache,
)


def fused_norm_rope_cast_store_kvcache(
    x,
    norm_args=None,
    rope_args=None,
    cast_args=None,
    out_args=None,
    *,
    impl="auto",
):
    ...
```

可选的 `norm_args`、`rope_args`、`cast_args` 和 `out_args` 为公开导出的结构化参数类型：

- `NormArgs(weight, eps=1e-6)`：RMSNorm 权重 `[head_dim]` BF16 与 epsilon。
- `RopeArgs(positions, cos_sin_cache, rotary_dim, is_neox, offset=None, conjugate=False, round_coefficients=False)`：`positions` 为 `[num_tokens]` INT32/INT64，`cos_sin_cache` 为 `[max_position, rotary_dim]` FP32；`offset=None` 时解析为 `head_dim - rotary_dim`。
- `CastArgs(fmt, num_per_channels, round_sf=True, sf_format="ue8m0", cast_back=False, native_mx_ceil=False)`：`fmt` 为 `e4m3` 或 `e2m1`。
- `ContiguousOutArgs(out=None, sf=None)`：连续输出预分配。
- `KVCacheOutArgs(kv_cache, slot_mapping, out=None, out_stage="transform", layout=None)`：分页缓存写入与可选 BF16 中间结果输出。

## 功能描述

将可选的 RMSNorm、RoPE、FP8/FP4 逐通道量化和分页 KV 缓存写入融合到一次内核调用。每个阶段按 BF16 舍入边界衔接；未提供量化时输出 BF16，提供量化时输出 `(quantized, sf)`，使用 `KVCacheOutArgs` 且未指定 `out` 时只写缓存并返回 `None`。

当 `out_args` 为 `KVCacheOutArgs` 时，要求 `num_heads == 1` 且 `cast_args` 与缓存布局严格匹配；`out_stage` 可为 `norm`、`transform` 或 `cast_back`，其中 `cast_back` 仅支持 `e4m3`。`slot_mapping` 中 `-1` 跳过对应 token，缓存支持主/SWA `e4m3 + ue8m0`、主缓存 `e2m1 + e4m3` 与索引 `e2m1 + ue8m0` 三种布局。

## 参数与返回值

所有张量须位于同一 NPU 设备。`x` 为 BF16 `[num_tokens, num_heads, head_dim]` 或 `[num_tokens, head_dim]`，最后一维连续，head/token stride 为 16 的倍数；`head_dim` 支持 128 或 512，`rotary_dim` 支持 64 或 128 且 `rope_offset + rotary_dim == head_dim`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `x` | Tensor | 必填 | BF16 输入，2D 或 3D，最后一维连续且 head/token stride 为 16 的倍数。 |
| `norm_args` | NormArgs | `None` | 可选 RMSNorm 权重与 epsilon。 |
| `rope_args` | RopeArgs | `None` | 可选 RoPE 位置、cos/sin 缓存与旋转参数。 |
| `cast_args` | CastArgs | `None` | 可选 FP8/FP4 逐通道量化参数。 |
| `out_args` | Tensor / ContiguousOutArgs / KVCacheOutArgs | `None` | 可选预分配输出或分页缓存写入描述。 |
| `impl` | str | `"auto"` | 仅限关键字传参；可选 `auto`、`tilelang`、`torch_native`。 |

量化约束：`e2m1` 支持 `(num_per_channels=16, round_sf=False, sf_format="e4m3")` 或 `(num_per_channels=32, round_sf=True, sf_format="ue8m0")`；`e4m3` 支持 `num_per_channels in (32, 64, 128)`、`sf_format in ("ue8m0", "fp32")`，且 `ue8m0` 要求 `round_sf=True`；`native_mx_ceil` 仅用于 `ue8m0` + `round_sf=True` + 32 元素组；`cast_back` 仅支持 `e4m3`。UE8M0 scale 在 Ascend 平台以 int16 打包返回。

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor / (Tensor, Tensor) / None | 无量化或 `cast_back` 时返回 BF16；稠密量化返回 `(quantized, sf)`；仅缓存写入且未提供 `out` 时返回 `None`。 |

## tilelang 后端

- 仅支持 arch35，将 norm/RoPE/量化/缓存写入融合为单个 SimdVF 内核；输出清零、scale 打包和缓存字节布局与 `store_kv_cache` 共享实现。
- 显式 `impl="tilelang"` 在 arch22 上报 `UnsupportedGenerationError`，工具链不可用时报 `RuntimeError`。
- 对非法输入形状、stride、量化组合、缓存布局或输出元数据抛出 `ValueError`。

## torch_native 后端

- 纯 PyTorch 非融合参考实现，不依赖 `tile_kernels`，仅支持 arch35。
- 支持相同的结构化参数、输出阶段和三种缓存布局，可用于逐算子精度与性能对比。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import (
    CastArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_cast_store_kvcache,
)

n, num_heads, head_dim = 8, 1, 128
x = torch.randn(n, num_heads, head_dim, device="npu", dtype=torch.bfloat16)
weight = torch.randn(head_dim, device="npu", dtype=torch.bfloat16)
positions = torch.arange(n, device="npu", dtype=torch.int32)
cos_sin = torch.randn(64, 64, device="npu", dtype=torch.float32)
out, sf = fused_norm_rope_cast_store_kvcache(
    x,
    NormArgs(weight, eps=1e-6),
    RopeArgs(positions, cos_sin, 64, False),
    CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
    impl="tilelang",
)
print(out.shape, sf.shape)  # [8, 1, 128], [8, 1, 2]
```
