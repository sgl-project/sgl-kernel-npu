# fake_quant_compressed_kv / fake_quant_compressed_kv_pair

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 签名

`auto` → `triton`。

```python
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

def fake_quant_compressed_kv(x, *, impl="auto"):
    ...

def fake_quant_compressed_kv_pair(k, v, *, impl="auto"):
    ...
```

## 说明

对 QSA 压缩 KV 张量执行每 16 元素一组、E4M3FN 缩放的 FP4 E2M1 往返伪量化（严格 IEEE 就近偶舍入）：

1. 按尾维每 16 个元素分组，计算 `scale = clamp(amax / 6.0, 2**-9, 448.0)` 并舍入到 `float8_e4m3fn`。
2. 将 `clamp(x / scale, -6.0, 6.0)` 按就近偶舍入映射至 FP4 E2M1 网格，并反缩放回输入数据类型（`bfloat16`、`float16` 或 `float32`）。
3. `fake_quant_compressed_kv_pair(k, v)` 将同设备、同数据类型的 K 与 V 伪量化融合为单次 Triton AIV kernel 启动。

输入张量不修改；空张量返回同形状、同类型的空输出。

## 参数与返回值

### fake_quant_compressed_kv

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `x` | Tensor | `[..., D]`, BF16/FP16/FP32 | 必填 | NPU；`ndim >= 1` 且 `D % 16 == 0`；非连续输入在启动前转为连续。 |
| `impl` | str | — | `"auto"` | 仅关键字参数：`auto`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | 与 `x` 相同 | 与 `x` 相同 | 输入设备；新分配的连续张量。 |

### fake_quant_compressed_kv_pair

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `k` | Tensor | `[..., Dk]`, BF16/FP16/FP32 | 必填 | NPU；`ndim >= 1` 且 `Dk % 16 == 0`；非连续输入在启动前转为连续。 |
| `v` | Tensor | `[..., Dv]`, 与 `k` 同类型 | 必填 | 与 `k` 同设备同类型；`ndim >= 1` 且 `Dv % 16 == 0`；非连续输入在启动前转为连续。 |
| `impl` | str | — | `"auto"` | 仅关键字参数：`auto`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `(k_out, v_out)` | tuple[Tensor, Tensor] | 与 `(k, v)` 相同 | 与 `(k, v)` 相同 | 输入设备；新分配的连续张量。 |

## triton 后端

默认实现。启动前校验设备、数据类型、维度以及末维 16 整除约束，在单次向量核上限的 AIV kernel 启动中完成比特精确的 IEEE 就近偶舍入 E4M3FN 缩放与 FP4 E2M1 伪量化（含 K+V 融合）。支持 ACL Graph 捕获与重放且无 Host 同步。

## torch_native 后端

独立 PyTorch 参考实现，仅用于图外精度校验（为兼容 arch22 在 CPU 上完成 `float8_e4m3fn` 缩放舍入并将结果返回至输入设备），通过 `impl="torch_native"` 显式选择。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

k = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
v = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
k_single = fake_quant_compressed_kv(k, impl="auto")
k_out, v_out = fake_quant_compressed_kv_pair(k, v, impl="auto")
```
