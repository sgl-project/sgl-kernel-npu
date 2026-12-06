# fake_quant_compressed_kv / fake_quant_compressed_kv_pair

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 接口签名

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

`auto` 默认路由至 `triton` 实现；`torch_native` 为独立 PyTorch 精度参考实现。

## 功能说明

对 QSA 压缩 KV 张量执行每 16 元素一组、E4M3FN 缩放的 FP4 E2M1 往返伪量化（round-to-nearest-even）：

1. 按尾维每 16 个元素分组，计算 `scale = clamp(amax / 6.0, 2**-9, 448.0)` 并舍入到 `float8_e4m3fn`。
2. 将 `clamp(x / scale, -6.0, 6.0)` 按就近偶舍入映射至 FP4 E2M1 网格，并反缩放回输入数据类型（`bfloat16` 或 `float16`）。
3. `fake_quant_compressed_kv_pair(k, v)` 将 K 与 V 两次伪量化融合为单次 Triton AIV kernel 启动（要求 `k`、`v` 为同 dtype、同行数的 2D 张量）。

## 参数说明

- `x` (`torch.Tensor`)：输入张量（`bfloat16` 或 `float16`），最后一维需被 `16` 整除。
- `k`, `v` (`torch.Tensor`)：2D 输入张量（`[N, Dk]`、`[N, Dv]`），同为 `bfloat16` 或 `float16` 且最后一维均需被 `16` 整除。
- `impl` (`str`，默认 `"auto"`)：后端实现（`"auto"`、`"triton"` 或 `"torch_native"`）。

## 返回值

- `fake_quant_compressed_kv`：与 `x` 同 shape、同 dtype 的张量。
- `fake_quant_compressed_kv_pair`：元组 `(k_out, v_out)`，与 `(k, v)` 同 shape、同 dtype。
