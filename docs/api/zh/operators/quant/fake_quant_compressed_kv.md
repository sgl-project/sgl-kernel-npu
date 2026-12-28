# fake_quant_compressed_kv

## 芯片支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.quant import fake_quant_compressed_kv

def fake_quant_compressed_kv(k, v=None, *, impl="auto"): ...
```

## 功能说明

对 Qwen4 压缩 KV 进行 FP4 伪量化。沿最后一维每 16 个相邻元素一组，K 和 V 各自计算缩放因子。对每组 `x` 计算

```text
s = E4M3FN_RNE(clamp(max(abs(x)) * (1/6), 2^-9, 448))
y = s * E2M1_RNE(clamp(x / s, -6, 6))
```

两次舍入均采用最近偶数舍入。零组输出为零。输出保留原有精度和形状，不生成打包的 FP4 缓存。

## 参数与返回值

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `k` | Tensor | 必填 | 单个输入或键张量。NPU 上形状为 `[..., D]` 的有限 FP16、BF16 或 FP32 张量，D 为 16 的正整数倍，可不连续。 |
| `v` | Tensor 或 None | `None` | 可选的值张量，需满足与 `k` 相同的约束，且设备和数据类型相同。形状可以不同。 |
| `impl` | str | `"auto"` | `auto`, `triton`, `torch_native` |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | Tensor | 当 `v` 为 `None` 时，输出与 `k` 的形状、类型和设备相同。 |
| `(ko, vo)` | tuple[Tensor, Tensor] | 传入值张量时，两个输出分别与 k、v 的形状、类型和设备相同。 |

## triton 后端

使用 FP32 模拟 E4M3FN 缩放因子舍入，按缩放后的 E2M1 分界点选择量化值并反量化。非空的连续 K、V 共用一次核函数启动。非连续输入会先复制为连续布局。

## torch_native 后端

在 arch35 上，PyTorch 将缩放因子直接转换为 E4M3FN，再转回 FP32。在 arch22 上，使用 FP32 模拟 E4M3FN 舍入。使用设备上的 PyTorch 运算逐步计算，按 E2M1 各区间的间距舍入，分别处理 K 和 V。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.quant import fake_quant_compressed_kv

k = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
out = fake_quant_compressed_kv(k, impl="torch_native")
ko, vo = fake_quant_compressed_kv(k, v, impl="triton")
```
