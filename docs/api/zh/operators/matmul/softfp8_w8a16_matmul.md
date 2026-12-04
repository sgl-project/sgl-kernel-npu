# softfp8_w8a16_matmul

## 芯片支持

| 实现 | arch22（A2/A3，2201） | arch35（A5，3510） |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 未验证 |

在 arch22（Ascend A2/A3，2201）上，`auto` 默认选择 `ascendc`，不进行静默回退。

## 函数原型

```python
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

def softfp8_w8a16_matmul(mat1, mat2, scale, out_dtype="bf16", *, impl="auto"):
    ...
```

输入采用连续 ND 布局，函数返回新分配的形状为 `[M, N]` 的 BF16 张量。

## 功能说明

计算 BF16 激活与按 `128 x 128` 分块缩放的 Soft-FP8 E4M3FN 权重矩阵乘（FP32 累加）：

$$
\widetilde{W}_{k,n} = \mathrm{bf16}\!\left(\mathrm{fp8\_e4m3fn}(W_{k,n}) \cdot S_{\lfloor k/128 \rfloor, \lfloor n/128 \rfloor}\right), \qquad
Y_{m,n} = \mathrm{bf16}\!\left(\sum_{k=0}^{K-1} X_{m,k}\,\widetilde{W}_{k,n}\right).
$$

权重以原始 FP8 E4M3FN 比特位形式存储在 `uint8` 张量中，计算时先按 `128 x 128` 的 `(K, N)` 分块在 FP32 中应用缩放并转为 BF16，再执行矩阵乘。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `mat1` | Tensor | `[M, K]` | BF16 | 必填 | 连续 ND 激活矩阵；要求 `K >= 1`、`M >= 0`。 |
| `mat2` | Tensor | `[K, N]` | UINT8 | 必填 | 连续 ND 原始 FP8 E4M3FN 权重比特；要求 `N >= 1`。 |
| `scale` | Tensor | `[ceil(K / 128), ceil(N / 128)]` | FP32 | 必填 | 连续 ND 的 `128 x 128` 分块反量化缩放因子。 |
| `out_dtype` | str | — | — | `"bf16"` | 输出数据类型名称；当前仅支持 `"bf16"` 或 `"bfloat16"`。 |
| `impl` | str | — | — | `"auto"` | 仅限关键字。支持 `auto`、`ascendc`、`torch_native`。 |

| 返回值 | 类型 | Shape | Dtype | 副作用 |
| --- | --- | --- | --- | --- |
| 结果 | Tensor | `[M, N]` | BF16 | 新分配的连续输出张量。 |

所有输入张量必须位于同一设备且内存连续。`M`、`K`、`N` 需满足 `uint32_t` 范围且 `K >= 1`、`N >= 1`。当 `M == 0` 时返回空张量 `[0, N]`（BF16）。`ascendc` 后端要求运行在 Ascend A2/A3 NPU 上且输入为 ND 存储格式。

## ascendc 后端

Torch adapter 在当前 NPU stream 上调用包内的 CANN/ACLNN 算子。Host tiling 根据 `(M, N, K)` 和设备 AIC 核数选择调度模式与工作区大小，支持 L2 常驻 B-strip 复用、小 M Split-K 以及大 K 分块 B-strip 复用与协作式 AIV 归约。

## torch_native 后端

该实现将 `uint8` 中的 FP8 E4M3FN 比特解码为 FP32，在 FP32 中应用 `128 x 128` 分块缩放并转为 BF16 权重，以 FP32 累加完成矩阵乘后将结果转为 BF16。由于累加顺序与矩阵计算单元不同，可能存在 BF16 精度范围内的微小数值差异。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

m, k, n = 16, 256, 256
x = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
w_u8 = (torch.randn(k, n) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8).to("npu")
scale = (torch.rand((k + 127) // 128, (n + 127) // 128, dtype=torch.float32) + 1e-3).to("npu")

output = softfp8_w8a16_matmul(x, w_u8, scale, impl="ascendc")
reference = softfp8_w8a16_matmul(x, w_u8, scale, impl="torch_native")
torch.testing.assert_close(output, reference, atol=1e-2, rtol=1e-2)
```

## 构建与测试

在仓库根目录（已初始化 `third_party/catlass` 子模块）构建并安装单算子 wheel，然后在 Ascend A2/A3 设备上运行算子测试。

```bash
python3 setup.py --make-clean --arch-version 2201 --ops softfp8_w8a16_matmul \
  --artifact wheel --without-third-party -j 8
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

python3 -m pytest tests/python/operators/matmul/test_softfp8_w8a16_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs
```
