# softfp8_w8a16_grouped_matmul

## 芯片支持

| 实现 | arch22（2201） | arch35（3510） |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 未验证 |

在 arch22（2201）上，`auto` 默认选择 `ascendc`，不进行静默回退。

## 函数原型

```python
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_grouped_matmul

def softfp8_w8a16_grouped_matmul(
    mat1, mat2, scale, group_list, out_dtype="bf16", *, impl="auto"
):
    ...
```

输入采用连续 ND 布局，函数返回新分配的形状为 `[M, N]` 的 BF16 张量。

## 功能说明

沿 token 维度 `M` 执行分组 BF16 激活与按 `128 x 128` 分块缩放的 Soft-FP8 E4M3FN 权重矩阵乘，各专家的累计结束行索引由 `group_list` 指定：

$$
\widetilde{W}_{g,k,n} = \mathrm{bf16}\!\left(\mathrm{fp8\_e4m3fn}(W_{g,k,n}) \cdot S_{g,\lfloor k/128 \rfloor, \lfloor n/128 \rfloor}\right), \qquad
Y_{m,n} = \mathrm{bf16}\!\left(\sum_{k=0}^{K-1} X_{m,k}\,\widetilde{W}_{g,k,n}\right) \quad (m \in [p_{g-1}, p_g)),
$$

其中 $p_{-1} = 0$，$p_g = \text{group\_list}[g]$。空分组（$p_g = p_{g-1}$）会被跳过。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `mat1` | Tensor | `[M, K]` | BF16 | 必填 | 按 `M` 维分组的连续 ND 激活张量；要求 `K >= 1`、`M >= 0`。 |
| `mat2` | Tensor | `[G, K, N]` | UINT8 | 必填 | 连续 ND 原始 FP8 E4M3FN 专家权重比特；要求 `G >= 1`、`N >= 1`。 |
| `scale` | Tensor | `[G, ceil(K / 128), ceil(N / 128)]` | FP32 | 必填 | 连续 ND 逐专家 `128 x 128` 分块反量化缩放因子。 |
| `group_list` | Tensor | `[G]` | INT64 | 必填 | 连续 1D 非递减累计结束行索引张量，满足 `0 <= group_list[0] <= ... <= group_list[G - 1] == M`。 |
| `out_dtype` | str | — | — | `"bf16"` | 输出数据类型名称；当前仅支持 `"bf16"` 或 `"bfloat16"`。 |
| `impl` | str | — | — | `"auto"` | 仅限关键字。支持 `auto`、`ascendc`、`torch_native`。 |

| 返回值 | 类型 | Shape | Dtype | 副作用 |
| --- | --- | --- | --- | --- |
| 结果 | Tensor | `[M, N]` | BF16 | 新分配的连续输出张量。 |

所有输入张量必须位于同一设备且内存连续。`G`、`M`、`K`、`N` 需满足 `uint32_t` 范围且 `G >= 1`、`K >= 1`、`N >= 1`。`group_list` 中的专家前缀和必须单调非递减、位于 `[0, M]` 范围内且末项满足 `group_list[G - 1] == M`（当 `M == 0` 时全为 `0`）。当 `M == 0` 时返回空张量 `[0, N]`（BF16）。`ascendc` 后端要求运行在 arch22（2201）NPU 上且输入为基础（非分形）存储格式（如 `ND`、`NCHW`）。

## ascendc 后端

Torch adapter 在当前 NPU stream 上启动包内的 CANN/ACLNN 算子。Host tiling 根据 `(G, M, N, K)` 与设备 AIC 核数选择 B-strip 复用或标准 ping-pong 调度方案及工作区大小。各路径均跳过空专家；其中缓存型 B-strip 复用路径（`G <= 512`）按 token 数降序（LPT）调度活跃专家，标准缓存型 ping-pong 路径（`G <= 512`）按重/轻两桶（`M > 128` 优先于 `0 < M <= 128`）调度，而 `G > 512` 回退路径按组索引顺序遍历。

## torch_native 后端

该实现遍历 `group_list` 中的非空分组，将对应活跃专家的 `uint8` FP8 E4M3FN 权重解码为 FP32，在 FP32 中应用 `128 x 128` 分块缩放并转为 BF16，以 FP32 累加完成分组矩阵乘后写回 BF16 输出。由于累加顺序不同，可能存在 BF16 精度范围内的微小数值差异。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_grouped_matmul

group_sizes = [0, 16, 32, 8]
g, m, k, n = len(group_sizes), sum(group_sizes), 256, 256
x = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
w_u8 = (torch.randn(g, k, n) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8).to("npu")
scale = (torch.rand(g, (k + 127) // 128, (n + 127) // 128, dtype=torch.float32) + 1e-3).to("npu")
group_list = torch.cumsum(torch.tensor(group_sizes, dtype=torch.int64), dim=0).to("npu")

output = softfp8_w8a16_grouped_matmul(x, w_u8, scale, group_list, impl="ascendc")
reference = softfp8_w8a16_grouped_matmul(x, w_u8, scale, group_list, impl="torch_native")
torch.testing.assert_close(output, reference, atol=1e-2, rtol=1e-2)
```

## 构建与测试

在仓库根目录（已初始化 `third_party/catlass` 子模块）构建并安装单算子 wheel，然后在 arch22（2201）设备上运行算子测试。

```bash
python3 setup.py --make-clean --arch-version 2201 --ops softfp8_w8a16_grouped_matmul \
  --artifact wheel --without-third-party -j 8
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

python3 -m pytest tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs
```
