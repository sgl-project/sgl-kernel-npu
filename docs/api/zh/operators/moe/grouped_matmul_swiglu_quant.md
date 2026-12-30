# 分组矩阵乘、SwiGLU 和量化融合算子

## 硬件支持

| 实现 | Ascend A2/A3 |
| --- | --- |
| `ascendc` | 支持，需要 CANN 9.2 原生算子 |
| `torch_native` | 支持，用于 eager 参考计算 |

## 函数签名

```python
from sgl_kernel_npu.operators.moe import grouped_matmul_swiglu_quant

grouped_matmul_swiglu_quant(
    x, weight, weight_scale, x_scale, group_list, swiglu_limit=0.0,
    *, weight_assist_matrix=None, impl="auto",
)
```

## 计算公式

设第 `r` 行属于专家 `e`，`j` 是 SwiGLU 前的输出通道索引，
`sx[r]` 为激活 scale，`W` 为解包后的整数权重。

- W8A8 的结果为 `z[r,j] = sx[r] * weight_scale[e,j] * sum_k(x[r,k] * W[e,k,j])`。
- W4A8 先计算 `W_deq[e,k,j] = W[e,k,j] * scale[e,group(k),j]`，再计算
  `z[r,j] = sx[r] * (sum_k((x[r,k] - 8) * W_deq[e,k,j]) + B[e,j])`。
  `B[e,j] = 8 * sum_k(W_deq[e,k,j])` 用于抵消激活偏移。

沿通道维将 `z` 拆为 `gate` 与 `up`。截断阈值为正时，将 `gate` 的上界
限制为 `limit`，将 `up` 限制在 `[-limit, limit]`。计算
`v = silu(gate) * up` 和 `y_scale[r] = max_j(abs(v[r,j])) / 127`，
再将 `v` 除以逐行 scale，经舍入、饱和得到 INT8。

## 参数

所有张量须位于同一 NPU。`R` 为分配的行数，`E` 为权重的专家数，
`N` 为 SwiGLU 前的解包通道宽度。

| 名称 | 数据类型和形状 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `x` | INT8 `[R,K]` | 必填 | ND 激活 |
| `weight` | W8A8 INT8 `[E,K,N]` 或 W4A8 打包 INT32 `[E,K,N/8]` | 必填 | Fractal NZ。原生入口要求 `0 < N <= 10240`，W8A8 的 `N` 按 32 对齐，W4A8 按 64 对齐。 |
| `weight_scale` | W8A8 FP32、FP16 或 BF16 `[E,N]`。W4A8 INT64 `[E,N]` 或 `[E,K_groups,N]`。 | 必填 | W4A8 每个 scale 占一个 64 位无符号字，低 32 位保存 FP32 位模式，高位填零。按位重解释 FP32，分组沿 `K` 连续等分。 |
| `x_scale` | FP32 `[R]` | 必填 | 激活反量化 scale |
| `group_list` | INT64 `[G]` | 必填 | 设备上的专家累计结束位置，单调非减。`G <= E`，末值不超过 `R`。重复位置表示空专家。 |
| `swiglu_limit` | Float | `0.0` | 正值启用截断，零关闭截断。 |
| `weight_assist_matrix` | FP32 `[E,N]` | `None` | W4A8 必须提供补偿矩阵 `B`，W8A8 省略。 |
| `impl` | String | `"auto"` | `auto` 选择 `ascendc`，可显式选用 `torch_native` 参考实现。 |

## 返回值

| 名称 | 数据类型和形状 | 含义 |
| --- | --- | --- |
| `y` | INT8 `[R,N/2]` | 量化后的 SwiGLU 输出 |
| `y_scale` | FP32 `[R]` | 逐行反量化 scale |

累计结束位置之前为有效行。专家列表为空时有效行数为零，其余输出行内容未定义。

## Ascend C

原生实现支持 NPU 图捕获及输入变化后的重放。向量转换用
`CAST_RINT` 依次将 FP32 转为 FP16、将 FP16 转为 INT8。用 `torch_npu`
准备权重时先启用内部格式，再转为 Fractal NZ（格式 29）。W4A8
先将相邻的有符号 INT4 值打包到 INT8 的低、高半字节，转 NZ 后再视作 INT32。

## Torch native

eager 参考实现会回读专家边界。在饱和前按
`floor(v / max(y_scale, 1e-30) + 0.5)` 舍入。
舍入边界附近的整数值可能不同，可比较有效行的反量化结果。

## 示例

安装原生算子后，在仓库根目录运行[共用示例](../../../examples/grouped_matmul_swiglu_quant.py)。

```bash
python docs/api/examples/grouped_matmul_swiglu_quant.py --quant w4a8 --impl ascendc
```
