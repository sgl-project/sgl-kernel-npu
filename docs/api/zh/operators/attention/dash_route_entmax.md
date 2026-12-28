# dash_route_entmax

## 芯片支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 支持 |

`auto` 在全宽且无窗口/相对列的路径且形状约束满足时使用 `triton`，否则使用
`torch_native`。显式请求 `impl="triton"` 且形状不支持时会报错，而不是切换后端。

## 函数原型

```python
from sgl_kernel_npu.operators.attention import dash_route_entmax

def dash_route_entmax(
    *,
    rows,
    scores,
    img,
    has_img,
    base,
    out_idx,
    out_bias,
    W,
    idx_scale,
    prior_floor,
    sigma,
    budget,
    M,
    block_w,
    has_win,
    rel,
    impl="auto",
):
    ...
```

`auto` 优先 `triton`，形状不支持或处于窗口/相对模式时回退 `torch_native`。

## 功能说明

DASH router 尾部，在 `W` 个候选块列上做选择。对 `rows` 行 query，根据分数和
可选图像掩码标记候选块，求解 1.5-entmax 先验，最多保留 `budget` 个块，并将
选中的逻辑块编号和中心化 log-prior 偏置写入输出：

```text
prior = clamp((x - tau) / 2, 0) ** 2
bias  = (log(max(prior, prior_floor)) - mean(log(max(prior, prior_floor)))) / sigma
```

选中的块压缩写入 `out_idx` / `out_bias` 的前部，未使用的槽位以 `-1` / `0`
填充。`has_img` 为 true 且某行图像掩码未留下任何候选时，该行回退为全部远端
候选。Triton 后端仅支持 `has_win == False`、`rel == False`、行宽不超过 `W`
且 `M <= min(block_w, scores.shape[1])`。

## 参数与返回值

| 参数 | 类型 / shape | 说明 |
| --- | --- | --- |
| `rows` | int | 要处理的 query 行数。 |
| `scores` | Tensor `[>=rows, width]`；FP32 | 候选块分数。 |
| `img` | Tensor `[>=rows, width]`；bool/INT8 或 None | 图像候选掩码；`has_img` 为 true 时必需。 |
| `has_img` | bool | 是否应用图像掩码。 |
| `base` | Tensor `[>=rows]`；INT32/INT64 | 窗口模式下每行的起始列；`has_win` 为 false 时不使用。 |
| `out_idx` | Tensor `[>=rows, >=M]`；INT32 | 选中块编号的输出缓冲，原地写入。 |
| `out_bias` | Tensor `[>=rows, >=M]`；FP32 | 偏置输出缓冲，原地写入。 |
| `W` | int | 逻辑块宽度。 |
| `idx_scale` | float | 进入 entmax 前的分数缩放。 |
| `prior_floor` | float | log 内 entmax 先验的下界。 |
| `sigma` | float | 中心化 log-prior 偏置的正分母。 |
| `budget` | int | 硬 top-k 预算，受 `M` 和行宽约束。 |
| `M` | int | 输出槽位数。 |
| `block_w` | int | Triton 使用的行宽，通常为 `next_power_of_2(W)`。 |
| `has_win` | bool | 窗口分数模式；仅 `torch_native` 支持。 |
| `rel` | bool | 相对分数列；仅 `torch_native` 支持。 |
| `impl` | str，仅限关键字，默认 `"auto"` | `auto`、`triton` 或 `torch_native`。 |

算子返回 `None`，原地写入 `out_idx` 和 `out_bias`。

## triton 后端

Ascend Triton kernel 通过有界次数的 argmax 选取 top-M，并在寄存器中求解
1.5-entmax。它写满 `M` 列，形状不支持时在启动前返回，不会产生部分输出。

## torch_native 后端

独立的 torch 实现支持全宽、窗口和相对分数模式，去除填充 top-k 的重复索引，
并为未使用槽位写入 `-1` / `0` 填充，作为精度参考实现。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_route_entmax

rows, W, M = 2, 8, 4
scores = torch.randn(rows, W, device="npu", dtype=torch.float32)
out_idx = torch.empty(rows, M, device="npu", dtype=torch.int32)
out_bias = torch.empty(rows, M, device="npu", dtype=torch.float32)
dash_route_entmax(
    rows=rows,
    scores=scores,
    img=None,
    has_img=False,
    base=torch.zeros(rows, dtype=torch.int32, device="npu"),
    out_idx=out_idx,
    out_bias=out_bias,
    W=W,
    idx_scale=1.0,
    prior_floor=1e-4,
    sigma=1.0,
    budget=3,
    M=M,
    block_w=W,
    has_win=False,
    rel=False,
)
```
