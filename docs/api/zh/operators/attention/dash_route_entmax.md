# dash_route_entmax

## 芯片支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 在无窗口/相对列的路径且形状约束满足时使用 `triton`，否则使用
`torch_native`。显式请求 `impl="triton"` 且形状不支持时会报错，而不是切换
后端。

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
可选图像掩码标记候选块，按缩放后的分数选出 top-`M` 候选，在这 `M` 个值上
求解 1.5-entmax 先验，最多保留 `budget` 个候选，并将选中的逻辑块编号和
中心化 log-prior 偏置写入输出：

```text
y     = (x_topM - max(x_topM)) * 0.5    # x_topM：top-M 候选分数乘以 idx_scale
prior = clamp(y - tau, 0) ** 2             # tau 满足所有候选的 prior 之和为 1
bias  = (log(max(prior, prior_floor)) - mean_kept(log(max(prior, prior_floor)))) / sigma
```

其中 `mean_kept` 只对被候选与 `budget` 条件保留的槽位求平均（支撑集外的
`prior` 为 0，log 内由 `prior_floor` 截断）。选中的块紧凑写入 `out_idx` /
`out_bias` 的前部；未使用的槽位以及从 `M` 到输出缓冲列宽之间的所有列都以
`-1` / `0` 填充。`has_img` 为 true 且某行图像掩码未留下任何候选时，该行回退为全部远端
候选。先选 top-`M` 再算 entmax 的顺序与官方 HF 推理路由
（`modeling_deepseekv2.py` 的 `_infer_route_select` / `configure_dash_inference`，
默认 `DASH_INFER_TOPM=16`）以及 vLLM 的 `DashRouterMath.route_and_select`
一致；训练前向（`dash_attention.py` 的 `DashAttention`）则先在全部候选上
求解 1.5-entmax 再做硬 top-k，因此当 entmax 支撑集大于 `M` 时两者的阈值和
log-prior 偏置会不同。Triton 后端仅支持 `has_win == False` 且 `rel == False`。令
`n = min(block_w, scores.shape[1])`，要求 `n <= W`、`1 <= M <= n` 且 `M` 为
不超过 64 的 2 的幂、`next_power_of_2(n) <= 4096`、`scores`、`out_idx`、
`out_bias`（以及 `has_img` 时的 `img`）最后一维 stride 为 1，且输出缓冲形状为
`[>=rows, >=M]`。不满足这些约束的输入在 `impl="auto"` 下回退 `torch_native`，
显式 `impl="triton"` 则报错。

## 参数与返回值

| 参数 | 类型 / shape | 说明 |
| --- | --- | --- |
| `rows` | int | 要处理的 query 行数。 |
| `scores` | Tensor `[>=rows, width]`；FP32 | 候选块分数。 |
| `img` | Tensor `[>=rows, width]`；bool/INT8 或 None | 图像候选掩码；`has_img` 为 true 时必需。 |
| `has_img` | bool | 是否应用图像掩码。 |
| `base` | Tensor `[>=rows]`；INT32/INT64 | 窗口模式下每行的起始列；`has_win` 为 false 时不使用。 |
| `out_idx` | Tensor `[>=rows, >=M]`；INT32 | 选中块编号的输出缓冲，原地写入；未使用槽位及 `>= M` 的列写为 `-1`。 |
| `out_bias` | Tensor `[>=rows, >=M]`；FP32 | 偏置输出缓冲，原地写入；未使用槽位及 `>= M` 的列写为 `0`。 |
| `W` | int | 逻辑块宽度。 |
| `idx_scale` | float | 进入选择与 entmax 前的候选分数缩放。 |
| `prior_floor` | float | log 内 entmax 先验的下界。 |
| `sigma` | float | 中心化 log-prior 偏置的正分母。 |
| `budget` | int | 作用于 top-M 候选的硬 top-k 预算，受 `M` 和行宽约束。 |
| `M` | int | top-M entmax 候选数，同时也是输出槽位数（整数 `>= 1`）；Triton 要求为不超过 64 的 2 的幂且 `1 <= M <= min(block_w, scores.shape[1])`。 |
| `block_w` | int | Triton 使用的行宽，通常为 `next_power_of_2(W)`。 |
| `has_win` | bool | 窗口分数模式；仅 `torch_native` 支持。 |
| `rel` | bool | 相对分数列；仅 `torch_native` 支持。 |
| `impl` | str，仅限关键字，默认 `"auto"` | `auto`、`triton` 或 `torch_native`。 |

算子返回 `None`，原地写入 `out_idx` 和 `out_bias`。

## triton 后端

Ascend Triton kernel 通过有界次数的 argmax 选取 top-M 候选分数（把已选列和非
候选列置于剩余候选之下），并在寄存器中在候选值上求解 1.5-entmax。它写入前
`M` 列，并把其余列一直到 `out_idx` / `out_bias` 缓冲列宽都填为 `-1` / `0`；
不支持的输入在启动前返回，不会产生部分输出。启动时保持 `ROWS * BLOCK <= 4096`
以适配 A3/CANN 9.2.0、`M=16` 下实测的 UB 预算，补齐后的块宽
`next_power_of_2(n)` 超过 4096 时在编译前拒绝。

## torch_native 后端

独立的 torch 实现支持全宽、窗口和相对分数模式，采用相同的 top-M 选择顺序，
按缩放后的候选分数排序并把非候选置于所有候选之下，去除填充 top-k 的重复索引，
将保留候选紧凑写入前部，并把其余槽位以及一直到输出缓冲列宽的所有剩余列填为
`-1` / `0`，作为精度参考实现。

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
