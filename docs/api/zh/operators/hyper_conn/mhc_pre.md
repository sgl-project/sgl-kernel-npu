# mhc_pre

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 选择 `triton`，不回退。所有 Tensor 参数必须位于同一 NPU 设备。

## 函数原型

```python
from sgl_kernel_npu.operators.hyper_conn import mhc_pre

def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    eps_outside_sqrt: bool = False,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
```

## 功能说明

实现 SGLang 的 `mhc_pre` 语义，面向 ERNIE 5.5 Flash 与 DeepSeek V4 风格的 mHC pre-mixing，并支持可选的融合输入 RMSNorm。设 `T` 为 Token 数、`n = hc_mult` 为残差流数量、`D` 为 Hidden Size、`K = n * D`、`M = n * (2 + n)`：

```text
flat     = residual.reshape(T, K).float()
mean_sq  = mean(flat * flat, dim=-1)
rms      = 1 / (sqrt(mean_sq) + rms_eps)     # eps_outside_sqrt=True
rms      = rsqrt(mean_sq + rms_eps)          # eps_outside_sqrt=False
mixes    = (flat @ fn.T) * rms               # FP32 [T, M]
pre      = sigmoid(mixes[:, :n] * hc_scale[0] + hc_base[:n]) + hc_pre_eps
post     = hc_post_mult_value * sigmoid(mixes[:, n:2n] * hc_scale[1] + hc_base[n:2n])
comb     = mixes[:, 2n:].view(T, n, n) * hc_scale[2] + hc_base[2n:].view(n, n)
comb     = comb.softmax(-1) + hc_sinkhorn_eps
comb     = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
重复 sinkhorn_repeat - 1 轮：
    comb = comb / (comb.sum(-1, keepdim=True) + hc_sinkhorn_eps)
    comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
li       = sum_n pre[t, n] * residual[t, n]   # FP32 累加
if norm_weight is not None:
    li = li.to(bf16).float()
    li = (li * rsqrt(mean(li * li) + norm_eps) * norm_weight.to(bf16).float()).to(bf16)
else:
    li = li.to(bf16)
```

与 `mhc_pre_sinkhorn` 相比，本算子的 post 乘法系数可配置，`eps_outside_sqrt` 区分 `1 / (sqrt(mean_sq) + rms_eps)`（`True`，ERNIE 5.5 Flash）与 `rsqrt(mean_sq + rms_eps)`（`False`，DeepSeek V4），并可融合输入 RMSNorm。融合归一化路径先将加权求和结果舍入到 BF16，再以其 RMS 统计量以及舍入到 BF16 的 norm weight 计算，与 SGLang `mhc_pre_big_fuse_with_norm_tilelang` 的参考语义一致。

## 参数与返回值

下表描述公开调用约定与校验要求。

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `residual` | `torch.Tensor` | `[T, n, D]` | `torch.bfloat16` | 必填 | NPU 上的连续残差流，要求 `1 <= n <= 64`、`D >= 1`、`T >= 0`。 |
| `fn` | `torch.Tensor` | `[n * (2 + n), n * D]` | `torch.float32` | 必填 | 连续投影矩阵，与 `residual` 位于同一设备。 |
| `hc_scale` | `torch.Tensor` | `[3]` | `torch.float32` | 必填 | 连续，pre、post、comb 投影的缩放系数，与 `residual` 位于同一设备。 |
| `hc_base` | `torch.Tensor` | `[n * (2 + n)]` | `torch.float32` | 必填 | 连续，pre、post、comb 投影的偏置，与 `residual` 位于同一设备。 |
| `rms_eps` | `float` | — | — | 必填 | 有限正数，投影 RMS Epsilon。 |
| `hc_pre_eps` | `float` | — | — | 必填 | 有限非负数，在 pre sigmoid 之后相加。 |
| `hc_sinkhorn_eps` | `float` | — | — | 必填 | 有限非负数，comb softmax 及 Sinkhorn 分母的稳定项。 |
| `hc_post_mult_value` | `float` | — | — | 必填 | 有限系数，在 post sigmoid 之后相乘。 |
| `sinkhorn_repeat` | `int` | — | — | 必填 | 正整数，Sinkhorn 归一化轮数。 |
| `norm_weight` | `torch.Tensor` 或 `None` | `[D]` | `torch.float32`、`torch.bfloat16` | `None` | 仅限关键字参数；可选，同设备上的连续融合 RMSNorm 权重，提供时要求 `norm_eps`。 |
| `norm_eps` | `float` 或 `None` | — | — | `None` | 仅限关键字参数；融合输入 RMSNorm 的有限正 Epsilon。提供 `norm_weight` 时必填；未提供权重时若传入也会校验。 |
| `eps_outside_sqrt` | `bool` | — | — | `False` | 仅限关键字参数；为 `True` 时 RMS Epsilon 位于根号外。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"triton"`、`"torch_native"`。`auto` 选择 `triton`，不回退。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `post_mix` | `torch.Tensor` | `[T, n, 1]` | `torch.float32` | 新分配的连续 post 流门控，与 `residual` 位于同一 NPU 设备。 |
| `comb_mix` | `torch.Tensor` | `[T, n, n]` | `torch.float32` | 新分配的连续 Sinkhorn 归一化残差混合矩阵，与 `residual` 位于同一设备。 |
| `layer_input` | `torch.Tensor` | `[T, D]` | `torch.bfloat16` | 新分配的连续加权残差流输出（可选归一化），与 `residual` 位于同一设备。 |

输入不会被修改。`T == 0` 时返回形状、dtype、设备匹配的空 Tensor，元数据仍会校验。

校验会在任何后端执行前拒绝非 Tensor 输入、错误的 dtype/维度/形状、非 NPU 或不一致设备、非连续 Tensor、`n` 超出 1 到 64、非有限或越界的 epsilon/系数、非正或非整数 `sinkhorn_repeat`、非 bool 的 `eps_outside_sqrt`，以及提供 `norm_weight` 但缺少 `norm_eps` 的情况，并抛出清晰的 `TypeError` 或 `ValueError`。

## triton 后端

所有 Kernel 使用 FP32 运算并关闭 FP 融合（`enable_fp_fusion=False`）；`T == 0` 在启动 Kernel 前直接返回。

- **单 Kernel 融合路径（`m_pad <= _MAX_PROJ_M_BLOCK`，即 `n <= 21`；`grid_m == 1`）**：每个 Token 一个 program，将前 `n` 行（pre）、随后 `n` 行（post）以及 `n * n` 个 comb 行投影到紧凑的寄存器累加器：长度为 `N_PAD` 的 `pre`、`post` 向量与 `[N_PAD, N_PAD]` comb 矩阵。program 按 `BLOCK_K` 沿 `K = n * D` 分块；pre/post 行分块与逐行 comb 分块均不超过 8192 个 FP32 元素的预算，行偏移（`col_load.to(tl.int64) * K` 及 comb 行标量基址）使用 64 位算术。填充列复用最后一个有效列以保持所有 lane 活跃；其结果由门控/Sinkhorn 掩码屏蔽。同一 program 内以 FP32 累加展平行平方和，用 `inv_rms` 归一化累加器后计算 pre/post 门控、comb 矩阵、softmax 与 `sinkhorn_repeat` 轮 Sinkhorn，以及可选融合 RMSNorm 的加权残差流求和。该路径不需要中间 mix/pre GM 缓冲或暂存分配；`grid_m == 1` 时所有 `T >= 1` 均走此单 Kernel 融合路径。
- **回退路径（`m_pad > _MAX_PROJ_M_BLOCK`，即 `n > 21`；`grid_m > 1`）**：每次调用两个 Kernel。分块投影 Kernel 使用 `(T, grid_m)` grid、`M_BLOCK <= 512`，使 `M_BLOCK x BLOCK_K` FP32 分块不超过 16384 个元素，并写出归一化 mixes；第二个按 Token 的 Kernel 读取 mix 行并计算门控、Sinkhorn comb 矩阵与层输入流求和。`n = 64` 时 `M_PAD` 可达 8192；投影行基址使用 64 位算术。
- **可选的融合输入 RMSNorm**：`norm_weight` 在 Kernel 内先转换为 BF16 再参与乘法，保持原有 BF16 舍入语义并省去主机侧转换与临时张量。`BLOCK_D` 的取值使存活的 `N_PAD x BLOCK_D` 分块不超过 16384 个 FP32 元素的预算。当 `D <= BLOCK_D` 时，单分块路径将 BF16 舍入后的加权流和保留在寄存器中，只写出一次归一化结果；`D` 更大时，第一遍写出 BF16 舍入后的和并在寄存器中累加其平方和，第二遍重读后乘以 `rsqrt(sum_sq / D + norm_eps)` 与 BF16 舍入后的权重，写出最终 BF16 结果。未提供 `norm_weight` 时只执行一次加权求和。

标量 epsilon 与 post 系数为运行时 Kernel 参数（`do_not_specialize`）；`hc_mult`/`M`、`hidden`/`D`、`sinkhorn_repeat` 以及派生的 Tile 尺寸参与 Kernel 特化。本实现不承诺 `mhc_pre` 支持 Graph Replay。

## torch_native 后端

独立的全 Tensor 化 FP32 PyTorch 参考实现，与上述公式一致；不调用 Triton Kernel，也不作为自动生产或 Graph 回退路径。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_pre

T, N, D = 4, 4, 4096
residual = torch.randn(T, N, D, dtype=torch.bfloat16, device="npu")
fn = torch.randn(N * (2 + N), N * D, dtype=torch.float32, device="npu") / (N * D) ** 0.5
hc_scale = torch.ones(3, dtype=torch.float32, device="npu")
hc_base = torch.zeros(N * (2 + N), dtype=torch.float32, device="npu")
norm_weight = torch.ones(D, dtype=torch.bfloat16, device="npu")
post_mix, comb_mix, layer_input = mhc_pre(
    residual, fn, hc_scale, hc_base,
    rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6,
    hc_post_mult_value=2.0, sinkhorn_repeat=20,
    norm_weight=norm_weight, norm_eps=1e-6,
    eps_outside_sqrt=True,
    impl="auto",  # 默认 auto，使用 Triton
)
```
