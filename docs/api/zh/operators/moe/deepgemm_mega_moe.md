# DeepGEMM MegaMoE

以下两个接口在 Ascend 950（ARCH35）上配套使用。[CANN MegaMoE](mega_moe.md) 的缓冲区和权重布局与这里不同，原有默认实现保持不变。

## 硬件支持

| 实现 | ARCH22 | ARCH35（Ascend 950） |
| --- | --- | --- |
| `auto`、`deep_gemm` | 不支持 | 已注册，待真机验证 |
| `deep_gemm_pod` | 不支持 | 已注册，待真机验证 |

## 函数签名

```text
sgl_kernel_npu.operators.moe.get_deepgemm_mega_moe_buffer(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    *, impl="auto", **kwargs
)
sgl_kernel_npu.operators.moe.deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, impl="auto", **kwargs)
```

## deep_gemm

默认的 `auto` 会选择 `deep_gemm`。请从匹配 CANN 版本和 CPU 架构的 Ascend 950 发布压缩包中安装独立的 `sgl-deepgemm-ascend` wheel。同一环境中只安装一个提供 `deep_gemm` 的包。以下两种构建均配套 PyTorch 2.13.0 和 TileLang 0.1.15。

| CANN | wheel 版本后缀 | 算子范围 |
| --- | --- | --- |
| 9.2.0 | `.torch2.13.0.cann92.nosyrk` | 仅移除 `batched_syrk` |
| 9.3.0.P250 | `.torch2.13.0.full` | 完整接口 |

即使只调用 MegaMoE，完整包也会在导入时加载 `aclnnGemmSyrk`。CANN 9.2 缺少该符号。两个版本都包含 MegaMoE、MegaGate、MegaMHC、GEMM、Einsum、分页 MQA 和实验投影。本文的两个封装只负责 MegaMoE。

## deep_gemm_pod

使用 `impl="deep_gemm_pod"` 显式选择[上游 POD 包](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/docs/megamoe-pod-inference.md)，允许与完整版 DeepGEMM 共存。所有 rank 创建缓冲区、创建视图和执行计算时应选择同一实现。两个接口都不会自动切换后端。

## 参数和返回值

A8W4 示例使用连续的 NPU 张量。`E` 为全局专家数，`L` 为本卡专家数，`T` 为 token 数，`K` 为每个 token 选择的专家数，`H` 为隐藏维度，`I` 为专家中间维度。

| 参数 | 默认值 | 类型和约束 |
| --- | --- | --- |
| `group` | 必填 | 已初始化的 HCCL 通信组，`E` 能被组大小整除 |
| `num_experts`、`num_max_tokens_per_rank`、`num_topk` | 必填 | 正整数，分别为 `E`、不小于 `T` 的本卡容量和 `K` |
| `hidden`、`intermediate_hidden` | 必填 | 正整数 `H` 和 `I`，满足后端布局要求 |
| `num_shared_experts`、`base` | `0`、`None` | 本地共享专家数量，以及可选的同组同后端缓冲区 |
| `y` | 必填 | 示例使用预分配的 BF16 输出 `[T,H]` |
| `l1_weights`、`l2_weights` | 必填 | 转换后的路由专家权重对。转换前 int8 打包的 FP4 张量形状为 `[L,2I,H/2]` 和 `[L,H,I/2]` |
| `sym_buffer` | 必填 | 当前后端创建的有效缓冲区 |
| `shared_l1_weights`、`shared_l2_weights` | `None` | 转换后的共享专家权重对。单个 FP8 共享专家转换前形状为 `[2I,H]` 和 `[H,I]` |
| `low_latency`、`shared_routed_post_scale` | `None` | 可选布尔值和有限浮点数。后置加权要求带共享专家的 A8W4，且未融合 RMSNorm |
| `impl`、`**kwargs` | `"auto"`、空 | 仅限关键字的实现选择及透传给后端的参数 |

| 调用 | 返回值 |
| --- | --- |
| `get_deepgemm_mega_moe_buffer` | 调用方管理的原生 `SymmBuffer` |
| `deepgemm_mega_moe` | `None`，结果原地写入 `y` |

启用后置加权时，Combine 对有效路由专家输出加权求和，舍入到 BF16 后乘传入的系数，再加共享专家输出。各权重矩阵的 int16 缩放因子张量保留前面的维度，最后一维每 64 个逻辑输入列对应一个元素。

## 创建缓冲区和转换权重

在捕图前，由已初始化的 HCCL 专家并行组的所有 rank 按相同顺序调用。依次传入通信组、全局专家数、每卡最大 token 数、每个 token 选择的专家数、隐藏维度和专家中间维度。返回后端原生的 `SymmBuffer`。同一通信组可用 `base=root` 创建兼容的视图。视图共享存储，需串行使用，每次调用前重新填入数据。

加载模型时分别为路由专家和共享专家调用一次 `buf.transform_weights(gate_up, down)`。两个参数都是权重与打包后的缩放因子组成的二元组。下面的 A8W4 示例中，路由专家用 int8 打包 FP4，共享专家使用 FP8 E4M3。每两个 E8M0 缩放因子打包到一个 int16。详见[权重布局及可选参数](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/deep_gemm/mega/inference.py#L194-L267)。

## 执行计算

后端原地写入 `y[T,H]`，返回 `None`。下例需要预先写入 FP8 激活 `x[T,H]`、打包的 int16 缩放因子 `x_sf[T,H/64]`、int64 专家编号 `topk_idx[T,K]` 和 FP32 路由权重 `topk_weights[T,K]`。忽略的路由填 `-1`。低延迟模式下，每卡行数不能超过容量和 4096，每个 token 的有效专家不能重复。传入 `shared_routed_post_scale=1.0` 仍会切换为 Combine 阶段加权。省略该参数时在重新量化前加权。

单机 EP8 只有一层 HCCL 网络时，省略 `low_latency` 即可自动使用 MTE，无需指定网络层。

[当前固定的实现](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/jit_kernels/mega_moe.hpp#L38-L55) 在单机 EP8 且 `low_latency=True` 时，28 核设备使用 MTE，默认最多用 20 核。32 核设备需要 URMA V0 和全部 32 核。所有 rank 的模式和核数必须一致。

## EP8 示例

假设已初始化通信组、准备好权重对和量化输入，并预分配 BF16 输出。服务中应复用缓冲区和转换后的权重。最后一次图回放结束后再同步，依次销毁视图和根缓冲区，最后关闭通信组。后端可能继续在池中保留这块显存。

```python
import torch
from sgl_kernel_npu.operators.moe import (
    deepgemm_mega_moe,
    get_deepgemm_mega_moe_buffer,
)

impl = "deep_gemm"
buf = get_deepgemm_mega_moe_buffer(
    group, num_experts=384, num_max_tokens_per_rank=4096, num_topk=6,
    hidden=5120, intermediate_hidden=2304, num_shared_experts=1, impl=impl,
)
try:
    routed = buf.transform_weights(routed_up, routed_down)
    shared = buf.transform_weights(shared_up, shared_down)
    rows = y.size(0)
    buf.x[:rows].copy_(x_fp8)
    buf.x_sf[:rows].copy_(x_sf)
    buf.topk_idx[:rows].copy_(ids)
    buf.topk_weights[:rows].copy_(weights)
    deepgemm_mega_moe(
        y, *routed, buf, impl=impl,
        shared_l1_weights=shared[0], shared_l2_weights=shared[1],
        shared_routed_post_scale=1.0,
    )
finally:
    torch.npu.synchronize()
    buf.destroy()
```

安装 `sgl-kernel-npu` 和独立 wheel 后，在仓库根目录运行[完整示例](../../../../../tests/python/operators/moe/deepgemm_mega_moe_ep8.py)。脚本将有效路由数从 1 变到 6，给每个路由位置分配不同的权重，逐元素检查系数为 0、1、1.5 时的 BF16 输出。

```bash
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/deepgemm_mega_moe_ep8.py --impl deep_gemm
```

如果安装的是上游独立的 POD 包，Python 示例改用 `impl = "deep_gemm_pod"`，上面的命令改用 `--impl deep_gemm_pod`。
