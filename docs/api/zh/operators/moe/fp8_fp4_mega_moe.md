# fp8_fp4_mega_moe

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer, *,
    shared_l1_weights, shared_l2_weights,
    activation_clamp=None, shared_routed_post_scale=None,
    num_ai_cores=None, impl="auto",
)
```

## 功能说明

默认路径可单独安装 [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend)。
在 arch35 上，`auto` 调用 `deep_gemm.fp8_fp4_mega_moe` 并设置 `low_latency=True`。
单机 EP8 内核分发 FP8 输入，计算 FP4 路由专家和一个 FP8 共享专家，再合并输出。
请使用同一个 DeepGEMM 包转换权重和创建对称缓冲区。
[get_symm_buffer_for_mega_moe](get_symm_buffer_for_mega_moe.md) 返回的缓冲区布局不同。

[官方版本 fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
要求 32 个 AI Core，在 FP8 重新量化前应用路由权重。使用该版本时请将两个扩展参数保留为 `None`。
封装只转发显式指定的扩展参数。后端不支持时会抛出 `TypeError`。

## 参数

所有张量需连续且位于同一张 NPU 上。T 为本卡行数。隐藏维度 H 必须是 512 的倍数，
中间维度 I 至少为 512 且是 256 的倍数。K 为每行路由槽位数，取值 1–32，开启后缩放时最多为 31。
下方 EP8 示例使用 H=5120、I=2304、K=6，每个 rank 有 48 个路由专家。

| 参数 | 类型 | 含义及约束 |
| --- | --- | --- |
| `y` | Tensor | 可写的 BF16 或 FP32 张量 [T,H]。T 不超过缓冲区容量和 4096。 |
| `l1_weights`、`l2_weights` | 张量对 | 转换后的路由专家 gate/up [E,2I,H] 和 down [E,H,I]。E 为本卡专家数。FP4 用 int8 打包，缩放因子用 int16 打包。 |
| `sym_buffer` | deep_gemm.SymmBuffer | 填写前 T 行的 FP8 E4M3 x [T,H]、int16 x_sf [T,H/64]、int64 topk_idx [T,K] 和 FP32 topk_weights [T,K]。全局专家 ID 取值为 [0, 8E)，-1 表示跳过该槽位。同一行有效 ID 不可重复。 |
| `shared_l1_weights`、`shared_l2_weights` | 张量对 | 转换后的单个共享专家 gate/up [2I,H] 和 down [H,I]。权重为 FP8 E4M3，缩放因子用 int16 打包。 |
| `activation_clamp` | float 或 None | 非负的 SwiGLU 截断值。默认 None 不截断。 |
| `shared_routed_post_scale` | float 或 None | 可选的有限缩放因子，默认 None。 |
| `num_ai_cores` | int 或 None | 正偶数，不超过可用核数和 32。默认 None 自动选择。 |
| `impl` | str | `auto`（默认）或 `deep_gemm`。 |

表中是权重的逻辑形状。使用 `deep_gemm.transform_weights_for_mega_moe` 将每组 gate/up 和 down 权重预先转换一次。
每个 int16 存两个 E8M0 指数，每个指数对应 32 个元素。

## 返回值

| 类型 | 行为 |
| --- | --- |
| None | 合并结果原地写入 `y`。 |

## deep_gemm

[Ascend/sglang #1603](https://github.com/Ascend/sglang/pull/1603) 需要后置加权，
请从本仓库构建[可选的 EP8 wheel](../../../../../python/deep_gemm/README.md#build)。
官方包和此 wheel 都使用 `deep_gemm` 模块名，同一环境只安装一种。

各 rank 按相同顺序创建缓冲区并使用相同的参数。等待流上的操作完成后再调用 `destroy()`。

在支持 `shared_routed_post_scale` 的后端上，Combine 先对路由专家结果加权求和，
舍入到 BF16 后以 FP32 乘缩放因子，最后加上共享专家输出。即使传入 `1.0` 也会选择这个顺序。
省略该参数时沿用后端默认行为。

EP8 实现来自 [501ed15 的 MegaMoE 推理路径](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/501ed15b12bf1fcaf4adbf1fccb9d38f9fc9293e)。
后置加权要把路由权重移到 FP8 舍入之后。Python 层对最终结果再乘系数，
既无法恢复量化丢失的精度，也会误缩放共享专家。只有传入后置缩放因子时才改变计算顺序。

单机 MTE 默认选择网络层 1。仅在 UBMEM 位于第 0 层时设置 `DG_EP8_NETWORK_LAYER_INDEX=0`。
28 核设备的低延迟 MTE 默认启动 20 核，与 EP 规模和路由加权顺序无关。
其他 MTE 场景默认使用全部可用核。显式传入 `num_ai_cores` 时，以指定值为准。

## 示例

```python
from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

fp8_fp4_mega_moe(
    y, gate_up, down, buffer,
    shared_l1_weights=shared_gate_up,
    shared_l2_weights=shared_down,
    activation_clamp=10.0,
    impl="deep_gemm",
)
```

安装 sgl-kernel-npu 和选定的后端后，在后端支持的八卡机器上，从仓库根目录运行[EP8 示例](../../../../../tests/python/operators/moe/fp8_fp4_mega_moe_worker.py)。
示例对照 CPU 参考值逐项检查 BF16 输出。

```bash
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/fp8_fp4_mega_moe_worker.py
```
