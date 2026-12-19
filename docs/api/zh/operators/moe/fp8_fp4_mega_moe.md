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

`auto` 选择单独安装的 [DeepGEMM 组件](../../../../../python/deep_gemm/README.md#中文)。
单机 EP8 算子在当前 NPU 流上分发 FP8 输入，执行路由专家的 FP4 和共享专家的 FP8
SwiGLU 计算，然后合并结果。输入存放在 DeepGEMM 对称缓冲区中，
与 [get_symm_buffer_for_mega_moe](get_symm_buffer_for_mega_moe.md) 返回的缓冲区布局不同。

传入有限缩放因子 `s` 时，按槽位顺序对有效路由加权，忽略 ID 为 -1 的槽位。
合并结果为 `shared + s * float32(bfloat16(sum(weight[i] * expert[i])))`。
传入未经整体缩放的路由权重。如果路由阶段已乘缩放因子，传 1.0。
省略该参数时沿用组件原有的加权顺序。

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

所有 rank 按相同顺序创建缓冲区，使用相同的缩放因子和核数。等待流上最后一次操作完成后
再调用 `destroy()`。注册的内存由内存池保留到进程退出。28 核设备的 EP8 后缩放路径默认使用 20 核。
大批量时建议与 28 核对比。

## 示例

```python
from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

fp8_fp4_mega_moe(
    y, gate_up, down, buffer,
    shared_l1_weights=shared_gate_up,
    shared_l2_weights=shared_down,
    activation_clamp=10.0, shared_routed_post_scale=1.5,
    impl="deep_gemm",
)
```

安装组件和本版本的 sgl-kernel-npu 后，从仓库根目录运行[完整示例](../../../../../tests/python/operators/moe/fp8_fp4_mega_moe_worker.py)。
示例创建权重、输入和 HCCL 进程组，验证自动选择和显式指定后端两种方式。
如果本机的 UBMEM 使用第 0 层，先设置 `DG_EP8_NETWORK_LAYER_INDEX=0`。

```bash
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/fp8_fp4_mega_moe_worker.py
```
