# deepgemm_mega_moe

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | 不支持 | `deep_gemm` |
| `deep_gemm` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.moe import (
    deepgemm_mega_moe,
    get_deepgemm_mega_moe_buffer,
    transform_weights_for_mega_moe,
)

deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, impl='auto', **kwargs)
get_deepgemm_mega_moe_buffer(group, num_experts, num_max_tokens_per_rank, num_topk,
    hidden, intermediate_hidden, *, num_shared_experts=0, base=None, impl='auto')
transform_weights_for_mega_moe(l1_weights, l2_weights, *, impl='auto')
```

`auto` 在首次调用时加载单独安装的 DeepGEMM-Ascend。

## 功能说明

适用于 MXFP8 激活、FP4 路由专家和可选 FP8 共享专家。先打包权重，再为 EP 组分配工作区，最后按实际行数执行 Dispatch、SwiGLU 和 Combine。每个专家计算 `down(SiLU(gate(x)) * up(x))`。传入 `shared_routed_post_scale` 时，先在 Combine 中按路由权重求和并舍入到 BF16，再缩放并加上未缩放的共享输出。省略参数时沿用后端默认的量化顺序，显式传 1 也会切换计算路径。

## 参数与返回值

E 是全局专家数，L 是本地专家数，T 是当前行数，H 和 I 分别是隐藏和中间维度，K 是每行的路由数。同一进程内的 Tensor 位于同一 NPU。

| 参数 | 类型、形状和约束 |
| --- | --- |
| `group` | 已初始化的 HCCL 进程组。所有 rank 的分配和执行顺序一致 |
| `num_experts`、`num_max_tokens_per_rank`、`num_topk` | E 能被进程组大小整除。每个 rank 的容量为正，0 ≤ T ≤ 容量，1 ≤ K ≤ 32 |
| `hidden`、`intermediate_hidden`、`num_shared_experts` | H 是 512 的正倍数。I 为 256 的倍数且不小于 512。共享专家数为 0（默认）、1 或 2 |
| `base` | 默认空。复用同组、容量足够的现有工作区，依次使用各视图并重新填写输入 |
| `l1_weights`、`l2_weights` | 打包前分别为 gate/up 和 down 的连续 `(权重, scale)` 对。路由权重为 int8 `[L,2I,H/2]` 和 `[L,H,I/2]`，每字节两个 E2M1。单个共享专家为 E4M3 `[2I,H]` 和 `[H,I]` |
| scale | int16，每项两个 E8M0，沿逻辑输入维度每 32 个值一个比例，最后一维为逻辑宽度除以 64 |
| `sym_buffer` | DeepGEMM 工作区。填入 `x` 的 E4M3 激活、`x_sf` 的配对比例、`topk_idx` 的 int64 ID、`topk_weights` 的 FP32 权重，后两者有效区域为 `[T,K]` |
| `y` | 调用方分配的连续 BF16 或 FP32 `[T,H]`，原地写入 |
| `impl`、`**kwargs` | 默认 `auto`。可选参数原样传给后端，包括已打包的 `shared_l1_weights` 和 `shared_l2_weights`、浮点 `shared_routed_post_scale`、布尔 `low_latency` 和整数 `num_ai_cores` |
| 返回值 | 权重转换返回两个打包后的参数对，分配返回 `SymmBuffer`，执行返回 `None` |

## deep_gemm

首次分配是集合操作，应在捕图前执行。所有 rank 统一选择模式和缩放参数。`low_latency=False` 选择通用路径。低延迟模式要求每个 rank 最多 4,096 行，且同一 token 内专家 ID 不重复。重复路由使用通用模式。`shared_routed_post_scale` 要求提供共享权重且 K < 32，因共享输出占用一位掩码。空 rank 也要用形状为 `[0,H]` 的 `y` 参与调用。等待所有调用和图回放完成后再执行 `buf.destroy()`。CANN 工作区和打包后的权重不能在此接口复用。

## 调用示例

从仓库根目录运行[完整示例](../../../../../tests/python/operators/moe/deepgemm_mega_moe_worker.py)。示例构造确定性权重与路由，使用 `auto`，检查 BF16 输出并释放工作区。

```bash
torchrun --standalone --nproc-per-node=1 tests/python/operators/moe/deepgemm_mega_moe_worker.py
```
