# deepgemm_mega_moe

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | 不支持 | 支持 |
| `deep_gemm` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.moe import (
    deepgemm_mega_moe,
    get_deepgemm_mega_moe_buffer,
    get_deepgemm_mega_moe_capabilities,
    transform_weights_for_mega_moe,
)

get_deepgemm_mega_moe_capabilities(*, impl='auto')
deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, shared_routed_post_scale=None,
    num_ai_cores=None, impl='auto', **kwargs)
get_deepgemm_mega_moe_buffer(group, num_experts, num_max_tokens_per_rank, num_topk,
    hidden, intermediate_hidden, *, num_shared_experts=0, base=None, impl='auto')
transform_weights_for_mega_moe(l1_weights, l2_weights, *, impl='auto')
```

在 arch35 上，`auto` 选择 `deep_gemm`，首次调用时加载单独安装的 DeepGEMM-Ascend。

## 功能说明

适用于 MXFP8 激活、FP4 路由专家和可选 FP8 共享专家。先打包权重，再为 EP 组分配工作区，最后按实际行数执行 Dispatch、SwiGLU 和 Combine。每个专家计算 `down(SiLU(gate(x)) * up(x))`。传入 `shared_routed_post_scale` 时，先在 Combine 中按路由权重求和并舍入到 BF16，再缩放并加上未缩放的共享输出。省略参数时沿用后端默认的量化顺序，显式传 1 也会切换计算路径。

## 参数与返回值

每个进程使用一张 NPU。T 为本地 token 数，L 为本地路由专家数，S 为所有共享专家合并后的中间层宽度。

| 参数 | 默认值 | 类型、形状与约束 |
| --- | --- | --- |
| `group` | 必填 | 已初始化的 HCCL 通信组。所有 rank 按相同顺序分配工作区并调用算子。 |
| `num_experts` | 必填 | 整数 E，全局路由专家数，须在各 rank 上均分。 |
| `num_max_tokens_per_rank` | 必填 | 正整数，每个 rank 的容量，不小于 T。 |
| `num_topk` | 必填 | 整数 K，取值范围为 `[1,32]`。 |
| `hidden` | 必填 | 整数 H，为 512 的正整数倍。 |
| `intermediate_hidden` | 必填 | 整数 I，为 256 的整数倍且不小于 512。 |
| `num_shared_experts` | `0` | 整数，共享专家数，取 0、1 或 2。 |
| `base` | `None` | 同一通信组内仍有效且容量足够的 `SymmBuffer`。复用时须串行执行并重新填充输入。 |
| `l1_weights`, `l2_weights` | 必填 | gate/up 与 down 两组张量对。打包函数接收下表中的原始张量对，执行函数接收打包后的结果。 |
| `sym_buffer` | 必填 | 有效的 `SymmBuffer`。向 `x` 和 `x_sf` 分别写入 E4M3 激活与成对的缩放因子，向 `topk_idx` 和 `topk_weights` 写入 `[T,K]` 的 int64 ID 和 FP32 权重。 |
| `y` | 必填 | 连续的 BF16 或 FP32 NPU 张量 `[T,H]`，原地写入结果。 |
| `shared_routed_post_scale` | `None` | 浮点数，在加上共享专家输出前缩放路由结果。省略时沿用后端默认行为。 |
| `num_ai_cores` | `None` | 整数，指定启动核数。省略时由后端选择。 |
| `impl` | `"auto"` | 字符串，可选 `auto` 或 `deep_gemm`。 |
| `**kwargs` | 可选 | 可选后端参数包括打包后的共享权重对 `shared_l1_weights` 和 `shared_l2_weights`，以及布尔值 `low_latency`。 |

打包前，每组 `(weight, scale)` 都由同一张 NPU 上的连续张量组成。每个 int8 存放两个 E2M1 权重值，每个 int16 存放两个 E8M0 缩放因子，覆盖 64 个输入通道。

| 专家 | 投影 | 权重类型与形状 | 缩放因子类型与形状 |
| --- | --- | --- | --- |
| 路由 | gate/up | int8 `[L,2I,H/2]` | int16 `[L,2I,H/64]` |
| 路由 | down | int8 `[L,H,I/2]` | int16 `[L,H,I/64]` |
| 共享 | gate/up | E4M3 `[2S,H]` | int16 `[2S,H/64]` |
| 共享 | down | E4M3 `[H,S]` | int16 `[H,S/64]` |

| 函数 | 返回值 |
| --- | --- |
| `get_deepgemm_mega_moe_capabilities` | 命名元组，包含整型核数 `num_cores` 和两个布尔值 `supports_num_ai_cores`、`supports_post_scale`。首次查询前请先选定设备，查询结果按进程缓存。 |
| `get_deepgemm_mega_moe_buffer` | 由调用方管理的 `SymmBuffer` |
| `transform_weights_for_mega_moe` | 打包后的 gate/up 和 down 参数对 |
| `deepgemm_mega_moe` | 返回 `None`，结果原地写入 `y` |

## deep_gemm

首次分配是集合操作，应在捕图前执行。所有 rank 统一选择模式和缩放参数。`low_latency=False` 选择通用路径。低延迟模式要求每个 rank 最多 4,096 行，且同一 token 内专家 ID 不重复。重复路由使用通用模式。`shared_routed_post_scale` 要求提供共享权重且 K < 32，因共享输出占用一位掩码。空 rank 也要用形状为 `[0,H]` 的 `y` 参与调用。等待所有调用和图回放完成后再执行 `buf.destroy()`。CANN 工作区和打包后的权重不能在此接口复用。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators import moe

torch.npu.set_device(0)
caps = moe.get_deepgemm_mega_moe_capabilities(impl="auto")
print(caps.num_cores, caps.supports_post_scale)

def fp4(n, k):
    weights = torch.zeros((48, n, k // 2), dtype=torch.int8, device="npu")
    scales = torch.full((48, n, k // 64), 0x7F7F, dtype=torch.int16, device="npu")
    return weights, scales

gate_up, down = moe.transform_weights_for_mega_moe(
    fp4(4608, 5120), fp4(5120, 2304), impl="deep_gemm"
)
```

从仓库根目录运行[完整示例](../../../../../tests/python/operators/moe/deepgemm_mega_moe_worker.py)。示例构造确定性权重与路由，使用 `auto`，检查 BF16 输出并释放工作区。

```bash
torchrun --standalone --nproc-per-node=1 tests/python/operators/moe/deepgemm_mega_moe_worker.py
```
