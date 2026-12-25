# DCP AIV Q 收集与输出归并

## 硬件支持

| 实现 | arch22（A2） | arch22（A3） | arch35（A5） |
| --- | --- | --- | --- |
| `ascendc` | 不支持 | 支持 | 不支持 |
| `torch_native` | 未验证 | 支持 | 未验证 |

原生实现要求同机至少两张 Ascend910_93，通信组内的设备须能通过 HCCL 直接访问对端窗口。所有 rank 执行相同的算子顺序和查询行数。`auto` 默认选择 `ascendc`。

已在 Ascend910_9362、CANN 9.2.0、PyTorch/torch_npu 2.13.0 上验证；其他 CANN 版本尚未验证。

## 签名

```python
from sgl_kernel_npu.operators.attention import (
    DcpAivContext, dcp_aiv_gather_q, dcp_aiv_output_reduce,
)

DcpAivContext(process_group=None, capacity=32, *, heads_per_rank=16)
context.initialize()
dcp_aiv_gather_q(q_nope, q_rope, context, *, impl="auto")
dcp_aiv_output_reduce(output, maxima, sums, context, *, impl="auto")
context.close()
```

所有 rank 必须使用相同的 `capacity` 和 `heads_per_rank`。初始化会在原通信组上检查配置和实际窗口大小，配置不一致时抛出 `RuntimeError`。

## 功能

Q 收集拼接每个 rank 的 H 个 Q head，每个查询内按 rank 排列。输出归并交换局部注意力结果。对于来自 rank `r` 的结果，令 `ell_r = maxima_r + log(sums_r)`、`w_r = softmax(ell)_r`，计算 `sum_r(w_r * output_r)`。使用 FP32 累加、返回 BF16，每个目标 rank 保留自己的 H 个 head。注意力归并公式不变。

## 参数与返回值

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `process_group` | 通信组或 `None` | 同机的 DCP 组，至少两个 rank。`None` 表示 WORLD。初始化前设置当前 NPU。 |
| `capacity` | 正整数 | 临时区分块行数，默认 32，不限制 batch 大小。更大的运行时 `N` 由算子分块处理。 |
| `heads_per_rank` | 正整数 | 用于分配临时区的每卡头数，默认 16。实际头数 H 取自输入，所有 rank 必须一致。每个窗口槽至少须容纳一整行。 |
| `q_nope` | BF16 `[N,H,512]` | 最内层 stride 为 1；token/head stride 和地址按 32 字节对齐。 |
| `q_rope` | BF16 `[N,H,64]` | 同设备、相同对齐要求；支持连续、打包切片和 head-major Q 视图。 |
| `output` | 连续 BF16 `[N,H*peers,512]` | 局部结果，目标 head 按 rank 分组。 |
| `maxima`、`sums` | 连续 FP32 `[N,H*peers]` | 对应的局部 softmax 统计量。 |
| `context` | `DcpAivContext` | 原生后端要求在输入设备上初始化。 |
| `impl` | `str` | `auto`、`ascendc` 或 `torch_native`，默认 `auto`。 |

Q 收集返回连续 BF16 `[N,H*peers,512]` 和 `[N,H*peers,64]`。输出归并返回连续 BF16 `[N,H,512]`。零查询调用返回空张量，不推进设备同步状态。

| 调用 | 返回值 |
| --- | --- |
| `context.initialize()` | 已初始化的上下文。 |
| `dcp_aiv_gather_q(...)` | 两个连续 BF16 Q 收集张量组成的元组。 |
| `dcp_aiv_output_reduce(...)` | 当前 rank 对应 head 的连续 BF16 归并结果。 |
| `context.close()` | `None`。 |

## ascendc 后端

所有 rank 在图捕获前共同初始化，全部调用和图回放结束后共同关闭。上下文持有独立 HCCL 通信域和已映射的跨卡窗口。每次调用通过一个 AIV kernel 完成跨卡写入、同步，以及布局拷贝或加权归并，无 SHMEM 依赖。MC2 初始化生命周期位于图外；每层调用不启动 MC2 server。

连续调用共享设备轮次状态，不同 stream 之间由调用者建立依赖。图回放可以更新输入值，查询行数由各个已捕获的图决定。每个分块内的通信和归并按顺序执行，接口不承诺两者重叠。

## torch_native 后端

独立的 PyTorch 分布式 all-gather 和张量公式。需要上下文的通信组及 rank 信息，不需要原生 `initialize()`。通信组后端须支持输入设备。

## 示例

```python
import os
import torch
import torch.distributed as dist
import torch_npu
from sgl_kernel_npu.operators.attention import (
    DcpAivContext, dcp_aiv_gather_q, dcp_aiv_output_reduce,
)

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("hccl")
context = DcpAivContext(capacity=32).initialize()
try:
    q = torch.randn(17, 16, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(17, 16, 64, device="npu", dtype=torch.bfloat16)
    gathered_q, gathered_rope = dcp_aiv_gather_q(q, rope, context, impl="auto")
    partial = torch.randn_like(gathered_q)
    maxima = torch.zeros(partial.shape[:2], device="npu", dtype=torch.float32)
    merged = dcp_aiv_output_reduce(partial, maxima, torch.ones_like(maxima), context)
    assert merged.shape == q.shape
finally:
    context.close()
    dist.destroy_process_group()
```
