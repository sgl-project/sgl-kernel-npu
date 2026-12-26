# o_proj_allreduce

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 仅 A3 | 不支持 |
| `torch_native` | 仅 A3 | 不支持 |

在同一台 A3 主机上使用 2、4、8 或 16 个 TP rank，通信对端之间需要支持 HCCS 直连。两个后端都使用同一个上下文。请安装包含该算子和 HCCL 通道支持的完整 2201 wheel，详见[构建及验证说明](../../../../../csrc/attention/o_proj_allreduce/README.md)。

## 接口

```python
from sgl_kernel_npu.operators.attention import (
    OProjAllReduce,
    o_proj_allreduce,
    pack_o_proj_weight,
)


def o_proj_allreduce(
    x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx, *, impl="auto"
): ...
```

## 说明

打包前可将本地 INT8 权重和 TP 组大小传给 `OProjAllReduce.max_batch_size(weight, world_size)`。返回值为图补齐后的最大行数，权重或 TP 组大小不受支持时返回零。设备和 HCCL 的可用性由 `create` 单独检查。

计算各 rank 的 W8A8 注意力输出投影并求和，返回 BF16 张量 `[M, N]`。调用方无需再次做 TP AllReduce。`impl="auto"` 选择 `ascendc`，在一个内核中完成量化、矩阵乘和蝶形归约。`impl="torch_native"` 用于独立精度对比，先解包权重，再调用 TorchNPU 量化和矩阵乘，最后在 TP 设备通信组上调用 `dist.all_reduce`。归约顺序会影响 BF16 舍入结果。

## 参数及返回值

所有张量放在当前 NPU 上。`packed`、`deq_scale`、`quant_bias` 须连续且首地址按 32 字节对齐。

| 参数 | 约定 |
| --- | --- |
| `x` | BF16 或已量化的 INT8 张量 `[M, K]`，`1 ≤ M ≤ 8`。INT8 输入跳过激活量化。 |
| `packed` | 对本地 INT8 权重 `[K, N]` 调用一次 `pack_o_proj_weight(weight)` 得到的一维张量。K 为 64 的正整数倍且不超过 2048，N 为 256 的正整数倍且不超过 6144。 |
| `dynamic` | `False` 使用静态量化，`True` 使用逐 token 动态量化。 |
| `scale`、`offset` | 静态模式分别传入一个 FP32 激活缩放系数的倒数和一个 FP32 偏移量。动态 INT8 输入的 `scale` 为 FP32 `[M]`。动态 BF16 输入的 `scale` 和动态模式的 `offset` 各传一个 FP32 占位值。 |
| `deq_scale` | FP32 `[N]`。静态模式传入反量化系数，动态模式传入逐通道权重缩放系数。 |
| `quant_bias` | INT32 `[N]`。仅静态模式下的 rank 0 加上该修正量。 |
| `ctx` | 各 rank 设置当前 NPU 后共同调用 `OProjAllReduce.create(tp_cpu_group, tp_device_group)` 创建。两个通信组的成员和顺序须相同。若返回 `None`，所有 rank 都应沿用原有 TP 路径。 |

各 rank 应在单条流上按相同顺序提交形状、量化模式、后端一致的调用。切换流捕获图前调用 `ctx.reset_stream()`。释放所有引用该上下文的图后，各 rank 共同调用 `ctx.close()`，再销毁通信组。集合通信开始后，发生异常应直接上报。

## 示例

保存为 `example.py`，在单机上执行 `torchrun --standalone --nproc-per-node=2 example.py`。

```python
import os

import torch
import torch.distributed as dist
import torch_npu

from sgl_kernel_npu.operators.attention import (
    OProjAllReduce,
    o_proj_allreduce,
    pack_o_proj_weight,
)

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("gloo")
try:
    tp_cpu_group = dist.group.WORLD
    tp_device_group = dist.new_group(backend="hccl")
    ctx = OProjAllReduce.create(tp_cpu_group, tp_device_group)
    if ctx is None:
        raise RuntimeError("A3 o_proj_allreduce is unavailable")
    try:
        weight = torch.ones((64, 256), dtype=torch.int8, device="npu")
        packed = pack_o_proj_weight(weight)
        x = torch.ones((1, 64), dtype=torch.bfloat16, device="npu")
        scale = torch.ones(1, dtype=torch.float32, device="npu")
        offset = torch.zeros_like(scale)
        deq_scale = torch.ones(256, dtype=torch.float32, device="npu")
        quant_bias = torch.zeros(256, dtype=torch.int32, device="npu")
        args = (x, packed, scale, offset, deq_scale, quant_bias, False, ctx)
        out = o_proj_allreduce(*args)
        ref = o_proj_allreduce(*args, impl="torch_native")
        torch.testing.assert_close(out, ref)
    finally:
        ctx.close()
finally:
    dist.destroy_process_group()
```
