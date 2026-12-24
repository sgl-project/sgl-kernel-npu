# o_proj_allreduce

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

在 arch22 设备中，两个后端**仅支持 A3**。在同一台主机上使用 2、4、8 或 16 个 TP rank，通信对端之间需要支持 HCCS 直连。请安装包含 `o_proj_allreduce` 和 HCCL 通道支持的 2201 wheel，详见[构建及验证说明](../../../../../csrc/attention/o_proj_allreduce/README.md)。

## 接口

默认值 `impl="auto"` 选择 `ascendc` 后端。

```python
import torch

from sgl_kernel_npu.operators.attention import (
    OProjAllReduce,
    o_proj_allreduce,
    pack_o_proj_weight,
)


def o_proj_allreduce(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    deq_scale: torch.Tensor,
    quant_bias: torch.Tensor,
    dynamic: bool,
    ctx: OProjAllReduce,
    *,
    impl: str = "auto",
) -> torch.Tensor: ...
```

## 说明

打包前可将本地 INT8 权重和 TP 组大小传给 `OProjAllReduce.max_batch_size(weight, world_size)`。返回值为图补齐后的最大行数，权重或 TP 组大小不受支持时返回零。设备和 HCCL 的可用性由 `create` 单独检查。

每个 rank 计算本地 W8A8 注意力输出投影，算子在 TP 组内对各 rank 的投影结果求和。调用方无需再次执行 AllReduce。

对于 BF16 输入，`ascendc` 使用 FP32 计算量化值。`round_even` 表示舍入到最近的整数，距离相同时取偶数。

- **静态量化**（`dynamic=False`）使用 `q = round_even(clamp(x * scale + offset, -128, 127))`，其中 `scale` 为激活缩放系数的倒数。
- **动态量化**（`dynamic=True`）在本地逐行计算 `peak = max(abs(x))` 和 `token_scale = peak / 127`，再计算 `q = round_even(clamp(x * (127 / peak), -127, 127))`。全零行的 `q` 和 `token_scale` 均为零。
- **已量化的 INT8 输入**在两种模式下都跳过量化。动态模式直接使用 `scale` 传入的 `token_scale`。

内核用 INT32 累加 `q @ weight`。静态模式下，仅 rank 0 在反量化前加上 `quant_bias`。随后用 FP32 逐列乘以 `deq_scale`，动态模式还会逐行乘以 `token_scale`。本地投影结果先舍入到 BF16，再参与归约。

## 参数及返回值

所有张量放在当前 NPU 上。`packed`、`deq_scale`、`quant_bias` 须连续且首地址按 32 字节对齐。

| 参数 | 约定 |
| --- | --- |
| `x` | BF16 或已量化的 INT8 张量 `[M, K]`，图补齐后须满足 `1 ≤ M ≤ 8`。INT8 输入跳过激活量化。 |
| `packed` | 对本地 INT8 权重 `[K, N]` 调用一次 `pack_o_proj_weight(weight)` 得到的一维张量。K 为 64 的正整数倍且不超过 2048，N 为 256 的正整数倍且不超过 6144。 |
| `scale`、`offset` | 静态 BF16 输入分别传入一个 FP32 激活缩放系数的倒数和一个 FP32 偏移量。动态 INT8 输入的 `scale` 为逐 token 的 FP32 缩放系数 `[M]`。每个未使用的参数都需传入一个单元素 FP32 占位张量。 |
| `deq_scale` | FP32 `[N]`。静态模式传入反量化系数，动态模式传入逐通道权重缩放系数。 |
| `quant_bias` | INT32 `[N]`。仅静态模式下的 rank 0 加上该修正量。 |
| `dynamic` | 布尔值。`False` 使用静态量化，`True` 使用逐 token 动态量化。 |
| `ctx` | `OProjAllReduce` 上下文。各 rank 设置当前 NPU 后共同调用 `OProjAllReduce.create(tp_cpu_group, tp_device_group)` 创建。两个通信组的成员和顺序须相同。若返回 `None`，所有 rank 都应沿用原有 TP 路径。 |
| `impl` | 仅限关键字传入的字符串。可选 `"auto"`（默认）、`"ascendc"` 或 `"torch_native"`。 |

| 返回值 | 类型和形状 | 说明 |
| --- | --- | --- |
| `out` | BF16 `torch.Tensor`，形状为 `[M, N]` | 每个 rank 在当前 NPU 上得到的 TP 求和结果。 |

各 rank 应在单条流上按相同顺序提交形状、量化模式、后端一致的调用。切换流捕获图前调用 `ctx.reset_stream()`。释放所有引用该上下文的图后，各 rank 共同调用 `ctx.close()`，再销毁通信组。集合通信开始后，发生异常应直接上报。

## ascendc 后端

ACLNN 接口启动一个 AscendC 内核，完成激活量化、输出投影和蝶形 AllReduce。每轮通过共享的 HCCL 窗口交换 BF16 数据，用 FP32 相加，再将结果舍入到 BF16 后进入下一轮。

## torch_native 后端

该后端用于精度对比。它先解包权重，对 BF16 输入调用 `npu_quantize` 或 `npu_dynamic_quant`，再调用 `npu_quant_matmul`，最后在 TP 设备通信组上执行 `dist.all_reduce`。静态 BF16 输入的缩放系数和偏移量会转成 BF16，动态矩阵乘的权重缩放系数也会转成 BF16。这些类型转换和归约顺序可能使结果与 `ascendc` 略有差异。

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
