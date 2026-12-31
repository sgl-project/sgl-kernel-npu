# mHC 前置混合收流

**自动求导：** 此算子仅用于推理。需要梯度的输入在后端调用前会被 detach，即使启用了梯度记录也不会通过这些输入传播梯度。

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tile_kernels` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

在已安装 `tile_kernels.mhc.mhc_pre_apply_mix_fwd` 和 TileLang-Ascend 运行时的 arch35 上，`auto` 选择 `tile_kernels`。调用方需要显式回退逻辑时，可在分发前检查 `mhc_pre_apply_mix_available()`。

## 接口

```python
from sgl_kernel_npu.operators.hyper_conn import (
    mhc_pre_apply_mix,
    mhc_pre_apply_mix_available,
)

def mhc_pre_apply_mix(streams, mix, *, impl='auto'):
    ...

def mhc_pre_apply_mix_available() -> bool:
    ...
```

## 说明

使用携带的 pre 混流权重合并残差流：

`out[t, c] = sum_j mix[t, j] * streams[t, j, c]`。

以 FP32 累加，再转换为 `streams.dtype`。返回新分配的连续张量，不修改输入。零行输入返回空的 `[0, C]` 张量。

## 参数

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| streams | Tensor | 必填 | 连续 BF16 NPU 张量，形状 `[T, n, C]`；`n >= 1`，`C` 是 128 的正整数倍。 |
| mix | Tensor | 必填 | 同一 NPU 上连续的 FP32 张量，形状 `[T, n]`。 |
| impl | str | 'auto' | 仅限关键字：`"auto"`、`"tile_kernels"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| output | Tensor | 新分配的连续 `[T, C]` 张量，dtype 和设备与 `streams` 相同。 |

## tile_kernels

在 arch35 上懒加载 `tile_kernels.mhc.mhc_pre_apply_mix_fwd` 并写入分配好的输出。这是 DeepSeek V4.1 在 `hc_mult=4`、隐藏维度 5120 时、LM head 之前的最终流合并路径。缺少 TileKernels、TileLang-Ascend 或可调用入口时抛出 `RuntimeError`；执行失败不会重试其他后端。

## torch_native

独立 eager PyTorch 参考：`(streams.float() * mix.float().unsqueeze(-1)).sum(dim=1).to(streams.dtype)`。仅用于正确性检查，不自动替代生产实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_pre_apply_mix

streams = torch.randn(2048, 4, 5120, device="npu", dtype=torch.bfloat16)
mix = torch.randn(2048, 4, device="npu", dtype=torch.float32).softmax(-1)
hidden = mhc_pre_apply_mix(streams, mix)
```

先构建安装当前 wheel 并初始化 SDK。上例只演示接口，不能替代 NPU 精度、性能或端到端验证。

```bash
python3 -m pytest tests/python/operators/hyper_conn/test_mhc_pre_apply_mix.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```
