# mHC 流扩展

**自动求导：** 此算子仅用于推理。需要梯度的输入在后端调用前会被 detach，即使启用了梯度记录也不会通过这些输入传播梯度。

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tile_kernels` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

在已安装 `tile_kernels.mhc.expand_to_mhc_fwd` 和 TileLang-Ascend 运行时的 arch35 上，`auto` 选择 `tile_kernels`。调用方需要显式回退逻辑时，可在分发前检查 `mhc_expand_available()`。

## 接口

```python
from sgl_kernel_npu.operators.hyper_conn import mhc_expand, mhc_expand_available

def mhc_expand(x, hc_mult=4, *, impl='auto'):
    ...

def mhc_expand_available() -> bool:
    ...
```

## 说明

将二维 BF16 token 激活扩展为 `hc_mult` 条相同的残差流：

`out[t, k, c] = x[t, c]`，其中 `k` 在 `[0, hc_mult)` 内。

返回新分配的连续张量，不修改输入。零行输入返回空的 `[0, hc_mult, C]` 张量。

## 参数

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| x | Tensor | 必填 | 连续 BF16 NPU 张量，形状 `[T, C]`；`C` 是 128 的正整数倍。 |
| hc_mult | int | 4 | 正整数，输出流数量。 |
| impl | str | 'auto' | 仅限关键字：`"auto"`、`"tile_kernels"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| output | Tensor | 新分配的连续 `[T, hc_mult, C]` 张量，dtype 和设备与 `x` 相同。 |

## tile_kernels

在 arch35 上懒加载 `tile_kernels.mhc.expand_to_mhc_fwd` 并写入分配好的输出。这是 DeepSeek V4.1 在行数至少 2048、`hc_mult=4`、隐藏维度 5120 时的 prefill 扩展路径。缺少 TileKernels、TileLang-Ascend 或可调用入口时抛出 `RuntimeError`；执行失败不会重试其他后端。

## torch_native

独立 eager PyTorch 参考：`x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()`。仅用于正确性检查，不自动替代生产实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_expand

x = torch.randn(2048, 5120, device="npu", dtype=torch.bfloat16)
streams = mhc_expand(x, 4)
```

先构建安装当前 wheel 并初始化 SDK。上例只演示接口，不能替代 NPU 精度、性能或端到端验证。

```bash
python3 -m pytest tests/python/operators/hyper_conn/test_mhc_expand.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```
