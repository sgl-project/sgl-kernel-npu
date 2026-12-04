# DCP Q gather 与输出归并融合

## 硬件支持

| 实现 | arch22 (A2) | arch22 (A3) | arch35 (A5) |
| --- | --- | --- | --- |
| `ascendc` | 未验证 | 未验证 | 不支持 |
| `torch_native` | 未验证 | 未验证 | 未验证 |

原生扩展为可选构建，依赖 Ascend SHMEM。所有 peer 必须位于同一台主机并支持 SHMEM 跨卡访问。当前打包实现仍需设备验证。

## 签名

```python
from sgl_kernel_npu.operators.attention import (
    DcpShmemContext, dcp_shmem_gather_q, dcp_shmem_output_reduce,
)

DcpShmemContext(rank, world_size, address, capacity, process_group=None)
dcp_shmem_gather_q(q_nope, q_rope, context, *, impl="auto")
dcp_shmem_output_reduce(output, maxima, sums, context, *, impl="auto")
```

## AscendC 后端

`auto` 在 arch22 选择 `ascendc`，通过可选 SHMEM 扩展启动 Q 与输出融合 kernel。

## Torch native 后端

`torch_native` 为独立的分布式 PyTorch 参考实现。`process_group` 仅供参考实现使用，默认采用 Torch 默认进程组。

## Context 与执行约束

`rank` 为 DCP 组内从零开始的编号，`world_size` 为 2 或 4。各 peer 使用相同的初始化 `address`（例如 `tcp://127.0.0.1:32780`）和相同的正整数 `capacity`。Capacity 是临时缓冲分块行数，不限制 batch 或查询总行数；运行时 `N` 可为零，也可超过 capacity。

在当前 NPU 上、图捕获之前集体调用 `context.initialize()`。每个进程支持一个已初始化的原生 context。缓冲和每个 block 的 epoch 状态使用固定设备地址。所有 peer 必须执行相同的算子、查询行数及调用顺序，包括图回放。不同流之间由调用者建立依赖，并保留 tensor 生命周期或记录其 stream 使用。一个 context 不支持无依赖的并发调用。

结束后由所有 peer 调用 `context.close()`，同步本地 NPU 并释放 SHMEM 资源。析构函数不会触发集合通信。参考实现使用对应的 Torch 进程组，无需初始化 SHMEM。

## Q gather

| 参数 | Shape 与约束 |
| --- | --- |
| `q_nope` | BF16 NPU tensor `[N,16,512]`。 |
| `q_rope` | BF16 NPU tensor `[N,16,64]`，N 和设备相同。 |
| stride | 最内层 stride 为 1，前两维 stride 为 16 个元素的倍数，基地址按 32 字节对齐。支持满足条件的 packed 和 head-major 视图。 |
| 返回值 | 两个连续 BF16 tensor：`[N,16*world_size,512]` 与 `[N,16*world_size,64]`，head 按 DCP rank 顺序拼接。 |

原生 kernel 按 SFA 最终 head 布局向每个 peer 的对称缓冲写入 Q，同步后再从该缓冲复制到输出 tensor。跨卡 Q gather 的语义仍然保留，本地“对称缓冲到输出”的复制也仍然存在，不改变投影权重。

## 输出交换与加权归并

| 参数 | Shape 与约束 |
| --- | --- |
| `output` | 连续 BF16 NPU tensor `[N,16*world_size,512]`，每个 peer 提供局部 attention 输出。 |
| `maxima`、`sums` | 连续 FP32 NPU tensor `[N,16*world_size]`，分别为本 peer 的 SFA softmax 最大值与指数和。 |
| 返回值 | 本 rank 所属 head 切片，连续 BF16 tensor `[N,16,512]`。 |

对来源 peer `p`，令 `lse_p = maxima_p + log(sums_p)`。归并结果为各局部输出按 `softmax(lse, dim=peers)` 加权求和，采用 FP32 累加并舍入为 BF16。这与原来的分布式 attention 归并公式相同。当其他 peer 有有限 LSE 时，sum 为零的 peer 权重为零。全部来源为空的 head 可能产生 NaN；有限输出要求每个 head 至少有一个有效来源。

一个原生 launch 完成发送所属 head 的输出和统计量、peer 同步、计算权重与归并。发送和归并是由同步隔开的阶段，融合本身不代表计算与通信重叠。

## 构建与测试

先加载 CANN 和已安装 SHMEM 的环境，传入包含 `include/`、`src/` 和 `lib/libshmem.so` 的目录：

```bash
python3 setup.py --arch-version 2201 \
  --without-third-party \
  --dcp-shmem-root "$SHMEM_HOME_PATH/shmem"
pip install output/sgl_kernel_npu-*.whl
```

Wheel 包含 `libsgl_dcp_shmem.so`；SHMEM 本身为外部运行时依赖，需通过其环境加载。不传构建开关时，沿用标准 wheel 构建。

有状态的集合通信测试需要多个 worker。分别运行 2、4 peer，不要指定所有 worker 共用的 `--npu-device`，也不要使用 pytest-xdist：

```bash
torchrun --standalone --nproc-per-node=4 -m pytest \
  tests/python/operators/attention/test_dcp_shmem.py -q -m "" --enable-perf=false
```

用 `--enable-perf=true` 采集 profile，每次采集使用唯一目录。多 worker 不支持共享 `--csv-path`，需要为每个 rank 分别指定路径。

## 示例

安装扩展后，在同一主机上用 `torchrun --standalone --nproc-per-node=4 example.py` 运行以下代码。所有 worker 必须使用相同且空闲的初始化端口。

```python
import os
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import DcpShmemContext, dcp_shmem_gather_q

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
context = DcpShmemContext(rank, 4, "tcp://127.0.0.1:32780", capacity=32).initialize()
q = torch.randn(4, 16, 512, dtype=torch.bfloat16, device="npu")
rope = torch.randn(4, 16, 64, dtype=torch.bfloat16, device="npu")
gathered_q, gathered_rope = dcp_shmem_gather_q(q, rope, context, impl="ascendc")
context.close()
```
