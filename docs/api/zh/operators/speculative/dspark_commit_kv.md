# dspark_commit_kv

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| triton | 不支持 | 支持 |
| torch_native | 未验证 | 支持 |

在 Ascend 950（arch35）上，`auto` 选择 Triton。Atlas A2/A3（arch22）不支持该实现依赖的[动态 MX 量化](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-nn/aclnnDynamicMxQuant.md)和 [MXFP8 矩阵乘模式](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-nn/aclnnQuantMatmulV5.md)。在 arch22 上，`auto` 和 `triton` 会抛出 `UnsupportedGenerationError`。CPU 参考实现需要显式指定 `impl="torch_native"`。

## 接口签名

```python
from sgl_kernel_npu.operators.speculative import dspark_commit_kv

dspark_commit_kv(x, weight, weight_scale, gamma, cos, sin, slots, *, caches, eps=1e-06, impl='auto')
```

## 功能说明

在图捕获前按顺序拼接三路 WKV 权重。算子对输入量化一次并做一次 MXFP8 矩阵乘。每个 Stage 有 512 个通道，按 `x * rsqrt(mean(x²) + eps) * gamma` 归一化，舍入为 BF16 后旋转后 64 维，前 448 维每 64 个元素一组量化。E4M3 量化除数为 `max(2^-22, 2^ceil(log2(amax/448)))`。缓存行依次写入 128 字节旋转结果、448 字节 E4M3 数据和七个 BF16 缩放因子，末尾 18 字节保留。

## 参数

所有张量位于同一 NPU，使用连续布局。

| 参数 | 类型与形状 | 约束 |
| --- | --- | --- |
| x | BF16 [T,D] | T >= 0，D 为 128 的正整数倍 |
| weight | E4M3 [1536,D] | 依次拼接的三个 512 行矩阵 |
| weight_scale | uint8 / E8M0 [1536,D/64,2] | 每 32 个输入通道一个指数字节 |
| gamma | BF16 [3,512] | 每个 Stage 的 RMSNorm 权重 |
| cos, sin | BF16 [T,64] 或 [3,T,64] | 两张表同时共享或同时按阶段提供，相邻两维使用同一系数 |
| slots | int32 / int64 [T] | [0,N) 内的有效槽位须唯一，其余位置写入清零的保留槽 N |
| caches | 3 × uint8 [N+1,608] | 可写、互不重叠、按 BF16 对齐的环形缓存。N ≥ 1，未选中行保留 |
| eps | float | 正数，默认 1e-6 |
| impl | str | `auto` → `triton`, `triton`, `torch_native` |

## 返回值

| 输出 | 类型与形状 | 含义 |
| --- | --- | --- |
| effective_slots | int32 [T] | 各阶段共用的目标行。缓存原地更新 |

## triton

需要 Ascend 950、Triton-Ascend 和支持稠密 MXFP8 矩阵乘的 TorchNPU。CANN 执行投影并计算均方根倒数，Triton 完成逐阶段加权、旋转、量化和写入。每个 V4 环形缓存需预留一个独立的无效行槽。

## torch_native

独立参考实现在 CPU 上计算，结果传回输入设备，供精度校验使用。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.speculative import dspark_commit_kv

with torch.device("npu"):
    x = torch.ones(2, 5120, dtype=torch.bfloat16)
    w = torch.ones(1536, 5120).to(torch.float8_e4m3fn)
    scales = torch.full((1536, 80, 2), 127, dtype=torch.uint8)
    gamma = torch.ones(3, 512, dtype=torch.bfloat16)
    cos = torch.ones(2, 64, dtype=torch.bfloat16)
    slots = torch.tensor([0, -1], dtype=torch.int32)
    rings = [torch.zeros(9, 608, dtype=torch.uint8) for _ in range(3)]
    dst = dspark_commit_kv(
        x, w, scales, gamma, cos, torch.zeros_like(cos), slots, caches=rings, impl="auto"
    )
```
