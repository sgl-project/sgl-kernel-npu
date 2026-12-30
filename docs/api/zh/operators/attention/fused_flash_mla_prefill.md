# fused_flash_mla_prefill

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| flash_mla | 不支持 | 已验证 |
| torch_native | 已实测（3/4 通过） | 已验证 |

## 接口签名

```python
from sgl_kernel_npu.operators.attention import fused_flash_mla_prefill

fused_flash_mla_prefill(q, kv, indices, positions, cos_sin_cache, *, softmax_scale, sinks=None, topk_length=None, dead_rows=None, enable_q_norm=False, rms_norm_eps=0.0, n_wv_group=8, impl="auto")
```

## 功能说明

按需逐头对 Q 做 RMS 归一化，对 Q 的最后 64 维执行交错 RoPE，再与已 gather 的 BF16 KV 缓冲区计算稀疏注意力。每个选中行同时作为 K 和 V。Attention sink 增加一个值为零的注意力项。输出执行逆 RoPE 并按头分组，以供输出投影使用。每 32 个通道的量化缩放因子为 `2^ceil(log2(max(amax, 1e-4)/448))`，将结果除以缩放因子后舍入到 E4M3。返回量化后的数据和打包的缩放因子。对于空注意力行和 `dead_rows` 标记的行，两个输出均清零。

## 参数

所有输入张量必须位于同一设备。Q 和 KV 使用有限数值。

| 参数 | 类型与形状 | 约束 |
| --- | --- | --- |
| q | BF16 [T,H,512] | 未旋转的 Q，T > 0，H 为 64 或 128，每个 Token 内连续 |
| kv | BF16 [S,1,512] | 已 gather 并执行 RoPE 的共享 K/V，连续存储，行步长为 512，S > 0 |
| indices | int32 [T,K] / [T,1,K] | KV 行索引。K > 0。索引超出 [0,S) 时屏蔽，K 用 -1 补齐至 64 的倍数 |
| positions | int32 / int64 [T] / [T,1] | 位置索引，范围为 [0,L) |
| cos_sin_cache | FP32 [L,64] | 连续存储，前 32 维为余弦，后 32 维为正弦 |
| softmax_scale | float | QK 分数乘数 |
| sinks | FP32 [H] | 可选逐头 sink 分数，连续存储，默认 None |
| topk_length | int32 [T] / [T,1] | 可选有效前缀长度，范围为 [0,K]。默认 None 时考虑全部列，屏蔽其中分散的无效索引 |
| dead_rows | bool [T] / [T,1] | 可选掩码，为 True 时清零两个输出，默认 None |
| enable_q_norm, rms_norm_eps | bool, float | 默认 False 和 0.0。启用归一化时需提供正 epsilon |
| n_wv_group | int | G 整除 H，默认 8 |
| impl | str | `auto` → `flash_mla`, `flash_mla`, `torch_native` |

## 返回值

| 输出 | 类型与形状 | 含义 |
| --- | --- | --- |
| out_fp8 | E4M3 [T,G,H*512/G] | 按自然头顺序分组的连续注意力输出 |
| out_sf | int16 [T,G,H*8/G] | MN 主序，每个元素存两个 UE8M0 指数字节，Token 步长为 1，Token 维分配空间按 32 字节对齐 |

## flash_mla

该实现首次调用时加载外部 FlashMLA 包中的 `flash_mla.fused_norm_rope_attn_rope_cast.prefill`。算子只读输入并分配两个输出。

在 CANN 9.3.0 P250 环境中，可从 [1229-kernel-ci 的 wheels 目录](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci/wheels) 下载并单独安装 `flash_mla` 版本 `1.0.0+d2b6d3f`（[FlashMLA 构建源码](https://github.com/vstone-w/FlashMLA/commit/d2b6d3f56a2d1ce2749945600aba1a618bedfe02)）。按主机 CPU 架构选择 `aarch64` 或 `x86_64` 子目录。同一主机架构下，28 核和 32 核 Ascend 950 共用同一个 wheel。

## torch_native

独立参考实现在 CPU 上计算，结果传回输入设备，供精度校验使用。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import fused_flash_mla_prefill

q = torch.ones(2, 64, 512, dtype=torch.bfloat16, device="npu")
kv = torch.ones(128, 1, 512, dtype=torch.bfloat16, device="npu")
ids = torch.arange(128, dtype=torch.int32, device="npu").repeat(2, 1)
pos = torch.zeros(2, dtype=torch.int32, device="npu")
table = torch.zeros(1, 64, dtype=torch.float32, device="npu")
table[:, :32] = 1
out, sf = fused_flash_mla_prefill(
    q, kv, ids, pos, table, softmax_scale=512**-0.5
)
```
