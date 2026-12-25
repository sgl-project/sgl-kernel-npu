# fused_flash_mla_decode

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| flash_mla | 不支持 | 支持 |
| torch_native | 支持 | 支持 |

## 接口签名

```python
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

fused_flash_mla_decode(q, k_cache, indices, topk_length, positions, cos_sin_cache, *, softmax_scale, sinks=None, extra_k_cache=None, extra_indices=None, extra_topk_length=None, live_rows=None, enable_q_norm=False, rms_norm_eps=0.0, n_wv_group=8, impl='auto')
```

## 功能说明

融合解码大算子：在单个 kernel 内完成可选逐头 Q RMSNorm、最后 64 维交错 Q RoPE、双池稀疏分页解码注意力（528 字节 FP8+UE8M0 与 288 字节 FP4+E4M3）、输出逆 RoPE 以及按 32 通道分组的 E4M3 量化，直接输出 `(out_fp8, out_sf)`。当两个池的有效前缀均无有效索引（含全 `-1` 空位）或 `live_rows=False` 时，两个输出张量对应行均清零。

## 参数

所有张量位于同一 NPU，使用连续布局。

| 参数 | 类型与形状 | 约束 |
| --- | --- | --- |
| q | BF16 [T,H,512] | 未旋转的 Q，T > 0，H 为 64 或 128，每个 Token 内连续 |
| k_cache | uint8 / int8 / E4M3 [P,B,1,528] | B > 1。512 字节 E4M3 数据后接 16 个 UE8M0 缩放因子 |
| indices | int32 [T,K] / [T,1,K] | 物理行号或 -1 空位。K > 0，自动用 -1 补齐到 64 的倍数 |
| topk_length | int32 [T] / [T,1] | 有效前缀长度，范围为 [0,K] |
| positions | int32 / int64 [T] / [T,1] | 位置索引，范围为 [0,L) |
| cos_sin_cache | FP32 [L,64] | 前 32 维为余弦，后 32 维为正弦 |
| softmax_scale | float | QK 分数乘数 |
| sinks | FP32 [H] | 每头可选分数，默认 None |
| extra_k_cache | uint8 / int8 / E4M3 [P2,B2,1,528 or 288] | 默认 None。B2 > 1。288 字节行采用 256 字节 E2M1（低半字节在前）和 32 个 E4M3 缩放因子 |
| extra_indices, extra_topk_length | int32 | 默认 None。形状规则同主池，K 可不同。三个额外池参数同时提供 |
| live_rows | bool [T] / [T,1] | False 时清零对应行的两个输出，默认 None |
| enable_q_norm, rms_norm_eps | bool, float | 默认 False 和 0.0。启用归一化时需提供正 epsilon |
| n_wv_group | int | G 整除 H，默认 8 |
| impl | str | `auto` → `flash_mla`, `flash_mla`, `torch_native` |

## 返回值

| 输出 | 类型与形状 | 含义 |
| --- | --- | --- |
| out_fp8 | E4M3 [T,G,H*512/G] | 分组量化输出 |
| out_sf | int16 [T,G,H*8/G] | MN 主序压缩 UE8M0 缩放因子（每 int16 存 2 字节，Token 步长为 1） |
