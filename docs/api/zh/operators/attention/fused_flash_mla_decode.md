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

令 $T$ 为查询行数，$H$ 为每行的头数，$G$ 为输出分组数，每组包含 $H/G$ 个连续的头。$K$ 和 $K_{extra}$ 分别为主池和额外池的索引列数，$L$ 为旋转位置表的行数。对查询行 $t$ 和头 $h$，取 $p=\text{positions}[t]$，其中 $0\le p<L$。以下公式描述单个头的计算。

**Q 归一化与旋转。** 当 `enable_q_norm=True` 时，令 $\epsilon=$ `rms_norm_eps`，按下式计算原始查询 $q$ 的逆均方根。关闭时令 $r=1$。融合内核将 $r$ 乘到注意力分数上。

$$
r=\left(\frac{1}{512}\sum_{i=0}^{511}q_i^2+\epsilon\right)^{-1/2}.
$$

旋转 $R_p$ 保留前 448 维。对最后 64 维的第 $j$ 对相邻通道，$0\le j<32$，令 $(a,b)=(x_{448+2j},x_{449+2j})$。从 `cos_sin_cache` 第 $p$ 行的第 $j$ 和 $32+j$ 列读取 $c_j,s_j$。

$$
R_p(a,b)=(a c_j-b s_j,\ a s_j+b c_j),\qquad
R_p^{-1}(a,b)=(a c_j+b s_j,\ b c_j-a s_j).
$$

**稀疏注意力。** $I_t$ 包含两个池各自有效前缀内的所有非负索引项，保留重复项。每项解包后得到的 $v_i$ 同时用作键和值。令 $s=$ `softmax_scale`。若提供 `sinks`，额外的 logit 为 `sinks[h]`，对应的 value 向量为零，因此只在分母中加入 $B_h$。

$$
\ell_i=s\,r\,\langle\operatorname{BF16}(R_p(q)),v_i\rangle,\qquad
B_h=\begin{cases}\exp(\mathrm{sinks}[h]) & \text{with sinks},\\0 & \text{otherwise}.\end{cases}
$$

$$
y_{t,h}=R_p^{-1}\left(\frac{\sum_{i\in I_t}\exp(\ell_i)v_i}
{\sum_{i\in I_t}\exp(\ell_i)+B_h}\right).
$$

**分组量化。** 将各组内的头按顺序拼接，每 32 个连续通道组成一块 $x$。对每块计算指数 $e$，输出 E4M3 数据和 UE8M0 缩放字节。相邻两个缩放字节按顺序打包为一个 int16。

$$
e=\left\lceil\log_2\frac{\max(\max_i |x_i|,10^{-4})}{448}\right\rceil,\qquad
u_i=\operatorname{E4M3}\left(\operatorname{clip}(x_i/2^e,-448,448)\right),\qquad
\mathrm{sf}=e+127.
$$

若 $I_t$ 为空或 `live_rows[t]=False`，该行的 FP8 数据和打包缩放因子均清零，无论是否提供 sink。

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
| out_fp8 | E4M3 [T,G,H*512/G] | 分组输出 |
| out_sf | int16 [T,G,H*8/G] | MN 主序，每个元素存两个 UE8M0 字节，Token 步长为 1 |

## flash_mla

该实现首次调用时加载外部 FlashMLA 包中的 `flash_mla.fused_norm_rope_attn_rope_cast.decode`。物理行和位置索引需在有效范围内。算子只读输入并分配两个输出。

在 CANN 9.3.0 P250 环境中，可从 [1229-kernel-ci 的 wheels 目录](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci/wheels) 下载并单独安装 `flash_mla` 版本 `1.0.0+d2b6d3f`（[FlashMLA 构建源码](https://github.com/vstone-w/FlashMLA/commit/d2b6d3f56a2d1ce2749945600aba1a618bedfe02)）。按主机 CPU 架构选择 `aarch64` 或 `x86_64` 子目录。同一主机架构下，28 核和 32 核 Ascend 950 共用同一个 wheel。

## torch_native

独立参考实现在 CPU 上计算，结果传回输入设备，供精度校验使用。

参考实现会在解包前将无效位置的临时 KV 清零。FP8 KV 的缩放字节为 0 时取零，大于 224 时按 224 计算，与 Ascend 内核一致。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

q = torch.ones(1, 64, 512, dtype=torch.bfloat16, device="npu")
kv = torch.full((1, 128, 1, 528), 127, dtype=torch.uint8, device="npu")
kv[..., :512] = 56  # E4M3 1.0
pos = torch.zeros(1, device="npu", dtype=torch.int32)
ids = torch.arange(128, device="npu", dtype=torch.int32)[None]
table = torch.zeros(1, 64, device="npu")
table[:, :32] = 1
out, sf = fused_flash_mla_decode(
    q, kv, ids, pos + 128, pos, table, softmax_scale=512**-0.5, impl="auto"
)
```
