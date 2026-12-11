# flash_attn

使用已安装 wheel 内置的 ops-transformer 算子计算非量化稠密注意力。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | 不支持 | 支持；需完整打包 |

需要 **ARCH35（3510）、CANN 9.2.0 或更高版本**，并安装包含 `flash_attn`、`flash_attn_metadata`、对应 Python 绑定及原生内核的 wheel。**ARCH22（2201）不支持**：能力查询返回不可用，直接调用由算子注册表拒绝。

当前 CANN 9.2.0 主构建 profile 仅为 arch35 选中这两个算子。构建工具仍按 CANN 版本选择 profile，允许更高版本的运行时不等于自动新增对应版本的构建 profile。

## 函数原型

`auto` 与 `cann_ops_transformers_cann920` 使用同一个内置 CANN 实现。后端名称为保持兼容而保留，不表示运行时只能使用精确的 CANN 9.2.0。本接口没有 `torch_native` 或 Triton 回退实现。

```python
from sgl_kernel_npu.operators.attention import flash_attn

def flash_attn(
    q,
    k,
    v,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None,
    *,
    impl="auto",
):
    ...
```

## 功能说明

使用独立的 Q、K、V tensor 计算注意力，支持分组查询注意力和分页 KV 缓存。关闭 dropout 时，每个 query head 计算：

$$
A_{ij}=\alpha Q_iK_j^\top+M_{ij},\qquad
Z_i=\sum_j e^{A_{ij}}+\delta,\qquad
O_i=\frac{\sum_j e^{A_{ij}}V_j}{Z_i}.
$$

其中 $\alpha$ 为 `softmax_scale`，屏蔽位置的 $M_{ij}=-\infty$。无 sink 时 $\delta=0$；存在每个 head 的 sink logit $s_n$ 时：

$$
\delta=e^{s_n}.
$$

Sink 只参与 softmax 分母，不增加 Value 行。

右对齐注意力中，query 位置 $i$ 对应 key 位置 $c=L_{kv}-L_q+i$。Full 因果注意力使用 `mask_mode=3`、`win_left=win_right=-1`，允许访问 $j\le c$。

滑动窗口使用 `mask_mode=4`。以 $w_L$、$w_R$ 分别表示 `win_left`、`win_right` 对应的窗口跨度；当两侧均有界时，预期访问区间为：

$$
c-w_L\le j\le c+w_R.
$$

区间需裁剪到有效 key 范围；`-1` 表示该侧无界。包含当前 token 的 128-token 因果窗口预期映射为 `win_left=127, win_right=0`，该映射仍需通过仓库中的边界用例在目标设备上验证。

## 参数与返回值

使用同一 NPU 上的连续 tensor；封装层不会转换输入 tensor 的布局或 dtype。`B` 为请求数，`Tq`/`Tkv` 为打包后的物理 token 数，`Hq`/`Hkv` 为本地头数，`D`/`Dv` 为 QK/Value 维度，`P` 为物理页数，`C` 为页大小。头数必须为正，且 `Hq` 必须能被 `Hkv` 整除。

| 参数 | 类型 / Shape / Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- |
| `q` | Tensor；`[Tq,Hq,D]`（TND）、`[B,Sq,Hq,D]`（BSND）或 `[B,Hq,Sq,D]`（BNSD）；BF16/FP16 | 必填 | Query tensor。 |
| `k`、`v` | Tensor；与 `q` 同 dtype | 必填 | 使用 `layout_kv` 指定布局的 Key 和 Value。PA_BBND 为 `[P,C,Hkv,D]`、`[P,C,Hkv,Dv]`；稠密 BSND/BNSD/TND 使用对应序列布局。 |
| `block_table` | 可选 Tensor `[B,L]`；int32 | `None` | 分页 KV 必填。有效条目必须是合法物理页编号，每行覆盖该请求的有效 KV 长度。 |
| `cu_seqlens_q`、`cu_seqlens_kv` | 可选 Tensor `[B+1]`；int32 | `None` | TND Q/KV 的物理分段偏移，首项为零、末项为 `Tq`/`Tkv`。分页 KV 使用 `cu_seqlens_kv=None`。 |
| `seqused_q`、`seqused_kv` | 可选 Tensor `[B]`；int32 | `None` | 物理分段内的有效长度。分页 KV 必填 `seqused_kv`，其中包含已缓存的前缀。 |
| `sinks` | 可选 Tensor `[Hq]`；float32 | `None` | 每个 query head 的 sink logit；省略表示关闭。 |
| `attn_mask` | 可选 Tensor `[2048,2048]`；int8 | `None` | 模式 3/4 必填压缩上三角掩码，对角线上方为 1；模式 0 不使用掩码。 |
| `metadata` | 可选 Tensor `[M]`；int32 | `None` | 传入 [flash_attn_metadata](flash_attn_metadata.md) 的结果，其长度、头数、维度、布局、最大长度、掩码/窗口及 dropout 属性必须与本次调用一致。 |
| `softmax_scale` | `float` | `1.0` | QK 分数缩放系数；需显式设置，例如 `D**-0.5`。 |
| `mask_mode` | `int` | `0` | `0`：无掩码；`3`：右对齐因果；`4`：右对齐滑动窗口。 |
| `win_left`、`win_right` | `int` | `-1` | 模式 4 的窗口跨度，`-1` 表示无界；模式 0/3 均保持 `-1`。 |
| `max_seqlen_q`、`max_seqlen_kv` | `int` | `-1` | 原生最大长度属性；必须与 metadata 调用一致，会影响原生调度和模板选择。 |
| `layout_q` | `str` | `"BSND"` | `BSND`、`BNSD` 或 `TND`。 |
| `layout_kv` | `str` | `"BSND"` | `BSND`、`BNSD`、`TND`、`PA_BBND`、`PA_BNBD` 或 `PA_NZ`；tensor 必须符合对应原生布局。 |
| `layout_out` | `str` | `"BSND"` | `TND`、`BSND` 或 `BNSD`，需满足原生布局组合约束。TND Query 必须使用 TND 输出；BSND 使用 BSND，BNSD 允许 BNSD 或 BSND。 |
| `return_softmax_lse` | `bool` | `False` | 是否返回 FP32 softmax log-sum-exp。 |
| `dropout_p` | `float` | `0.0` | 原生 dropout 概率；推理时保持零，并与 metadata 调用一致。 |
| `seed`、`offset` | 可选 Tensor | `None` | 原生 dropout 随机数输入，原样转发；关闭 dropout 时保持 `None`。 |
| `impl` | `str`，仅关键字传入 | `"auto"` | `auto` 或 `cann_ops_transformers_cann920`。 |

内置稠密内核接受的 `(D,Dv)` 组合为 `(64,64)`、`(72,72)`、`(128,128)`、`(256,256)`、`(192,128)`。分页 KV 的页大小在 16 到 1024 之间且为 16 的倍数。Metadata 要求 `0 < B < 65536`。仍需满足原生内核各布局的约束。

返回 `(out, lse)`。

| 返回值 | 类型 / Shape / Dtype | 描述 |
| --- | --- | --- |
| `out` | Tensor；与 `q` 同 dtype、同设备；TND 为 `[Tq,Hq,Dv]`，BSND 为 `[B,Sq,Hq,Dv]`，BNSD 为 `[B,Hq,Sq,Dv]` | 注意力输出。 |
| `lse` | Tensor；float32，与 `q` 同设备；TND Query 为 `[Hq,Tq]`，其他 Query 布局为 `[B,Hq,Sq]` | 启用时为 softmax log-sum-exp；关闭时为空 tensor `[0]`。 |

## cann_ops_transformers_cann920 后端

只加载 wheel 内的私有 ops-transformer 包，首次调用可能编译其 C++ bridge。`supports_dense_flash_attn_sinks()` 对未打包的可选算子返回不可用；已声明但损坏的安装会抛出加载或 ABI 错误。该查询检查绑定可用性，不执行内核或验证数值精度。

先生成 metadata，再调用 attention。只有序列长度及全部调度属性一致时才能跨层复用；Full 与 SWA 层需要不同的调度计划。长度变化时应重新生成，包括 decode 步骤和图 padding。使用设备图 replay 时，应在消费者之前捕获 metadata 生成操作，使每次 replay 都从更新后的长度 tensor 重算计划，不能复用仅在 warmup 中计算的计划。详见 [flash_attn_metadata](flash_attn_metadata.md)。

## 调用示例

在已安装兼容 wheel 和 CANN 运行时的环境中执行，无特定仓库工作目录要求。本例使用 BF16 分页缓存、8 个 Query head、2 个 KV head 和每头 sink，对 128 个 KV token 解码一个 token。

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata

device = "npu"
q = torch.randn((1, 8, 64), device=device, dtype=torch.bfloat16) * 0.1
k = torch.randn((2, 64, 2, 64), device=device, dtype=torch.bfloat16) * 0.1
v = torch.randn_like(k)
table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
sinks = torch.zeros(8, device=device, dtype=torch.float32)
mask = torch.ones((2048, 2048), device=device, dtype=torch.int8).triu(1)
common = dict(
    cu_seqlens_q=torch.tensor([0, 1], device=device, dtype=torch.int32),
    cu_seqlens_kv=None,
    seqused_q=torch.tensor([1], device=device, dtype=torch.int32),
    seqused_kv=torch.tensor([128], device=device, dtype=torch.int32),
    max_seqlen_q=1,
    max_seqlen_kv=-1,
    mask_mode=3,
    win_left=-1,
    win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    dropout_p=0.0,
)
metadata = flash_attn_metadata(
    8, 2, 64, head_dim_v=64, batch_size=1, is_grad_enabled=False, **common
)
out, lse = flash_attn(
    q, k, v, block_table=table, sinks=sinks, attn_mask=mask,
    metadata=metadata, softmax_scale=64**-0.5,
    return_softmax_lse=True, impl="cann_ops_transformers_cann920", **common,
)
print(out.shape, lse.shape)  # [1, 8, 64], [8, 1]
```

若使用 128-token 因果滑动窗口，将 `common` 改为 `mask_mode=4, win_left=127, win_right=0`，并在 attention 调用前重新生成 metadata。
