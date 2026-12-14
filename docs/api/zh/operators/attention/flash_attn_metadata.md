# flash_attn_metadata

为内置稠密 [flash_attn](flash_attn.md) 算子生成调度 metadata。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | 不支持 | 支持；需完整打包 |

需要 **ARCH35（3510）、CANN 9.2.0 或更高版本**，并安装包含 `flash_attn`、`flash_attn_metadata`、对应 Python 绑定及原生内核的 wheel。**ARCH22（2201）不支持**：能力查询返回不可用，直接调用由算子注册表拒绝。

当前 CANN 9.2.0 主构建 profile 仅为 arch35 选中这两个算子。构建工具仍按 CANN 版本选择 profile，允许更高版本的运行时不等于自动新增对应版本的构建 profile。

## 函数原型

`auto` 与 `cann_ops_transformers_cann920` 使用同一个内置 CANN 实现。后端名称为保持兼容而保留，本接口没有回退实现。

```python
from sgl_kernel_npu.operators.attention import flash_attn_metadata

def flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    head_dim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    mask_mode=None,
    win_left=None,
    win_right=None,
    layout_q=None,
    layout_kv=None,
    layout_out=None,
    is_grad_enabled=False,
    dropout_p=0.0,
    impl="auto",
):
    ...
```

## 功能说明

生成不透明的 NPU 调度计划，不进行注意力计算。将返回的 tensor 原样传入 `flash_attn(..., metadata=metadata)`。

生成端和消费端的序列长度、头数、QK/Value 维度、最大长度属性、布局、掩码/窗口及 dropout 设置必须一致，两个调用不会互相校验。QK 与 Value 维度不同时，应显式设置 `head_dim_v`，例如 `head_dim=192, head_dim_v=128`。

## 参数与返回值

长度 tensor 使用当前 NPU 上的连续 INT32 tensor。`B` 为请求数，满足 `0 < B < 65536`；`Tq`/`Tkv` 为打包后的物理 token 数。`head_dim` 之后的所有参数仅支持关键字传入。

| 参数 | 类型 / Shape / Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- |
| `num_heads_q`、`num_heads_kv` | `int` | 必填 | 正的本地头数，Query 头数必须能被 KV 头数整除。 |
| `head_dim` | `int` | 必填 | Query/Key 的 head 维度，与 Q、K 一致。 |
| `head_dim_v` | 可选 `int` | `None` | Value 的 head 维度。`None` 转为原生 `-1`，表示与 `head_dim` 相同；维度不同时必须显式传入。 |
| `cu_seqlens_q`、`cu_seqlens_kv` | 可选 Tensor `[B+1]`；int32 | `None` | TND Q/KV 的物理分段偏移，首项为零、末项为 `Tq`/`Tkv`。分页 KV 不使用累计 KV 长度 tensor。 |
| `seqused_q`、`seqused_kv` | 可选 Tensor `[B]`；int32 | `None` | 有效长度，不超过对应物理分段或缓存容量。分页 KV 必填 `seqused_kv`，包含已缓存的前缀。 |
| `batch_size` | 可选 `int` | `None` | 请求数；省略时转为原生 `-1`，需由长度 tensor 推导 B。 |
| `max_seqlen_q`、`max_seqlen_kv` | 可选 `int` | `None` | 原生最大长度属性，`None` 转为 `-1`。Attention 需使用相同的归一化值；封装层不会读取 tensor 的值来推导最大长度。 |
| `mask_mode` | 可选 `int` | `None` | `None` 转为 `0`；`0`：无掩码，`3`：右对齐因果，`4`：右对齐滑动窗口。 |
| `win_left`、`win_right` | 可选 `int` | `None` | `None` 转为 `-1`（无界）。模式 4 使用窗口跨度，模式 0/3 使用 `-1`。 |
| `layout_q` | 可选 `str` | `None` | `BSND`、`BNSD` 或 `TND`；`None` 转为 `BSND`。 |
| `layout_kv` | 可选 `str` | `None` | `BSND`、`BNSD`、`TND`、`PA_BBND`、`PA_BNBD` 或 `PA_NZ`；`None` 转为 `BSND`。 |
| `layout_out` | 可选 `str` | `None` | 与 attention 一致的输出布局；`None` 转为 `BSND`。 |
| `is_grad_enabled` | `bool` | `False` | 请求原生反向调度数据。设为 true 时两个最大长度属性必须非负；推理时使用 false。 |
| `dropout_p` | `float` | `0.0` | 原生 dropout 概率，必须与 attention 一致；推理时使用零。 |
| `impl` | `str` | `"auto"` | `auto` 或 `cann_ops_transformers_cann920`。 |

内置稠密内核的 `(head_dim, head_dim_v)` 组合为 `(64,64)`、`(72,72)`、`(128,128)`、`(256,256)`、`(192,128)`。

TND 布局必须传入对应的累计长度。BSND/BNSD 不接受累计长度：Q 需要 `seqused_q`，或正的 `batch_size` 和 `max_seqlen_q`；KV 需要 `seqused_kv` 或正的 `max_seqlen_kv`。封装层只检查这些结构约束，不读取设备 tensor 的值。

| 返回值 | 类型 / Shape / Dtype | 描述 |
| --- | --- | --- |
| `metadata` | Tensor `[M]`；int32，位于当前 NPU | 原生调度计划；容量由原生实现确定，不应写死长度或修改其内容。 |

## cann_ops_transformers_cann920 后端

加载 wheel 内的私有 ops-transformer 实现，首次调用可能编译 C++ bridge。原生加载、ABI 和执行错误会直接抛出。

同一 forward 内，全部调度输入一致的层可以共享 metadata；layer ID、物理 KV 页编号、sink logit 和 softmax scale 不属于 metadata 输入。Full 注意力、SWA 窗口或不同的头配置需要不同的调度计划。

长度、padding、调度属性或设备变化后需重新生成 metadata。原地修改长度 tensor 不会更新已经算出的计划。图捕获时应在 attention 之前记录 metadata 生成操作，每次捕获都在 warmup 后重新生成。Replay 会执行捕获的生成操作，读取已更新的长度缓冲区。不同图 bucket 应保留各自捕获的计划。

## 调用示例

在已安装兼容 wheel 和 CANN 运行时的环境中执行，无特定仓库工作目录要求。下面为 BF16 分页 decode 准备 128-token 因果窗口的 metadata 参数；完整生成和消费流程见 [attention 示例](flash_attn.md#调用示例)。

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import flash_attn_metadata

common = dict(
    cu_seqlens_q=torch.tensor([0, 1], device="npu", dtype=torch.int32),
    cu_seqlens_kv=None,
    seqused_q=torch.tensor([1], device="npu", dtype=torch.int32),
    seqused_kv=torch.tensor([128], device="npu", dtype=torch.int32),
    max_seqlen_q=1,
    max_seqlen_kv=-1,
    mask_mode=4,
    win_left=127,
    win_right=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    dropout_p=0.0,
)
metadata = flash_attn_metadata(
    8, 2, 64, head_dim_v=64, batch_size=1, is_grad_enabled=False,
    impl="cann_ops_transformers_cann920", **common,
)
# 将 metadata 和同一份 common 参数传入 flash_attn。
print(metadata.shape, metadata.dtype)
```
