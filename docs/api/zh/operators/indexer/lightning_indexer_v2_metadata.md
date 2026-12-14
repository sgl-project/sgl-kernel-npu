# lightning_indexer_v2_metadata

CANN **9.2.0** 后端已在 arch22 和 arch35 上注册。

上游接口见 [CANN PyTorch 文档中的 lightning_indexer_metadata](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/lightning_indexer_v2/docs/torchapi_lightning_indexer.md#lightning_indexer_metadata)。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | 支持 | 支持 |

## 函数原型

默认 `auto` 在 CANN 9.2.0 上选择 `cann_ops_transformers_cann920`，不自动回退。

```python
from sgl_kernel_npu.operators.indexer import lightning_indexer_v2_metadata

def lightning_indexer_v2_metadata(
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    layout_q=None,
    layout_k=None,
    mask_mode=None,
    cmp_ratio=None,
    *,
    impl='auto'
):
    ...
```

## 功能说明

根据每个样本的序列长度、Q 和 K 的头数等信息，提前算好每个核负责哪部分 Q 和 K。把结果传给主算子 [lightning_indexer_v2](lightning_indexer_v2.md) 的 `metadata` 参数。

序列长度和其他分核参数相同的层可以复用同一份结果。CANN 主算子在 arch35 上必须传入 `metadata`，在 arch22 上可以省略。arch22 未开启候选块模式且输入满足条件时，传入 `metadata` 可启用快速路径。

## 参数与返回值

`B` 是批大小。所有输入张量都应与主算子的 q 位于同一张 NPU 上。

| 参数 | 类型 / shape | 默认值 | 说明 |
| --- | --- | --- | --- |
| num_heads_q | int | 必传 | Q 的头数，1～64 |
| num_heads_k | int | 必传 | K 的头数，固定为 1 |
| head_dim | int | 必传 | 每个头的维度，固定为 128 |
| topk | int | 必传 | 每个 query 保留的 K 位置数，分核接口支持 1～8192 |
| cu_seqlens_q、cu_seqlens_k | int32 `[B+1]` | None | 对应布局为 TND 时必传从 0 开始的累计长度 |
| seqused_q、seqused_k | int32 `[B]` | None | 每个样本实际使用的 Q、K 长度。K 分页时必传 `seqused_k` |
| cmp_residual_k | int32 `[B]` | None | 压缩前的 K 长度除以 `cmp_ratio` 的余数。`cmp_ratio > 1` 且 `mask_mode=3` 时必传 |
| batch_size | int | None | 样本数。优先从 `seqused_q` 的形状推算 B。未传 `seqused_q` 时，BSND 使用 `batch_size`，TND 使用 `cu_seqlens_q` 的元素数减 1 |
| max_seqlen_q | int | None | Q 的最大序列长度。BSND 填 `q.shape[1]`，TND 可省略，按 -1 处理 |
| max_seqlen_k | int | None | K 的最大序列长度。BSND 填 `k.shape[1]`，TND 或 PA_BBND 可省略，按 -1 处理 |
| layout_q | str | None | Q 的布局，默认 BSND，也可选 TND |
| layout_k | str | None | K 的布局，默认 BSND。除分页布局 PA_BBND 外，须与 Q 的布局一致 |
| mask_mode | int | None | 默认 0 不加掩码，3 使用右下对齐的因果掩码 |
| cmp_ratio | int | None | K 的压缩倍数，默认 1 表示不压缩。分核接口支持 1～128 |
| impl | str，仅关键字 | auto | auto / cann_ops_transformers_cann920 |

### 与主算子配合使用

- 两次调用的序列长度、布局、头数、`topk`、`cmp_ratio` 和 `mask_mode` 要一致。当前主算子只接受 `seqused_q=None`，所以这里也省略 `seqused_q`。Q 使用 BSND 时，请显式传入 `batch_size=B`。
- `sgl-kernel-npu` 的主算子对取值有额外限制。`topk` 只能取 1～2048 或 3072、4096、5120、6144、7168、8192，开启候选块模式时不能超过 2048。`cmp_ratio` 只能取 1～128 内的 2 的幂。
- BSND 下，只有分核接口需要填写最大长度。下方示例中 Q 长 1，K 长 512，所以这里填 `max_seqlen_q=1` 和 `max_seqlen_k=512`。调用主算子时，`max_seqlen_q` 保留默认值 `-1`。

### 返回值

| 返回值 | 类型 / shape | 说明 |
| --- | --- | --- |
| metadata | 一维 int32 张量 | 与输入位于同一 NPU 上的连续张量。请原样传给主算子 |

上游文档标注的长度为 2048。随包的 [CANN PyTorch 实现](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/lightning_indexer_v2/torch_extension/lightning_indexer.py#L19-L26) 按设备核数计算实际长度，将 `8 * (cube_core_num + vector_core_num)` 向上取整到 1024 的倍数。请勿自行补齐或截断。

## cann_ops_transformers_cann920 后端

通过 AICPU 执行 `aclnnLightningIndexerV2Metadata`。该接口不修改输入，也没有独立的 `torch_native` 实现。

要求 CANN 9.2.0，wheel 中包含匹配的 vendor、绑定、LICENSE 和 manifest。首次调用可能 JIT 编译 C++ 适配代码，需要编译器及匹配的 Torch / torch_npu。通过 `ops_transformer` profile 构建；metadata 的 AICPU 资源随依赖包分发。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    lightning_indexer_v2, lightning_indexer_v2_metadata,
)

q = torch.randn(1, 1, 32, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn(1, 512, 1, 128, device="npu", dtype=torch.bfloat16)
w = torch.randn(1, 1, 32, device="npu", dtype=torch.float32)
metadata = lightning_indexer_v2_metadata(
    32, 1, 128, 16, batch_size=1, max_seqlen_q=1, max_seqlen_k=512,
    layout_q="BSND", layout_k="BSND",
)
indices, values = lightning_indexer_v2(q, k, w, 16, metadata=metadata)
```

上游版权：Huawei Technologies Co., Ltd.；CANN Open Software License Agreement Version 2.0。
