# lightning_indexer_v2

随包提供的后端在 arch22 和 arch35 上均支持 CANN **9.2.x** 和 **9.3.x**。

上游接口见 [CANN PyTorch 文档中的 lightning_indexer](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/lightning_indexer_v2/docs/torchapi_lightning_indexer.md#lightning_indexer)。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

默认 `auto` 在 CANN 9.2.x 和 9.3.x 上选择 `cann_ops_transformers_cann920`，不自动回退。

```python
from sgl_kernel_npu.operators.indexer import lightning_indexer_v2

def lightning_indexer_v2(
    q,
    k,
    w,
    topk,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    layout_q='BSND',
    layout_k='BSND',
    mask_mode=0,
    cmp_ratio=1,
    return_value=0,
    candidate_topk_blocks=None,
    candidate_block_size=None,
    impl='auto'
):
    ...
```

## 功能说明

对每个 query，先计算它与每个可见 K 位置 `j` 的相关性。每个 Q 头 `h` 的分数乘以对应权重 `w[h]`，再对所有头求和。

```text
score[j] = sum_h w[h] * relu(dot(q[h], k[j, 0]))
```

返回分数最高的 `topk` 个 K 位置。若 K 已压缩，返回的是压缩后的下标。

## 参数与返回值

所有张量位于同一设备。`B` 是批大小，CANN 要求 `0 < B < 65536`。`Q` 和 `K` 是序列长度，`Tq` 和 `Tk` 是拼接后的总长度。Q 有 `H` 个头（1～64），K 只有 1 个头，每个头为 128 维。

| 参数 | 类型 / shape | 默认值 | 说明 |
| --- | --- | --- | --- |
| q | fp16/bf16；BSND `[B,Q,H,128]` 或 TND `[Tq,H,128]` | 必传 | 非空、连续 |
| k | 与 q 同 dtype；BSND `[B,K,1,128]`、TND `[Tk,1,128]` 或 PA_BBND `[P,S,1,128]` | 必传 | 非空，仅 PA_BBND 第 0 轴允许非连续 |
| w | fp32，`q.shape[:-1]` | 必传 | 每个 query 的各头权重，须非空、连续 |
| topk | int | 必传 | 每个 query 保留的 K 位置数 |
| cu_seqlens_q | int32 `[B+1]` | None | TND 必传 Q 的累计长度。BSND 的传法见下方芯片差异 |
| cu_seqlens_k | int32 `[B+1]` | None | TND 必传 K 的累计长度，其他布局省略 |
| seqused_q | int32 `[B]` | None | 每个样本的有效 Q 长度，当前接口只接受 None |
| seqused_k | int32 `[B]` | None | 每个样本的有效 K 长度，PA_BBND 必传 |
| cmp_residual_k | int32 `[B]` | None | 每个样本压缩前的 K 长度除以 `cmp_ratio` 的余数 |
| block_table | int32 `[B,max_pages]` | None | 每个样本的 K 页表，PA_BBND 必传且不能为空。`max_pages` 至少为本批最长 K 序列所需的页数 |
| output_idx_offset | int32 `[B,Q,1]` 或 `[Tq,1]` | None | 输出下标的偏移量，当前接口只接受 None |
| metadata | 一维 int32 张量 | None | 请原样传入 [lightning_indexer_v2_metadata](lightning_indexer_v2_metadata.md) 的返回值 |
| max_seqlen_q | int | -1 | Q 的最大序列长度，当前主算子只接受 -1 |
| layout_q / layout_k | str | BSND / BSND | 分别指定 q 和 k 的布局，取值见上方 q、k 两行 |
| mask_mode | int | 0 | 0 不加掩码，3 使用右下对齐的因果掩码 |
| cmp_ratio | int | 1 | K 的压缩倍数，1 表示不压缩 |
| return_value | int | 0 | 0 返回空的分数张量，1 返回选中位置的分数 |
| impl | str，仅关键字 | auto | auto / cann_ops_transformers_cann920 / torch_native |

### 输入约束

- TND 的累计长度从 0 开始，单调不减，最后一项等于拼接后的总长度。例如两个样本的 Q 长度为 3 和 5 时，`cu_seqlens_q=[0, 3, 8]`。
- Q 使用 BSND 时，每个样本的有效 Q 长度不能超过 `q.shape[1]`。K 使用 BSND 时，有效 K 长度不能超过 `k.shape[1]`，省略 `seqused_k` 时默认使用该长度。
- K 不分页时，Q 和 K 的布局必须一致。K 使用 PA_BBND 时，`P` 是总页数，`S` 是每页的位置数，须为 16～1024 内的 16 的倍数。
- CANN 未定义 TopK 对 NaN 的排序规则。
- `cmp_ratio > 1` 且 `mask_mode=3` 时必须传入 `cmp_residual_k`，其他情况省略。每个余数都应小于 `cmp_ratio`。
- CANN 文档中，arch22 的 `topk` 可取 1～2048 或 3072、4096、5120、6144、7168、8192，arch35 可取 1～8192。两者的 `cmp_ratio` 范围均为 1～128。

**本接口的额外限制**

在两种架构上，`sgl-kernel-npu` 都按 arch22 的范围检查 `topk`，且 `cmp_ratio` 只接受 1～128 内的 2 的幂。`seqused_q`、`output_idx_offset` 和 `max_seqlen_q` 请保留默认值。

### 候选块模式

开启后，Indexer 除了返回 TopK 位置，还会返回候选块号。同一次前向计算中，后续层可用 [sparse_lightning_indexer](sparse_lightning_indexer.md) 只对候选块内的位置打分，减少计算量。两次调用须使用相同的块大小和 K 位置编号。

每个块取块内最高分参与选块，最后一个可见块一定入选。选块不改变原有的 TopK 位置和分数。

| 候选块模式参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| candidate_topk_blocks | int | None | 要选的块数。正值须为 64～2048 内的 64 的倍数，且 `topk <= 2048`。None 和 -1 都关闭选块 |
| candidate_block_size | int | None | 每块包含的 K 位置数。省略时使用 8，可选 2、4、8、16、32、64。显式传入 `candidate_topk_blocks=-1` 关闭选块时，仍会校验块大小 |

### 返回值

`candidate_topk_blocks=None` 时只返回前两项。传入正值或 `-1` 时返回四项，`-1` 表示后两项均为空张量。

| 返回值（按顺序） | 类型 / shape | 说明 |
| --- | --- | --- |
| indices | int32 `[B,Q,1,topk]` 或 `[Tq,1,topk]` | 选中的 K 下标，无效位置填 -1 |
| values | fp32，与 indices 同形或 `[0]` | `return_value=1` 时返回对应分数，无效位置填 -inf。否则为空 |
| candidate_block_indices | int32 `[B,Q,1,C]`、`[Tq,1,C]` 或 `[0]` | 开启时 `C` 为候选块数。返回样本内的块号，顺序不固定，无效位置填 -1。关闭时为空 |
| candidate_block_length | int32 `[0]` | 预留的空张量 |

## cann_ops_transformers_cann920 后端

| 参数 | arch22 | arch35 |
| --- | --- | --- |
| metadata | 可省略 | 必传 |
| BSND 下的 cu_seqlens_q | 可省略，也可按样本传有效长度。例如长度为 3 和 5 时传 `[0, 3, 5]` | 必须省略 |
| candidate_topk_blocks | 可开启候选块模式 | 只接受 None 或 -1 |

`candidate_topk_blocks=None` 时调用 `aclnnLightningIndexerV2`，其余情况调用 `aclnnLightningIndexerV3`。

要求 CANN 9.2.x 或 9.3.x，wheel 中包含匹配的 vendor、绑定、LICENSE 和 manifest。首次调用可能 JIT 编译 C++ 适配代码，需要编译器及匹配的 Torch / torch_npu。通过 `ops_transformer` profile 构建；metadata 的 AICPU 资源随依赖包分发。

## torch_native 后端

使用 PyTorch 以 FP32 计算。Q 和 K 仅支持 BSND，`cmp_ratio` 必须为 1，支持两种 `mask_mode`。可用 `cu_seqlens_q` 和 `seqused_k` 指定各样本的有效长度。此实现忽略 `metadata`，同分时选中的位置和输出顺序可能与 CANN 不同。

## 调用示例

**普通模式**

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

**候选块模式**

CANN 上游支持 A2 和 A3 开启候选块模式，arch35 不支持。以下示例使用 **A3（arch22）**。

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    lightning_indexer_v2, lightning_indexer_v2_metadata, sparse_lightning_indexer,
)

q = torch.randn(1, 1, 32, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn(1, 512, 1, 128, device="npu", dtype=torch.bfloat16)
w = torch.randn(1, 1, 32, device="npu", dtype=torch.float32)
indices, values, blocks, length = lightning_indexer_v2(
    q, k, w, 16, candidate_topk_blocks=64, candidate_block_size=8,
)
```

上游版权：Huawei Technologies Co., Ltd.；CANN Open Software License Agreement Version 2.0。
