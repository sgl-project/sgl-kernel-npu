# lightning_indexer_v2

The bundled backend supports CANN **9.2.x** and **9.3.x** on arch22 and arch35.

See [lightning_indexer in the CANN PyTorch API documentation](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/lightning_indexer_v2/docs/torchapi_lightning_indexer.md#lightning_indexer).

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

On CANN 9.2.x and 9.3.x, `auto` selects `cann_ops_transformers_cann920`. There is no automatic fallback.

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

## Description

For each query, the indexer scores each visible key position `j`. It multiplies the score from each query head `h` by the corresponding weight `w[h]` and sums over the heads.

```text
score[j] = sum_h w[h] * relu(dot(q[h], k[j, 0]))
```

The indexer returns the `topk` highest-scoring key positions. If the keys are compressed, the indices refer to positions in the compressed sequence.

## Parameters and return value

All tensors must be on the same device. `B` is the batch size. CANN requires `0 < B < 65536`. `Q` and `K` are the query and key sequence lengths. `Tq` and `Tk` are the total lengths after concatenating the sequences in the batch. Queries have `H` heads (1 to 64) and keys have one head. Each head has 128 dimensions.

| Parameter | Type / shape | Default | Description |
| --- | --- | --- | --- |
| q | fp16/bf16, BSND `[B,Q,H,128]` or TND `[Tq,H,128]` | Required | Must be nonempty and contiguous |
| k | Same dtype as q, BSND `[B,K,1,128]`, TND `[Tk,1,128]` or PA_BBND `[P,S,1,128]` | Required | Must be nonempty. Only axis 0 of PA_BBND may be noncontiguous |
| w | fp32, `q.shape[:-1]` | Required | Weight for each head of each query. Must be nonempty and contiguous |
| topk | int | Required | Number of key positions to keep per query |
| cu_seqlens_q | int32 `[B+1]` | None | Cumulative query lengths, required for TND. For BSND, see the hardware differences below |
| cu_seqlens_k | int32 `[B+1]` | None | Cumulative key lengths, required for TND. Omit for other layouts |
| seqused_q | int32 `[B]` | None | Valid query length per sample. This wrapper currently accepts only None |
| seqused_k | int32 `[B]` | None | Valid key length per sample. Required for PA_BBND |
| cmp_residual_k | int32 `[B]` | None | Remainder when dividing each sample's uncompressed key length by `cmp_ratio` |
| block_table | int32 `[B,max_pages]` | None | Key page table for each sample. PA_BBND requires a nonempty table. `max_pages` must cover all pages of the longest key sequence in the batch |
| output_idx_offset | int32 `[B,Q,1]` or `[Tq,1]` | None | Offset added to output indices. This wrapper currently accepts only None |
| metadata | 1D int32 tensor | None | Pass the output of [lightning_indexer_v2_metadata](lightning_indexer_v2_metadata.md) unchanged |
| max_seqlen_q | int | -1 | Maximum query length. The main operator currently accepts only -1 |
| layout_q / layout_k | str | BSND / BSND | Layouts of q and k, respectively. See the q and k rows above for valid layouts |
| mask_mode | int | 0 | 0 applies no mask. 3 applies a causal mask aligned to the bottom right |
| cmp_ratio | int | 1 | Key compression ratio. 1 disables compression |
| return_value | int | 0 | 0 returns an empty score tensor. 1 returns scores for the selected positions |
| impl | str, keyword-only | auto | auto / cann_ops_transformers_cann920 / torch_native |

### Input constraints

- In TND, cumulative lengths start at 0, never decrease, and end at the total concatenated length. For example, query lengths of 3 and 5 give `cu_seqlens_q=[0, 3, 8]`.
- For BSND queries, each valid query length must be at most `q.shape[1]`. For BSND keys, each valid key length must be at most `k.shape[1]` and defaults to that length if `seqused_k` is omitted.
- For nonpaged keys, the query and key layouts must match. In PA_BBND, `P` is the total number of pages and `S` is the number of positions per page. `S` must be a multiple of 16 from 16 to 1024.
- CANN leaves the TopK ordering of NaN values undefined.
- Supply `cmp_residual_k` when `cmp_ratio > 1` and `mask_mode=3`. Omit it otherwise. Each remainder must be less than `cmp_ratio`.
- According to the CANN documentation, arch22 accepts `topk` values from 1 to 2048 and the additional values 3072, 4096, 5120, 6144, 7168, and 8192. On arch35 the range is 1 to 8192. Both architectures support `cmp_ratio` values from 1 to 128.

**Additional wrapper restrictions**

On both architectures, `sgl-kernel-npu` checks `topk` against the arch22 range and accepts only powers of 2 from 1 to 128 for `cmp_ratio`. Leave `seqused_q`, `output_idx_offset`, and `max_seqlen_q` at their defaults.

### Candidate block mode

In this mode, the indexer returns candidate block IDs along with the TopK positions. Later layers in the same forward pass can use [sparse_lightning_indexer](sparse_lightning_indexer.md) to score only the positions in those blocks, reducing computation. Both calls must use the same block size and key position numbering.

Each block takes the highest score of any position in it. The indexer always selects the last visible block. Block selection leaves the original TopK positions and scores unchanged.

| Candidate block parameter | Type | Default | Constraints |
| --- | --- | --- | --- |
| candidate_topk_blocks | int | None | Number of blocks to select. Positive values must be multiples of 64 from 64 to 2048 and require `topk <= 2048`. Both None and -1 disable block selection |
| candidate_block_size | int | None | Key positions per block. Defaults to 8 when omitted. Allowed values are 2, 4, 8, 16, 32, and 64. The wrapper still checks the block size when you explicitly disable selection with `candidate_topk_blocks=-1` |

### Return values

With `candidate_topk_blocks=None`, the operator returns only the first two items. With a positive value or `-1`, it returns all four. For `-1`, the last two are empty tensors.

| Return value (in order) | Type / shape | Description |
| --- | --- | --- |
| indices | int32 `[B,Q,1,topk]` or `[Tq,1,topk]` | Selected key indices. Invalid entries contain -1 |
| values | fp32, same shape as indices or `[0]` | With `return_value=1`, contains the corresponding scores with -inf for invalid entries. Otherwise empty |
| candidate_block_indices | int32 `[B,Q,1,C]`, `[Tq,1,C]` or `[0]` | When enabled, `C` is the candidate block count. Block IDs are relative to each sample, in unspecified order, with -1 for invalid entries. Empty when disabled |
| candidate_block_length | int32 `[0]` | Reserved empty tensor |

## cann_ops_transformers_cann920 backend

| Parameter | arch22 | arch35 |
| --- | --- | --- |
| metadata | Optional | Required |
| cu_seqlens_q in BSND | Optional. Supply individual valid lengths after an initial zero. For example, for lengths 3 and 5, pass `[0, 3, 5]` | Must be omitted |
| candidate_topk_blocks | Candidate block mode is available | Only None or -1 |

With `candidate_topk_blocks=None`, the backend calls `aclnnLightningIndexerV2`. Otherwise, it calls `aclnnLightningIndexerV3`.

This backend requires CANN 9.2.x or 9.3.x. The `ops_transformer` build profile bundles the matching vendor package, bindings, LICENSE, manifest, and AICPU resources for metadata in the wheel. The first call may JIT-compile the C++ bindings. This requires a compiler and compatible versions of PyTorch and `torch_npu`.

## torch_native backend

This backend computes in FP32 using PyTorch. Both queries and keys must use BSND, and `cmp_ratio` must be 1. Both `mask_mode` values are supported. Use `cu_seqlens_q` and `seqused_k` to specify valid lengths per sample. This backend ignores `metadata`. When scores tie, the selected positions and their order may differ from CANN.

## Example

**Standard mode**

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

**Candidate block mode**

Upstream CANN supports candidate block mode on A2 and A3. It is unavailable on arch35. This example uses **A3 (arch22)**.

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

Upstream copyright: Huawei Technologies Co., Ltd.; CANN Open Software License Agreement Version 2.0.
