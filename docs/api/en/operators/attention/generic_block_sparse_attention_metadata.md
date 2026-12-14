# generic_block_sparse_attention_metadata

See the CANN PyTorch API documentation for the [version bundled with the wheel on CANN 9.2.0](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md) and the [system version on CANN 9.3.0](https://gitcode.com/cann/ops-transformer/blob/ed6e7e083ac86ef4a376cf99d106906e091cace5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md).

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | Supported | Supported |

## Signature

`auto` selects `cann_ops_transformer`.

```python
from sgl_kernel_npu.operators.attention import generic_block_sparse_attention_metadata

def generic_block_sparse_attention_metadata(
    sparse_block_idx,
    sparse_block_count,
    num_heads_q,
    num_heads_kv,
    head_dim,
    block_shape,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_sparse_pattern=4,
    mask_mode=1,
    quant_mode=0,
    softmax_precision=1,
    win_left=-1,
    win_right=-1,
    residual_block_mode=0,
    is_consistent_topk=False,
    impl="auto",
):
    ...
```

## Description

Build the work schedule for [generic_block_sparse_attention](generic_block_sparse_attention.md). Pass the result to the main operator as `metadata`.

Use the same block shape, valid block counts, sequence lengths, layouts, masks and precision settings in both calls. Rebuild the schedule when its inputs change.

For example, let each block hold 4 tokens with 11 visible tokens. With `residual_block_mode=1`, IDs `[0, 1]` and a count of 2 select positions 0 through 7. The operator adds positions 8, 9 and 10.

## Parameters and return value

All tensors must be on the same device. B is the batch size. The ratio of query heads to KV heads (`Hq / Hkv`) must be an integer from 1 to 128. In regular modes, G is the total number of query blocks across requests. In Union mode, G is the number of rows allocated for all groups. K is the number of block ID slots per row and must be positive.

| Parameter | Type and shape | Default | Description |
| --- | --- | --- | --- |
| sparse_block_idx | int32 `[Hkv,G,K]` | Required | Logical KV block IDs selected for each query block |
| sparse_block_count | int32 `[Hkv,G]` | Required | Number of valid block IDs at the start of each row, at most K |
| num_heads_q, num_heads_kv | int | Required | Query and KV head counts `Hq` and `Hkv` |
| head_dim | int | Required | Logical head dimension D, from 1 to 256 for unquantized inputs |
| block_shape | list[int] `[X,Y]` | Required | X tokens per query block and Y tokens per KV block |
| cu_seqlens_q, cu_seqlens_kv | int64 `[B+1]` | None | Required for the corresponding TND layout. Cumulative storage lengths start at 0 and end at the total row count. Omit `cu_seqlens_kv` for paged KV |
| seqused_q, seqused_kv | int32 `[B]` | None | Valid lengths per request. Required for BSND and BNSD, optional for TND. Paged KV requires `seqused_kv` |
| max_seqlen_q | int | -1 | BSND and BNSD require the positive Q storage length Sq. Optional per-request upper bound for TND |
| max_seqlen_kv | int | -1 | KV length bound, either -1 or nonnegative. Supply valid lengths separately |
| layout_q | str | TND | Query layout, one of TND, BSND and BNSD |
| layout_kv | str | PA_BBND | Same as Q, or PA_BBND or PA_BNBD for paged KV |
| layout_sparse_pattern | int | 4 | Only 4 is supported. Query heads sharing a KV head use the same block IDs |
| mask_mode | int | 1 | 0 for no mask, 1 for right-aligned causal masking, 3 for Union. Mode 2 is unavailable |
| quant_mode | int | 0 | 0 for no quantization. See [quantization](generic_block_sparse_attention.md#quantization) for other modes |
| softmax_precision | int | 1 | 0 for high precision, 1 for low precision. Use 0 for BF16 on arch22 and for all Union calls |
| win_left, win_right | int | -1 | Reserved window bounds. Leave both at -1 |
| residual_block_mode | int | 0 | 0 selects the tail by ID. 1 adds the visible partial tail automatically. Exclude it from the IDs and counts in mode 1 |
| is_consistent_topk | bool | False | Whether query blocks in each request and KV head share a TopK limit |
| impl | str | auto | Defaults to `cann_ops_transformer` |

### Block IDs and lengths

- The first `sparse_block_count` IDs in each row must be nonnegative, strictly increasing and within the visible range. Callers must supply valid IDs, counts, lengths and page entries.
- For TND, the effective Q length of each request comes from `seqused_q` if provided. Otherwise, it is the difference between adjacent entries in `cu_seqlens_q`.
- For TND, the [version bundled for CANN 9.2.0](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention_metadata/docs/aclnnGenericBlockSparseAttentionMetadata.md) checks the upper bound only when `max_seqlen_q` is positive. Set it to -1 or 0 to skip the check. Regular mode checks the effective Q length per request. Union mode checks the number of groups of eight queries, so 9 valid queries count as 2 groups.
- In causal mode, KV must be at least as long as Q. Query i, numbered from 0, sees `kv_len - q_len + i + 1` tokens.
- For unquantized inputs, X is 1 outside Union mode. Y is a power of two from 1 to 128 on arch22 and any integer from 1 to 128 on arch35.
- In TND, each valid length must fit within the corresponding stored sequence. Regular modes count query blocks using the stored Q lengths, so padding also occupies rows.
- Union requires `[8,Y]`, `residual_block_mode=0` and `is_consistent_topk=False`. Pass the exact mask to the main operator. On arch22, `8 * Hq / Hkv <= 128`.
- Union groups valid queries in sets of eight per request, including any partial group. The total number of groups must be between 1 and G. Block IDs, counts and the mask all have size G along the second axis. For example, requests with 9 and 3 valid queries form `2 + 1 = 3` groups. With `G=4`, only the first 3 rows are used, in request order.

### Return values

| Return value | Type and shape | Description |
| --- | --- | --- |
| metadata | int32 `[1024]` | Pass this work schedule to the main operator unchanged |

## cann_ops_transformer backend

CANN 9.2.0 uses `ops-transformer` bundled in the wheel. CANN 9.3.0 uses the system `cann_ops_transformer.ops`. Other versions raise an error. Both operators must come from the same package.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import generic_block_sparse_attention_metadata

ids = torch.tensor([[[0, 1]]], dtype=torch.int32, device="npu")
counts = torch.tensor([[2]], dtype=torch.int32, device="npu")
options = dict(
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int64, device="npu"),
    seqused_kv=torch.tensor([11], dtype=torch.int32, device="npu"),
    residual_block_mode=1,
    softmax_precision=0,
    impl="auto",
)
metadata = generic_block_sparse_attention_metadata(
    ids, counts, 3, 1, 256, [1, 4], max_seqlen_q=1, max_seqlen_kv=128, **options
)
assert metadata.shape == (1024,) and metadata.dtype == torch.int32
```
