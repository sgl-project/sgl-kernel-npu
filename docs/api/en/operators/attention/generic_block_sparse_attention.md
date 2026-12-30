# generic_block_sparse_attention

See the CANN PyTorch API documentation for the [version bundled with the wheel on CANN 9.2.0](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md) and the [system version on CANN 9.3.0](https://gitcode.com/cann/ops-transformer/blob/ed6e7e083ac86ef4a376cf99d106906e091cace5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md).

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `cann_ops_transformer`.

```python
from sgl_kernel_npu.operators.attention import generic_block_sparse_attention

def generic_block_sparse_attention(
    q,
    k,
    v,
    sparse_block_idx,
    sparse_block_count,
    block_shape,
    *,
    metadata=None,
    attn_mask=None,
    q_dequant_scale=None,
    k_dequant_scale=None,
    v_dequant_scale=None,
    p_quant_scale=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    block_table=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_sparse_pattern=4,
    softmax_scale=0.0,
    mask_mode=1,
    quant_mode=0,
    dst_type_max=0.0,
    softmax_precision=1,
    win_left=-1,
    win_right=-1,
    return_softmax_lse=False,
    residual_block_mode=0,
    is_consistent_topk=False,
    attention_out_dtype=None,
    impl="auto",
):
    ...
```

## Description

Each query block attends to its selected KV blocks. First call [generic_block_sparse_attention_metadata](generic_block_sparse_attention_metadata.md) and pass its schedule to the main operator.

```text
scores = scale * Q @ selected_K.T + mask
output = softmax(scores) @ selected_V
lse = logsumexp(scores, dim=-1)
```

For example, let each block hold 4 tokens with 11 visible tokens. With `residual_block_mode=1`, IDs `[0, 1]` and a count of 2 select positions 0 through 7. The operator adds positions 8, 9 and 10.

## Parameters and return value

All tensors must be on the same device. B is the batch size. The ratio of query heads to KV heads (`Hq / Hkv`) must be an integer from 1 to 128. In regular modes, G is the total number of query blocks across requests. In Union mode, G is the number of rows allocated for all groups. K is the number of block ID slots per row and must be positive.

| Parameter | Type and shape | Default | Description |
| --- | --- | --- | --- |
| q | Tensor | Required | Query tensor. See the layouts below |
| k, v | Tensor | Required | Keys and values with the same shape and dtype. See the layouts below |
| sparse_block_idx | int32 `[Hkv,G,K]` | Required | Logical KV block IDs selected for each query block |
| sparse_block_count | int32 `[Hkv,G]` | Required | Number of valid block IDs at the start of each row, at most K |
| block_shape | list[int] `[X,Y]` | Required | X tokens per query block and Y tokens per KV block |
| metadata | int32 `[1024]` | None | Required by CANN. Pass the matching [metadata](generic_block_sparse_attention_metadata.md) output unchanged |
| attn_mask | int32 `[Hkv,G,K*Y]` | None | Required for Union. Must be `None` for `mask_mode=0` or `1`. Bit i marks whether query i in the group can see this column |
| q_dequant_scale, k_dequant_scale, v_dequant_scale | Tensor | None | Dequantization multipliers for Q, K and V. See the quantization table |
| p_quant_scale | fp32 `[1]` | None | Probability multiplier. Required for mode 7, defaults to 16 for mode 6. Omit otherwise |
| cu_seqlens_q, cu_seqlens_kv | int64 `[B+1]` | None | Required for the corresponding TND layout. Cumulative storage lengths start at 0 and end at the total row count. Omit `cu_seqlens_kv` for paged KV |
| seqused_q, seqused_kv | int32 `[B]` | None | Valid lengths per request. Required for BSND and BNSD, optional for TND. Paged KV requires `seqused_kv` |
| block_table | int32 `[B,max_pages]` | None | Required for paged KV. Each row maps logical pages to physical pages. Omit for dense KV |
| layout_q | str | TND | Query layout, one of TND, BSND and BNSD |
| layout_kv | str | PA_BBND | Same as Q, or PA_BBND or PA_BNBD for paged KV |
| layout_sparse_pattern | int | 4 | Only 4 is supported. Query heads sharing a KV head use the same block IDs |
| softmax_scale | float | 0.0 | QK score multiplier. Zero selects `1/sqrt(D)` |
| mask_mode | int | 1 | 0 for no mask, 1 for right-aligned causal masking, 3 for Union. Mode 2 is unavailable |
| quant_mode | int | 0 | 0 for no quantization. See [quantization](#quantization) for other modes |
| dst_type_max | float | 0.0 | CX for mode 4. Zero selects 6, or specify 6 to 12. Must be 0 for other modes |
| softmax_precision | int | 1 | 0 for high precision, 1 for low precision. Use 0 for BF16 on arch22 and for all Union calls |
| win_left, win_right | int | -1 | Reserved window bounds. Leave both at -1 |
| return_softmax_lse | bool | False | Return the log-sum-exp of the attention scores |
| residual_block_mode | int | 0 | 0 selects the tail by ID. 1 adds the visible partial tail automatically. Exclude it from the IDs and counts in mode 1 |
| is_consistent_topk | bool | False | Whether query blocks in each request and KV head share a TopK limit |
| attention_out_dtype | torch.dtype | None | Set to FP16 or BF16 for quantized inputs. Unquantized output has the dtype of Q |
| impl | str | auto | Defaults to `cann_ops_transformer` |

### Unquantized inputs

Q, K and V share the same FP16 or BF16 dtype. Head dimension D ranges from 1 to 256. T counts packed tokens, S is the stored sequence length, H denotes Hq or Hkv, and P counts physical pages.

| Layout | Shape |
| --- | --- |
| TND | `[T,H,D]` |
| BSND / BNSD | `[B,S,H,D]` / `[B,H,S,D]` |
| PA_BBND / PA_BNBD | `[P,128,Hkv,D]` / `[P,Hkv,128,D]` |

Q and dense KV must be contiguous. Only axis 0 of paged KV may be noncontiguous. A page always holds 128 tokens, independently of sparse block width Y. For both paged K and V, `stride(0)` must be at least `128 * Hkv * D` and a multiple of `Hkv * D`.

### Block IDs and lengths

- The first `sparse_block_count` IDs in each row must be nonnegative, strictly increasing and within the visible range. Callers must supply valid IDs, counts, lengths and page entries.
- In causal mode, KV must be at least as long as Q. Query i, numbered from 0, sees `kv_len - q_len + i + 1` tokens.
- For unquantized inputs, X is 1 outside Union mode. Y is a power of two from 1 to 128 on arch22 and any integer from 1 to 128 on arch35.
- In TND, each valid length must fit within the corresponding stored sequence. Regular modes count query blocks using the stored Q lengths, so padding also occupies rows.
- Union requires `[8,Y]`, `residual_block_mode=0` and `is_consistent_topk=False`. Pass the exact mask to the main operator. On arch22, `8 * Hq / Hkv <= 128`.
- Union groups valid queries in sets of eight per request, including any partial group. The total number of groups must be between 1 and G. Block IDs, counts and the mask all have size G along the second axis. For example, requests with 9 and 3 valid queries form `2 + 1 = 3` groups. With `G=4`, only the first 3 rows are used, in request order.

<a name="quantization"></a>

### Quantization modes

Specify an output dtype for quantized inputs. The table summarizes the modes. See the [CANN quantization specification](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md) for all layout, scale and rounding constraints.

| quant_mode | Architecture | Inputs and scales |
| --- | --- | --- |
| 4 | arch35 | Packed FP4 Q/K/V with two values per byte and last dimension `D/2`. D is 192 or 256. Q/K use E8M0 scales of shape `shape[:-1] + [D/64,2]`. V uses per-channel scales |
| 5 | arch35 | FP8 E4M3, D = 128. Omit all scales. Low precision supports only TND / PA_BBND without LSE |
| 6 | arch35 | FP8 E4M3. Q/K use E8M0 scales of shape `shape[:-1] + [ceil(D/64),2]`. V uses per-channel scales |
| 7 | arch22 | INT8. Provide all four scale tensors with finite positive FP32 values. CANN 9.2.0 requires all four tensors to be contiguous. Q uses `q.shape[:-1]`. K uses `[P,Hkv,128]` for paged KV, `[Hkv,Tkv]` for TND and `[B,Hkv,Sk]` for other dense layouts. V uses `[Hkv,D]` and P uses `[1]` |
| 8 | arch35 | FP8 Q and packed FP4 K/V. D = 128 and block shape `[1,128]`. Only K/V use BF16 scales. Replace the last dimension of each K/V shape with 8 |

Use `softmax_precision=0` for modes 4, 6, 7 and 8. For modes 4 and 6, paged V uses E8M0 scales of shape `[P,2,Hkv,D,2]` for PA_BBND or `[P,Hkv,2,D,2]` for PA_BNBD.

### Return values

| Return value | Type and shape | Description |
| --- | --- | --- |
| attention_out | FP16 / BF16 | Same layout as Q with logical head dimension D |
| softmax_lse | FP32 | `[T,Hq,1]` for TND and `[B,Hq,Sq,1]` for BSND or BNSD. Empty `[0]` when disabled |

## cann_ops_transformer backend

CANN 9.2.0 uses `ops-transformer` bundled in the wheel. CANN 9.3.0 uses the system `cann_ops_transformer.ops`. Other versions raise an error. Both operators must come from the same package.

## torch_native backend

An independent FP32 reference for unquantized TND / PA_BBND, `X=1`, `mask_mode=0/1` and both tail modes. Query segments must be fully used. This implementation ignores the schedule and reads lengths and counts on the host for accuracy checks.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)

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
q = torch.randn(1, 3, 256, dtype=torch.bfloat16, device="npu")
k = torch.randn(1, 128, 1, 256, dtype=q.dtype, device="npu")
v = torch.randn_like(k)
out, lse = generic_block_sparse_attention(
    q, k, v, ids, counts, [1, 4],
    metadata=metadata,
    block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"),
    **options,
)
assert out.shape == q.shape and lse.numel() == 0
```
