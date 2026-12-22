# flash_attn

## Hardware and backend

`auto` and `cann_ops_transformer` select the same Ascend 950 (arch35) backend. The runtime needs CANN 9.2 or newer and a compatible `cann_ops_transformer` extension exporting `flash_attn` and `flash_attn_metadata`. Follow the [CANN API reference][cann] for layout, dtype and shape limits.

## Usage

```python
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata

# q is TND, and k and v are PA_BBND, indexed by block_table.
attrs = dict(
    cu_seqlens_q=cu_q,
    seqused_kv=used_kv,
    max_seqlen_q=max_q,
    mask_mode=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
)
schedule = flash_attn_metadata(num_q_heads, num_kv_heads, head_dim, **attrs)
output, lse = flash_attn(
    q, k, v, block_table=block_table, metadata=schedule,
    softmax_scale=head_dim**-0.5, **attrs,
)
```

The operator computes non-quantized grouped-query attention. For the paged layout shown, Q is `[tokens, query_heads, head_dim]` and K/V are `[pages, page_size, kv_heads, head_dim]`. The integer page table maps each sequence's logical pages to physical cache pages. Cumulative Q lengths and used KV lengths are device int32 tensors. Use the same layout, length and masking attributes when preparing and consuming the [schedule](flash_attn_metadata.md).

The return value is the attention output and the CANN LSE tensor. Set `return_softmax_lse=True` for FP32 log-sum-exp values. The wrapper forwards inputs and return values without casts, tensor copies or Python reads of device lengths. The validation suite covers BF16/FP16 paged decode and BF16 causal prefill, including a ragged prefix case.

[cann]: https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_flash_attn.md
