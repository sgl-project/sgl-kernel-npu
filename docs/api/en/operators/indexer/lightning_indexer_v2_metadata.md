# lightning_indexer_v2_metadata

The CANN **9.2.0** backend is registered for arch22 and arch35.

See [lightning_indexer_metadata in the CANN PyTorch API documentation](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/lightning_indexer_v2/docs/torchapi_lightning_indexer.md#lightning_indexer_metadata).

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | Supported | Supported |

## Signature

On CANN 9.2.0, `auto` selects `cann_ops_transformers_cann920`. There is no automatic fallback.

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

## Description

The metadata operator uses each sample's sequence lengths and the query and key head counts to determine which parts of Q and K each core will process. Pass the result as `metadata` to [lightning_indexer_v2](lightning_indexer_v2.md).

Layers with the same sequence lengths and scheduling parameters can reuse the result. For the main CANN operator, `metadata` is required on arch35 and optional on arch22. On arch22, passing it enables the fast path for eligible inputs when candidate block selection is disabled.

## Parameters and return value

`B` is the batch size. All input tensors must be on the same NPU as the main operator's q tensor.

| Parameter | Type / shape | Default | Description |
| --- | --- | --- | --- |
| num_heads_q | int | Required | Number of query heads, from 1 to 64 |
| num_heads_k | int | Required | Number of key heads. Must be 1 |
| head_dim | int | Required | Dimension of each head. Must be 128 |
| topk | int | Required | Number of key positions to keep per query. The metadata operator accepts values from 1 to 8192 |
| cu_seqlens_q, cu_seqlens_k | int32 `[B+1]` | None | Cumulative lengths starting at 0. Required when the corresponding layout is TND |
| seqused_q, seqused_k | int32 `[B]` | None | Valid query and key lengths per sample. Paged keys require `seqused_k` |
| cmp_residual_k | int32 `[B]` | None | Remainder when dividing each sample's uncompressed key length by `cmp_ratio`. Required when `cmp_ratio > 1` and `mask_mode=3` |
| batch_size | int | None | Number of samples. The operator infers B from the shape of `seqused_q` when provided. Without `seqused_q`, it uses `batch_size` for BSND and the number of elements in `cu_seqlens_q` minus 1 for TND |
| max_seqlen_q | int | None | Maximum query length. For BSND, pass `q.shape[1]`. For TND, omitting it is equivalent to passing -1 |
| max_seqlen_k | int | None | Maximum key length. For BSND, pass `k.shape[1]`. For TND or PA_BBND, omitting it is equivalent to passing -1 |
| layout_q | str | None | Query layout. Defaults to BSND. Also accepts TND |
| layout_k | str | None | Key layout. Defaults to BSND. Must match the query layout unless the keys use the paged layout PA_BBND |
| mask_mode | int | None | Defaults to 0 for no mask. 3 applies a causal mask aligned to the bottom right |
| cmp_ratio | int | None | Key compression ratio. Defaults to 1 for no compression. The metadata operator accepts values from 1 to 128 |
| impl | str, keyword-only | auto | auto / cann_ops_transformers_cann920 |

### Using metadata with the main operator

- Use the same sequence lengths, layouts, head counts, `topk`, `cmp_ratio`, and `mask_mode` in both calls. The main operator currently accepts only `seqused_q=None`, so omit `seqused_q` here too. For BSND queries, pass `batch_size=B` explicitly.
- The main operator in `sgl-kernel-npu` accepts `topk` values from 1 to 2048 and the additional values 3072, 4096, 5120, 6144, 7168, and 8192. In candidate block mode, the maximum is 2048. `cmp_ratio` must be a power of 2 from 1 to 128.
- For BSND, only the metadata operator needs the maximum lengths. In the example below, the query length is 1 and the key length is 512, so pass `max_seqlen_q=1` and `max_seqlen_k=512` here. Leave `max_seqlen_q` at its default of `-1` when calling the main operator.

### Return value

| Return value | Type / shape | Description |
| --- | --- | --- |
| metadata | 1D int32 tensor | Contiguous tensor on the same NPU as the inputs. Pass it unchanged to the main operator |

The upstream documentation lists 2048 elements. The bundled [CANN PyTorch implementation](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/lightning_indexer_v2/torch_extension/lightning_indexer.py#L19-L26) computes the actual length from the device core counts by rounding `8 * (cube_core_num + vector_core_num)` up to a multiple of 1024. Do not pad or truncate the result.

## cann_ops_transformers_cann920 backend

This backend runs `aclnnLightningIndexerV2Metadata` on the AICPU. The operator leaves inputs unchanged and has no separate `torch_native` implementation.

This backend requires CANN 9.2.0. The `ops_transformer` build profile bundles the matching vendor package, bindings, LICENSE, manifest, and AICPU resources for metadata in the wheel. The first call may JIT-compile the C++ bindings. This requires a compiler and compatible versions of PyTorch and `torch_npu`.

## Example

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

Upstream copyright: Huawei Technologies Co., Ltd.; CANN Open Software License Agreement Version 2.0.
