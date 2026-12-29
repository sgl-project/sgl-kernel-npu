# Mixed-quant shared-KV attention

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer_a3_int8` | A3, CANN 9.2.0 only | unsupported |
| `cann_ops_transformers_cann920` | unsupported | supported |
| `ops_transformers_cann910` | unsupported | supported |
| `ascendc` | unsupported | supported |
| `torch_native` | unsupported | supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import mixed_quant_sparse_flash_mla

def mixed_quant_sparse_flash_mla(q, *, quant_mode=1, rope_head_dim=64, cmp_ratio=1, softmax_scale=1.0, impl='auto', **kwargs):
    ...
```

On arch35, `auto` uses the original bindings on CANN 9.1 and the bundled `cann_ops_transformers_cann920` on CANN 9.2.x and 9.3.x. Execution failures propagate to the caller.

## Description

The migrated layout has 448 NoPE and 64 RoPE features. Reader and writer must use the same SDK-selected packing.

Dequantize each 64-value NoPE group as `K = payload × scale`, concatenate the unquantized RoPE tail, then apply sparse attention. CANN 9.1 rows are 640 bytes with E8M0 scales; released rows are 608 bytes with BF16 scales.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| q | Tensor | required | [T,H,D] TND or [B,S,H,D] BSND; NPU in production |
| quant_mode | int | 1 | Packed KV attention: 1 (both A3 INT8 and arch35 FP8) |
| rope_head_dim | int | 64 | 64 RoPE features in the migrated mixed-quant layout |
| cmp_ratio | int | 1 | Compression ratio for compressed-KV visibility |
| softmax_scale | float | 1.0 | Multiplier on QK logits before softmax |
| impl | str | 'auto' | Registered implementation; auto selects the SDK path; never falls back to torch_native. |

### Keyword arguments

| Name | Type | Contract |
| --- | --- | --- |
| ori_kv / cmp_kv | Tensor / None | Original/optional compressed paged KV [pages,page_size,1,D]; BF16 or SDK-selected packed bytes. |
| ori_block_table / cmp_block_table | int32 Tensor / None | [B,max_pages] logical-to-physical page tables. |
| cu_seqlens_q / seqused_q | int32 Tensor / None | [B+1] cumulative query offsets / [B] query lengths. |
| seqused_ori_kv / seqused_cmp_kv / cmp_residual_kv | int32 Tensor / None | [B] original/compressed/residual KV lengths; configure consistently with cmp_ratio. |
| ori_sparse_indices / cmp_sparse_indices | int32 Tensor / None | Logical Top-K positions; -1 padding. |
| ori_topk_length / cmp_topk_length | int32 Tensor / None | Per-row valid Top-K lengths; CANN 9.1 support is restricted. |
| sinks | Tensor / None | Optional per-head softmax sink logits. |
| metadata | Tensor / DSV4SparseMLAMetadata / None | Build with matching metadata implementation; native bytes are not reference descriptors. |
| softmax_scale / cmp_ratio | float / int | Attention scale / compression ratio; reference defaults 1.0 / 1. |
| ori_mask_mode / cmp_mask_mode | int | Reference supports original explicit 0 or SWA 4; compressed 0 or causal 3. |
| ori_win_left / ori_win_right | int | Original visibility window; reference defaults 127 / 0. |
| layout_q / layout_kv | str | Reference defaults TND / PA_BBND; BSND queries also supported. |
| return_softmax_lse | bool | Default False; unused LSE is an empty FP32 tensor. |
| quant_mode / rope_head_dim | int / int | Mixed-quant mode 1 and 64 RoPE features in the migrated layout. |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| out | Tensor | Query token/head geometry with KV value width, query activation dtype. |
| lse | FP32 Tensor | Per-query/head LSE if requested, otherwise empty. |

## cann_ops_transformer_a3_int8

A3, CANN 9.2.0 only. Use BF16 `q`, `quant_mode=1` and `rope_head_dim=64`. The [matching writer](../mem_cache/kv_compress_epilog.md) produces `ori_kv` and optional `cmp_kv` as `int8 [pages,page_size,1,608]`. Do not substitute same-width FP8 rows. Use the [matching schedule](mixed_quant_sparse_flash_mla_metadata.md); pass page tables, sparse positions, `sinks` and `softmax_scale` to compute only.

## cann_ops_transformers_cann920

CANN 9.2.x and 9.3.x use the same bundled DSV4 binding and 608-byte packed KV format on arch35.

## ops_transformers_cann910

Source: [ops-transformer experimental](https://gitcode.com/cann/ops-transformer/tree/6f0d3ec620b338cab4f2d00322ff2e0d141419d2/experimental/attention/kv_quant_sparse_attn_sharedkv). The kernel source is experimental ops-transformer. Its custom_ops Python/C++ bridge may be distributed from cann-recipes-infer; the implementation name records kernel provenance, not the bridge package name. Requires window-only original-KV inputs. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## ascendc

Source: [sgl-kernel-npu DSpark device kernel](https://github.com/sgl-project/sgl-kernel-npu/blob/26ec66efe01f8acef43db55da679107702876b23/csrc/kv_quant_sparse_attn_sharedkv/op_kernel/kv_quant_sparse_attn_sharedkv.cpp). The C++ wrapper directly launches the checked-in Ascend C kernel; this is not inferred from the Torch namespace. Requires explicit sparse original-KV inputs. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## torch_native

Independent eager PyTorch reference for correctness; never an automatic production or graph-capture fallback. Metadata descriptors are not native tiling bytes. Modes outside the documented reference domain are rejected.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import mixed_quant_sparse_flash_mla

q = torch.randn(1, 1, 512, device="npu", dtype=torch.bfloat16)
i32 = lambda values: torch.tensor(values, device="npu", dtype=torch.int32)
kw = dict(cu_seqlens_q=i32([0, 1]), seqused_ori_kv=i32([1]),
          ori_block_table=i32([[0]]), layout_q="TND", layout_kv="PA_BBND",
          ori_mask_mode=4, cmp_mask_mode=3, cmp_ratio=1)
from sgl_kernel_npu.operators.mem_cache import get_npu_kv_quant_path, kv_compress_epilog
path = get_npu_kv_quant_path()  # arch35 only.
cache = torch.empty(1, 128, 1, path.packed_dim(448, 64), device="npu", dtype=torch.uint8)
kv_compress_epilog(cache, q[:, 0], i32([0]), impl="auto")
kw.update(quant_mode=1, rope_head_dim=64)
out, lse = mixed_quant_sparse_flash_mla(q, ori_kv=cache, impl="torch_native", **kw)
```

Build/install the current wheel and initialize the SDK first. The example demonstrates the API; it does not establish NPU accuracy, performance or model inference.

```bash
python3 -m pytest tests/python/operators/attention/test_mixed_quant_sparse_flash_mla.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```

[Upstream operators](https://github.com/Ascend/ops-transformer)
