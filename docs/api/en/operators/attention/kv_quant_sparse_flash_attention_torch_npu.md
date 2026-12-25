# kv_quant_sparse_flash_attention_torch_npu

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ops-transformer` | Supported | Supported |
| `ascendc` | Unsupported | Shared FP8 KV, RoPE64 |
| `torch_native` | Supported | Supported |

## Signature

On arch35, `auto` selects `ascendc` for the SGLang shared FP8 KV path.
This uses TND BF16 Q (576 channels), PA_BSND E4M3 KV (656 bytes per row,
optionally stored as uint8), 128-channel quantization tiles, RoPE64 and
`sparse_mode=3`. K and V must be the same tensor. SGLang can pass its
combined Q without specifying `impl`.

On arch22 or with separate K/V, other layouts or additional SDK options,
`auto` keeps using `ops-transformer`. Explicit `impl="ascendc"` rejects
incompatible inputs. Kernel errors propagate directly. Use
`impl="ops-transformer"` to explicitly select the vendor implementation.

```python
from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention_torch_npu


def kv_quant_sparse_flash_attention_torch_npu(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    key_quant_mode,
    value_quant_mode,
    *,
    impl="auto",
    **kwargs
): ...
```

## Description

Computes scaled attention over positions chosen by sparse_indices, using the SDK's quantized key/value encoding. Attention is evaluated after dequantization over the selected set only. In MLA mode the query includes a rotary tail, while the returned value dimension is the latent width.

## Parameters and return value

Tensor arguments use the same NPU device unless the table specifies host metadata. The examples exercise one SDK-supported configuration.

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `query` | Tensor | [B, Sq, Hq, D + Dr], BF16 in the example | Required | Concatenated latent and rotary query for MLA. |
| `key`, `value` | Tensor | paged [P, L, Hkv, ...], INT8 in the vendor example | Required | Separate K and V arguments. The example stores the INT8 key, BF16 rotary bytes and FP32 scales together in key. |
| `sparse_indices` | Tensor | [B, Sq, Hkv, K], INT32 | Required | Selected logical KV positions for each query and KV head. |
| `scale_value` | float | - | Required | Factor applied to the attention logits. |
| `key_quant_mode`, `value_quant_mode` | int | - | Required | Vendor encoding modes, both 2 for the INT8 example. |
| `block_table`, `actual_seq_lengths_query`, `actual_seq_lengths_kv` | Tensor or None | [B, max_pages], [B], [B], INT32 | `None` | Optional paged metadata. Required by the example. |
| `layout_query`, `layout_kv`, `attention_mode` | str, str, int | - | `"BSND"` / `0` | Optional SDK settings. Example uses BSND, PA_BSND and MLA mode 2. |
| `rope_head_dim`, `tile_size`, `quant_scale_repo_mode` | int | - | `64` / `128` / `1` | Optional rotary width, quantization tile width and scale storage mode. Values must match how key is encoded. |
| `impl` | str | - | `"auto"` | `auto`, `ops-transformer`, `ascendc`, `torch_native`. |
| `**kwargs` | dict | - | - | Additional supported TorchNPU keyword arguments. The linked vendor contract specifies their defaults and constraints. |

| Return value | Type | Shape / dtype | Description |
| --- | --- | --- | --- |
| `out` | Tensor | [B, Sq, Hq, D] with BF16 in the example | Attention output on the input NPU. For MLA, D excludes the rotary tail. |

## ascendc backend

The `kv_quant_sparse_flash_attention_causal` binding returns only the BF16
attention output. Pass BF16 Q `[T, H, 576]`, shared E4M3 KV `[P, L, 1, 656]`
and int32 indices `[T, 1, K]`. Each record holds 512 E4M3 values, 64 BF16
rotary components and four FP32 scales. Each group of 128 values is multiplied
by its scale and cast to BF16. Both quantization modes are 2 with inline scales.

Supply int32 page tables, cumulative query lengths and live KV lengths per
request. Put causally visible indices first and pad the suffix with `-1`.
The kernel applies the causal bound per query and excludes padding. Empty rows
return zeros. The output has shape `[T, H, 512]`. For softmax statistics use
[the split-query API](kv_quant_sparse_flash_attention.md).

### Ascend 950 example

Here a draft query reuses 128 indices at a live KV length of 134. Omitting
`impl` selects the same implementation.

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention_torch_npu

q = torch.randn(1, 8, 576, dtype=torch.bfloat16, device="npu")
rows = torch.zeros(2, 128, 1, 656, dtype=torch.uint8)
rows[..., :512] = torch.randn(2, 128, 1, 512).to(torch.float8_e4m3fn).view(torch.uint8)
rows[..., 640:].view(torch.float32).fill_(0.125)
kv = rows.npu().view(torch.float8_e4m3fn)
indices = torch.full((1, 1, 2048), -1, dtype=torch.int32)
indices[0, 0, :128] = torch.arange(128)

out = kv_quant_sparse_flash_attention_torch_npu(
    q, kv, kv, indices.npu(), 0.0625, 2, 2,
    block_table=torch.tensor([[0, 1]], device="npu", dtype=torch.int32),
    actual_seq_lengths_query=torch.tensor([1], device="npu", dtype=torch.int32),
    actual_seq_lengths_kv=torch.tensor([134], device="npu", dtype=torch.int32),
    layout_query="TND", layout_kv="PA_BSND", sparse_block_size=1,
    sparse_mode=3, attention_mode=2, quant_scale_repo_mode=1,
    tile_size=128, rope_head_dim=64, impl="ascendc",
)
assert out.shape == (1, 8, 512)
```

## ops-transformer backend

Calls `torch_npu.npu_kv_quant_sparse_flash_attention`. Shape, dtype and layout combinations follow the installed SDK. Uses the vendor signature with separate key and value parameters, including the requested quantization modes. Call the packed FP8 repository API only with its own cache layout and signature. [TorchNPU reference](https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/test/test_custom_ops/test_npu_kv_quant_sparse_flash_attention.py) [CANN ops-transformer source](https://gitcode.com/cann/ops-transformer/tree/7326dcc4f1e2dde5d2a802458877f927570267d1/attention/kv_quant_sparse_flash_attention)

## torch_native backend

Decodes packed per-tile INT8 or E4M3 KV records with scales stored in the same record and computes sparse MLA for TND or BSND queries and PA_BSND caches.

## INT8 example with ops-transformer

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention_torch_npu

b, pages, page, h, d, dr, tile = 4, 128, 256, 128, 512, 64, 128
q = torch.randn((b, 1, h, d + dr), dtype=torch.bfloat16, device="npu")
value = torch.zeros((pages, page, 1, d), dtype=torch.int8, device=q.device)
key_rope = torch.zeros((pages, page, 1, dr), dtype=q.dtype, device=q.device)
scales = torch.ones((pages, page, 1, d // tile), dtype=torch.float32, device=q.device)
key = torch.cat((value, key_rope.view(torch.int8), scales.view(torch.int8)), dim=-1)
positions = torch.arange(2048, dtype=torch.int32, device=q.device).view(1, 1, 1, -1)
positions = positions.expand(b, 1, 1, -1).contiguous()
table = torch.arange(pages, dtype=torch.int32, device=q.device).reshape(b, -1)
q_lens = torch.ones((b,), dtype=torch.int32, device=q.device)
kv_lens = torch.full((b,), 4096, dtype=torch.int32, device=q.device)
out = kv_quant_sparse_flash_attention_torch_npu(
    q,
    key,
    value,
    positions,
    (d + dr) ** -0.5,
    2,
    2,
    block_table=table,
    actual_seq_lengths_query=q_lens,
    actual_seq_lengths_kv=kv_lens,
    layout_query="BSND",
    layout_kv="PA_BSND",
    attention_mode=2,
    quant_scale_repo_mode=1,
    tile_size=tile,
    rope_head_dim=dr,
    impl="ops-transformer",
)
```
