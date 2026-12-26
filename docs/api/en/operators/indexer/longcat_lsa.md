# longcat_lsa

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## Signature

`auto` selects `ascendc`.

```python
from sgl_kernel_npu.operators.indexer import longcat_lsa

def longcat_lsa(query, key, weights, pages, lengths, width, *, metadata=None, impl='auto'): ...
```

Build the optional extension with `SGL_KERNEL_NPU_LONGCAT_LSA=1 python3 setup.py --arch-version 3510`. It uses the CANN 9.2 LightningIndexerV2 device headers on the 28-core Ascend 950 DT 9572. Call `load_longcat_lsa()` before graph capture. A missing extension returns False.

Use BF16 query [T,32,128] and keys [P,128,1,128], FP32 weights [T,32], int32 page IDs [B,N] and total KV lengths [B]. All tensors must be contiguous on one device. Use 1 to 4 requests and width 1 or 4 with T = B × width. Provide valid physical pages for every visible token and at least one mapped page per request. Pass `prepare_longcat_lsa(lengths, width)` once per forward to share device metadata between layers.

The int32 output [T,2048] contains logical token positions. Reserve the first 16 tokens and the latest 1024. Select the remaining 1008 from a 1024-entry history shortlist after excluding sinks. Short rows use -1 padding. Scores tied at the selection boundary can yield different valid IDs.
