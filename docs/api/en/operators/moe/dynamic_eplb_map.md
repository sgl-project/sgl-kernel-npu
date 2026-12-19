# dynamic_eplb_map

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Verified on A3 | Pending device validation |
| `torch_native` | Verified on A3 | Pending device validation |

## Signature

```python
from sgl_kernel_npu.operators.moe import dynamic_eplb_map

def dynamic_eplb_map(
    topk_ids, topk_weights, logical_to_physical, replica_counts, *,
    rank_invariant=False, samples=None, num_token_non_padded=None,
    count_buf=None, replica_offsets=None, impl="auto",
): ...
```

`auto` selects `triton`, without automatic fallback.

## Description

Map **routed logical** experts after Top-K and before adding shared slots. This is not a gate, a probability-based router, or a second remapping step for already physical IDs. The operator does not draw random numbers, scale weights or maintain placement state.

For token row `r` and slot `j`, let `e = topk_ids[r, j]`. A padding sentinel `-1` indexes the last logical expert, matching PyTorch. Select `u = r` in rank-invariant mode, otherwise `u = samples[r * K + j]`. The physical ID is `logical_to_physical[e, u % replica_counts[e]]`.

For a compact table, concatenate each logical expert's valid prefix in order and pass `replica_offsets` (the exclusive prefix sum of `replica_counts`). The equivalent lookup is `logical_to_physical[replica_offsets[e] + u % replica_counts[e]]`. Build this representation when placement changes, not in the hot path. For captured graphs, refresh IDs, counts and offsets in place together before the next replay. If this is not possible, use the dense representation.

Map all rows, including padding. Set padding weights to zero without rewriting mapped IDs. When `count_buf` is supplied, add one per live slot to its physical expert, including duplicate IDs and zero-weight slots. The caller must not record these routes twice.

## Arguments and returns

All tensors must be on the same device. `T` is the token count (possibly zero), `K` the routed width, `L` the logical expert count, `C` the table width and `P` the physical expert count. Matrices require unit inner stride; row padding is allowed. The caller guarantees valid table contents, bounds and non-aliasing. Device values are not copied to the host for validation.

| Argument | Type | Meaning and constraints |
| --- | --- | --- |
| `topk_ids` | Tensor | int32 `[T, K]`, `1 <= K <= 16`, IDs in `[0, L)` or `-1` on padding rows. |
| `topk_weights` | Tensor | float32 `[T, K]`, inference only. |
| `logical_to_physical` | Tensor | int32 or int64 `[L, C]`, `L, C > 0`, or contiguous compact `[P]` with `1 <= L <= P <= 512`. Physical IDs must be in `[0, P)` and fit int32. |
| `replica_counts` | Tensor | Contiguous int32 or int64 `[L]`; positive counts bounded by `C` for a dense table, summing to `P` for a compact one. |
| `replica_offsets` | Tensor or None | Contiguous int32 `[L]` starts for the compact table. Default `None` for a dense table. |
| `rank_invariant` | bool | Default `False`. `True` selects replicas by token row and forbids `samples`. |
| `samples` | Tensor or None | Contiguous int32 `[T * K]` draws in `[0, 65536)` in row-major order, **including padding**. Default `None`; required when `rank_invariant=False`. |
| `num_token_non_padded` | Tensor or None | One int32 or int64 value in `[0, T]`. Default `None` means all rows are live. |
| `count_buf` | Tensor or None | Contiguous int32 `[P]`, `P > 0`. Incremented in place, never reset. Must not share storage with inputs. Default `None` disables counting. |
| `impl` | str | `auto` (default), `triton`, or `torch_native`. |

| Return | Type | Meaning |
| --- | --- | --- |
| `physical_ids` | Tensor | New int32 `[T, K]` mapped expert IDs. |
| `weights` | Tensor | New float32 `[T, K]` weights with padding zeroed. |

## triton

One NPU launch performs selection, masking and optional int32 atomic accumulation. With counting disabled there is no atomic update. Matrix addressing uses signed int32 element offsets. An empty batch returns empty outputs and leaves the counter unchanged.

## torch_native

The independent PyTorch reference uses advanced indexing, masking and `scatter_add_`. To compare implementations, reuse the same samples and start with independent copies of the same counter.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.moe import dynamic_eplb_map

ids = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32, device="npu")
weights = torch.ones_like(ids, dtype=torch.float32)
mapping = torch.tensor([[2, 0], [1, -1]], dtype=torch.int32, device="npu")
replicas = torch.tensor([2, 1], dtype=torch.int32, device="npu")
counter = torch.zeros(3, dtype=torch.int32, device="npu")
options = dict(
    samples=torch.tensor([1, 7, 8, 9], dtype=torch.int32, device="npu"),
    num_token_non_padded=torch.tensor([1], dtype=torch.int32, device="npu"),
)
args = (ids, weights, mapping, replicas)
out = dynamic_eplb_map(*args, **options, count_buf=counter)
ref = dynamic_eplb_map(*args, **options, impl="torch_native")
torch.testing.assert_close(out, ref, rtol=0, atol=0)
assert counter.cpu().tolist() == [1, 1, 0]
```
