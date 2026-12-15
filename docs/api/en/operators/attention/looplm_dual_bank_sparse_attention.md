# looplm_dual_bank_sparse_attention

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `cce` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

Validated on CANN 9.2 (arch35). Model accuracy is validated only on GLM-5.4;
other models must be validated independently when integrating.

## Signature

```python
from sgl_kernel_npu.operators.attention import (
    build_loop_window_indices,
    looplm_dual_bank_sparse_attention,
)

def looplm_dual_bank_sparse_attention(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    scale,
    *,
    impl="auto",
    current_block_table=None,
    return_stats=True,
    enable_split_k=False,
):
    ...
```

`actual_seq_qlen` holds **cumulative** query lengths (the Ascend
`actual_seq_lengths_query` convention): entry `b` is the inclusive end of
request `b`'s rows in the flattened TND buffer, so request `b` owns rows
`[actual_seq_qlen[b-1], actual_seq_qlen[b])` and rows at or past the last
entry are padding. This is what SGLang's attention metadata already carries;
the operator reads it directly and runs no metadata op on it.

`return_stats=False` returns `out` only (bit-identical to the `out` of the
3-tuple) and skips the softmax max/sum, including their allocation.

`current_block_table` is the **current bank's** own page table: under hybrid
SWA the current layer lives in the window sub-pool, whose page-id space (and
table width) differs from the full-length pool, so it must be passed
separately. It defaults to `block_table`, which is only correct when both
banks share one page-id space (one pool).

`auto` selects `cce` on arch35 (3510, Ascend 950); other architectures are
unsupported. Pass `impl="cce"` for the fused CCE kernel or
`impl="torch_native"` for the PyTorch reference (arch35 only). An unavailable
implementation raises instead of falling back.

The CCE operator is registered as
`torch.ops.cce.looplm_dual_bank_sparse_attention` (three outputs) and
`torch.ops.cce.looplm_dual_bank_sparse_attention.out_only` (`out` only).
Prefer the public function above so generation checks and implementation
selection apply.

## Description

The operator implements the loop-layer attention of the GLM loop
transformer (LoopLM): every query token of a later loop pass attends to two
KV banks in a single softmax:

- **Bank 1 (prefix bank)**: the paged KV pool of the paired cycle-0 slot's
  layer, read at the top-K logical positions given by `topk_indices`;
- **Bank 2 (current bank)**: the current layer's paged KV pool, read at the
  causal sliding-window logical positions given by `window_indices`.

The selected KV of both banks share one union softmax (V is the latent
itself, i.e. absorbed MLA):

```text
scores    = scale * (q_nope @ k_nope^T + q_rope @ k_rope^T)   # per selected position
out       = softmax(scores) @ v                                # single softmax over the union
lse       = max(scores) + log(sum(exp(scores - max(scores))))
```

Index values are per-request logical token positions resolved through each
bank's own table: `phys = table[b, i // Bs] * Bs + i % Bs`; entries that are
`-1` or beyond the request's valid KV length are masked. Page ids are a
caller/framework guarantee; an out-of-pool page id is clamped to the reserved
row 0 only to keep the read in bounds and is not masked. Bank 1 resolves
through `block_table` (the full-length pool), bank 2 through
`current_block_table` (the current layer's pool, i.e. the window sub-pool
under hybrid SWA). Both banks share the TND varlen metadata.

Returns `(out, softmax_max, softmax_sum)`;
`softmax_max + log(softmax_sum)` is the natural-log LSE. A fully masked row
returns `out=0`, `softmax_max=-inf` and `softmax_sum=0`.

Trailing DP/graph padding rows (`t >= actual_seq_qlen[-1]`) are legal in a
TND buffer: every implementation computes them with clamped reads and masks
their outputs to `out=0`, `softmax_max=-inf`, `softmax_sum=0` — the same
encoding as a fully masked row — so no meaningless values reach downstream
collectives. Callers may also slice the padding away before or after the
call. The values of `actual_seq_qlen` are never read on the host (no sync,
graph-safe): they must be non-decreasing int32 with the last entry at most
`T`, and that is a caller guarantee.

## Parameters and returns

`T` is the total number of packed TND query tokens, `B` the batch (request)
count, `H` the query head count, `D` the latent width (kv_lora_rank), `D_r`
the rope width, `K` the top-k length, `W` the window width, `P` the pool
page count and `Bs` the page size.

| Parameter | Shape | Type/default | Description |
| --- | --- | --- | --- |
| `query` | `[T, H, D]` | BF16 | q_nope, packed TND rows. |
| `query_rope` | `[T, H, D_r]` | BF16 | q_pe. |
| `prefix_kv` | `[P1, Bs, 1, D]` or fp8 `[P1, Bs, 1, 656]` | BF16, or uint8 / `float8_e4m3fn` | Bank-1 latent paged pool (PA_BSND); fp8 uses the packed record described below. |
| `prefix_kr` | `[P1, Bs, 1, D_r]` | BF16 | Bank-1 rope paged pool; must be empty for fp8 KV. |
| `current_kv` | `[P2, Bs, 1, D]` or fp8 `[P2, Bs, 1, 656]` | BF16, or uint8 / `float8_e4m3fn` | Bank-2 latent paged pool (PA_BSND); fp8 uses the packed record described below. |
| `current_kr` | `[P2, Bs, 1, D_r]` | BF16 | Bank-2 rope paged pool; must be empty for fp8 KV. |
| `topk_indices` | `[T, 1, K]` | INT32 | Bank-1 logical positions, `-1` masked. |
| `window_indices` | `[T, 1, W]` | INT32 | Bank-2 logical positions (causal window), `-1` masked. |
| `block_table` | `[B, max_pages]` | INT32 | Bank-1 (prefix, full pool) request-to-page mapping. |
| `current_block_table` | `[B, max_pages_cur]` | INT32, defaults to `block_table` | Bank-2 (current) page table; under hybrid SWA this is the window sub-pool table and its width may differ. |
| `actual_seq_qlen` | `[B]` | INT32 | **Cumulative** query lengths: entry `b` is the inclusive end of request `b`'s TND rows (`[ends[b-1], ends[b])`); non-decreasing, last entry at most `T`, rows past it are padding. |
| `actual_seq_lengths_kv` | `[B]` | INT32 | Per-request valid KV lengths. |
| `scale` | — | float | Softmax scale, finite and positive. |
| `impl` | — | `"auto"` | Keyword-only: `auto`, `cce`, `torch_native`. |
| `return_stats` | — | `True` | Keyword-only. `False` returns `out` only and skips the softmax max/sum. |
| `enable_split_k` | — | `False` | Keyword-only. `True` uses split-K for decode (each token's bank-1 tile stream is split across several jobs and merged by one vector kernel); `False` is the original single-pass form. Both fp8 and bf16 support it, and both forms are compiled into each variant. |

With fp8 KV, `prefix_kv` and `current_kv` are the arch35 packed record
`[P, Bs, 1, 656]`: `[latent 512B e4m3 | rope 128B bf16 | 4 x fp32
per-128 scales]`. `*_kr` must be empty, and the CCE backend also requires
both pools to use the same fp8 dtype. The record's last dimension must be
contiguous, `stride[0] == Bs * stride[1]`, and the row pitch must be a
positive multiple of 4 bytes with a 4B-aligned base address.

| Return | Shape | Type |
| --- | --- | --- |
| `attention_out` | `[T, H, D]` | Same as `query` |
| `softmax_max` | `[1, T, H]` | FP32 (omitted when `return_stats=False`) |
| `softmax_sum` | `[1, T, H]` | FP32 (omitted when `return_stats=False`) |

### build_loop_window_indices

```python
def build_loop_window_indices(positions, window) -> Tensor
```

Builds `[T, 1, window]` causal-window indices (INT32) from `[T]` sequence
positions: column j holds `positions[t] - (window - 1) + j`, with `-1`
before the sequence start. All loop layers of one forward pass share a
single result: build once per forward and reuse per layer.

## CCE backend (arch35 only)

The CCE implementation is fused: one online softmax over a single candidate
stream of bank-1 tiles (K/BN) followed by bank-2 tiles (W/BN), with no
cross-bank merge. Input contract:

| Input/setting | CCE requirement |
| --- | --- |
| `query` / `query_rope` | BF16 `[T, 64, 512]` / `[T, 64, 64]`, `T >= 1` (`T = 0` returns empty tensors). |
| KV pools | BF16 PA_BSND `[P, Bs, 1, 512]` / `[P, Bs, 1, 64]`, one shared page size; or the fp8 packed record `[P, Bs, 1, 656]` (uint8 / `float8_e4m3fn`) with empty `*_kr`. Each pool may be a strided view of a packed row (e.g. the 576-wide SGLang MLA row): the last dimension must be contiguous, `stride[0] == Bs * stride[1]`, and the row pitch `stride[1]` must be a positive multiple of 16 elements for bf16 or 4 bytes for fp8, with a 4B-aligned base address for fp8. The four pools are pitched independently. |
| `topk_indices` | INT32 `[T, 1, 2048]`. |
| `window_indices` | INT32 `[T, 1, 128]`. |
| Indices/page table/lengths | INT32, contiguous, 32B-aligned base addresses. |
| `scale` | Finite positive scalar (runtime value). |
| KV length ceiling | The page table must cover each request's `actual_seq_lengths_kv`; page ids and lengths are caller/framework guarantees (the kernel only clamps malformed ids for memory safety). |
| Backward/in-place | Forward only. |

For anything outside this contract, call `torch_native` instead.

Numerical note: for bf16 KV the softmax uses a fixed-reference online frame
whose reference is the row max of the first tile with any valid candidate
(leading fully-masked tiles never degenerate the reference to 0); logits
exceeding that reference by ~88 or more overflow exp() (unreachable for bf16
inputs at scale~1/16). The fp8 variant instead runs an extra gather+QK pass
to compute the global row max and uses it as the exp reference (the SDK
`kv_quant_sparse_flash_attention` semantics), so every exp argument is <= 0
and the first-tile envelope does not apply.

## torch_native backend

`torch_native` is the independent PyTorch reference: fp32 scores and
softmax, one partial attention per bank, and an LSE merge of the two. It is
available on arch35, dequantizes the fp8 packed record before the attention,
and applies the same padding-row masking as CCE (padding rows return `out=0` /
`softmax_max=-inf` / `softmax_sum=0`). It is an accuracy reference, not a
graph-compatible fallback.

## Example

```python
import torch
from sgl_kernel_npu.operators.attention import (
    build_loop_window_indices,
    looplm_dual_bank_sparse_attention,
)

# Decode: two requests with one query token each, KV lengths 3000 / 2600.
positions = torch.tensor([2999, 2599], dtype=torch.int32, device="npu")
window_indices = build_loop_window_indices(positions, 128)  # [2, 1, 128]

out, softmax_max, softmax_sum = looplm_dual_bank_sparse_attention(
    query, query_rope,            # [2, 64, 512] / [2, 64, 64] bf16
    prefix_kv, prefix_kr,         # bank-1 pools [P, 128, 1, 512] / [P, 128, 1, 64]
    current_kv, current_kr,       # bank-2 pools, same layout
    topk_indices,                 # [2, 1, 2048] int32
    window_indices,               # [2, 1, 128] int32
    block_table,                  # [2, max_pages] int32
    torch.tensor([1, 1], dtype=torch.int32, device="npu"),
    torch.tensor([3000, 2600], dtype=torch.int32, device="npu"),
    1.0 / 16.0,
    impl="cce",
)
lse = softmax_max + torch.log(softmax_sum)
```
