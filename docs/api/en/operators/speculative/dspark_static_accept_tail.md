# dspark_static_accept_tail

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unverified | Supported |

The default `impl="auto"` selects the same implementation as `"triton"`.
Registration does not establish hardware validation; the table records the
currently verified status.

## Signature

```python
from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

def dspark_static_accept_tail(
    *,
    candidates,
    target_predict,
    seq_lens,
    verify_lens,
    gate,
    correct_len_out,
    bonus_out,
    cap_trim_lens_out,
    commit_lens_out,
    new_seq_lens_out,
    out_tokens_out,
    simulated_correct_len=None,
    bonus_parts=None,
    gated_commit_lens_out=None,
    block_accept_lens_out=None,
    req_pool_indices=None,
    future_seq_lens_out=None,
    future_tokens_out=None,
    impl="auto",
):
    ...
```

## Description

Fuses the DSpark static greedy verify accept tail and its bookkeeping into a
single launch (one Triton program per request row) for graph-safe execution on
NPU. For each row `0 .. bs - 1`, it computes:

- leading draft token matches against `target_predict` (or overrides with
  `simulated_correct_len`),
- bonus token selection from `target_predict` (or reduces `bonus_parts`
  partition maxima, breaking ties to the lowest token ID),
- `commit_lens_out = correct + 1`, `cap_trim_lens_out = 0`, and
  `new_seq_lens_out = seq_lens + commit`,
- committed output tokens in `out_tokens_out[:bs, :T]`,
- optional gated commit lengths `min(commit, verify_lens) * gate`,
- optional `block_accept_lens_out` (equal to `commit`), and
- optional unconditional FutureMap relay scatter to `future_seq_lens_out` and
  `future_tokens_out` indexed by `req_pool_indices`.

Padded capacity rows (`[bs:]`) and columns (`[:, T:]`) remain untouched.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `candidates` | `torch.Tensor` | `[bs, T]`, int32 or int64 | Required | Anchor (col 0) + draft tokens with unit inner stride. |
| `target_predict` | `torch.Tensor` | `[bs * T]`, int32 or int64 | Required | Flattened target argmax token IDs. |
| `seq_lens` | `torch.Tensor` | `[>= bs]`, int32 or int64 | Required | Current sequence lengths prior to commit. |
| `verify_lens` | `torch.Tensor` | `[>= bs]`, int32 or int64 | Required | Per-request verify lengths. |
| `gate` | `torch.Tensor` | `[1]`, int32 | Required | Graph commit gate (`0` or `1`). |
| `correct_len_out` | `torch.Tensor` | `[>= bs]`, int32 or int64 | Required | Output buffer for accepted draft counts (`[:bs]`). |
| `bonus_out` | `torch.Tensor` | `[>= bs]`, int64 | Required | Output buffer for bonus token IDs (`[:bs]`). |
| `cap_trim_lens_out` | `torch.Tensor` | `[>= bs]`, int32 | Required | Output buffer zero-filled for `[:bs]`. |
| `commit_lens_out` | `torch.Tensor` | `[>= bs]`, int32 | Required | Output buffer for commit lengths (`[:bs]`). |
| `new_seq_lens_out` | `torch.Tensor` | `[>= bs]`, int64 | Required | Output buffer for updated sequence lengths (`[:bs]`). |
| `out_tokens_out` | `torch.Tensor` | `[>= bs, T]`, int64 | Required | Output token buffer with unit inner stride (`[:bs]`). |
| `simulated_correct_len` | `torch.Tensor \| None` | `[1]`, int32 or int64 | `None` | Optional simulated accepted draft count override. |
| `bonus_parts` | `tuple \| None` | `(part_val [bs, NSPLIT], part_idx [bs, NSPLIT], vocab)` | `None` | Optional per-split maxima for in-graph simulated bonus reduction. |
| `gated_commit_lens_out` | `torch.Tensor \| None` | `[>= bs]`, int32 | `None` | Optional output buffer for gated commit lengths. |
| `block_accept_lens_out` | `torch.Tensor \| None` | `[>= bs]`, int32 | `None` | Optional output buffer for block accept lengths. |
| `req_pool_indices` | `torch.Tensor \| None` | `[>= bs]`, contiguous 1D | `None` | Request pool slots for FutureMap relay (all-or-none with relay outputs). |
| `future_seq_lens_out` | `torch.Tensor \| None` | `[M]`, contiguous 1D | `None` | FutureMap sequence length relay table. |
| `future_tokens_out` | `torch.Tensor \| None` | `[M]`, contiguous 1D | `None` | FutureMap bonus token relay table. |
| `impl` | `str` | — | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

Return value: `None` (updates output buffers in-place).

## triton backend

Executes `_static_accept_tail_kernel[(bs,)]` in a single Triton launch, replacing
all separate accept, finalize, output-token, gating, and FutureMap scatter ops.

## torch_native backend

PyTorch reference implementation producing bit-identical outputs on CPU or NPU.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

bs, T = 4, 4
target = torch.arange(bs * T, device="npu", dtype=torch.int64)
candidates = torch.zeros((bs, T), device="npu", dtype=torch.int64)
candidates[:, 1:] = target.view(bs, T)[:, :-1]
seq_lens = torch.full((bs,), 128, device="npu", dtype=torch.int64)
verify_lens = torch.full((bs,), T, device="npu", dtype=torch.int32)
gate = torch.tensor([1], device="npu", dtype=torch.int32)

correct_len_out = torch.empty((bs,), device="npu", dtype=torch.int64)
bonus_out = torch.empty((bs,), device="npu", dtype=torch.int64)
cap_trim_lens_out = torch.empty((bs,), device="npu", dtype=torch.int32)
commit_lens_out = torch.empty((bs,), device="npu", dtype=torch.int32)
new_seq_lens_out = torch.empty((bs,), device="npu", dtype=torch.int64)
out_tokens_out = torch.empty((bs, T), device="npu", dtype=torch.int64)
gated_commit_lens_out = torch.empty((bs,), device="npu", dtype=torch.int32)

dspark_static_accept_tail(
    candidates=candidates,
    target_predict=target,
    seq_lens=seq_lens,
    verify_lens=verify_lens,
    gate=gate,
    correct_len_out=correct_len_out,
    bonus_out=bonus_out,
    cap_trim_lens_out=cap_trim_lens_out,
    commit_lens_out=commit_lens_out,
    new_seq_lens_out=new_seq_lens_out,
    out_tokens_out=out_tokens_out,
    gated_commit_lens_out=gated_commit_lens_out,
)
```
