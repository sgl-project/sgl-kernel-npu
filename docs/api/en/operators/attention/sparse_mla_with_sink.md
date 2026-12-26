# sparse_mla_with_sink

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| triton | Supported | Supported |
| torch_native | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

def sparse_mla_with_sink(
    query, key, query_rope, key_rope, indices, lengths, sink, scale_value,
    *, actual_seq_lengths_query, actual_seq_lengths_kv,
    block_table=None, impl="auto",
): ...
```

The default auto selects triton on arch22 and arch35. All tensors must share a device. Triton requires an NPU. torch_native also accepts CPU tensors. Prefer contiguous KV tensors on both architectures. Use the same sequence order in both length vectors. B is batch size.

## Description

For each query and head, include only the first lengths[t] selected positions. Add one zero-value logit sink[h] to the softmax denominator. The caller supplies causal, unique positions within each request, including any window. The operator performs no causal filtering or deduplication. Empty rows return zero.

For query row t and local head h, i ranges over nonnegative positions in the first lengths[t] entries. Negative entries are ignored. key_i and key_rope_i denote the latent and rotary vectors at position i.

```text
score_i = scale_value * (dot(query, key_i) + dot(query_rope, key_rope_i))
out = sum(exp(score_i) * key_i) / (exp(sink[h]) + sum(exp(score_i)))
```

## Parameters and return value

| Parameter | Type and shape | Description |
| --- | --- | --- |
| query | BF16 [T,H,512] | TND, H = 1…64 or 128 |
| key | BF16 [S,1,512] / [P,L,1,512] | Shared K/V. TND or PA_BSND. Use nonempty storage for live queries. L is a multiple of 16 in [16,1024]. |
| query_rope | BF16 [T,H,64] | Rotated query channels |
| key_rope | BF16 [S,1,64] / [P,L,1,64] | Rotated key channels in key layout |
| indices | int32 [T,K] | Request-local token IDs. Never pass physical slots. |
| lengths | int32 [T] | Live counts in [0,K]. Trailing IDs are ignored. |
| sink | FP32 [H] | Finite per-head logits in natural log units |
| scale_value | float | Finite score multiplier |
| actual_seq_lengths_query | int32 [B] | Cumulative query ends, last equals T |
| actual_seq_lengths_kv | int32 [B] | Cumulative KV ends in TND, individual lengths with paging |
| block_table | int32 [B,N] / None | Logical to physical page mapping. Default None selects TND. |
| impl | str | auto (default), triton, torch_native |

**Return value**

| Type and shape | Description |
| --- | --- |
| BF16 [T,H,512] | Latent output before value up-projection on the query device |

For SGLang, pass the [T,K] indices and [T] lengths directly before `_expand_dsa_sparse_indices`. When pairing with `append_window_to_topk`, use request-local prefix IDs and zero ragged offsets so that the window stays request-local. Let the block table translate positions exactly once.

## triton backend

On arch22, CANN sparse attention rounds the intermediate output to BF16. Triton multiplies it by sigmoid((max - sink) + log(sum)) in FP32 and casts back to BF16.

On arch35, Triton resolves request-local indices and directly gathers small batches. Larger batches use index_select. NPU batched matrix multiplication produces FP32 logits. Softmax includes the sink explicitly, then FP32 probabilities weight the latent values before BF16 output.

## torch_native backend

An independent PyTorch reference gathers selected keys, appends sink logits explicitly and computes softmax and weighted values in FP32. Final rounding may differ from triton.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

def bf(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

n = torch.tensor([128], dtype=torch.int32, device="npu")
out = sparse_mla_with_sink(
    bf(1, 8, 512), bf(128, 1, 512), bf(1, 8, 64), bf(128, 1, 64),
    torch.arange(128, dtype=torch.int32, device="npu")[None, :],
    n, torch.zeros(8, dtype=torch.float32, device="npu"), 576**-0.5,
    actual_seq_lengths_query=torch.ones_like(n), actual_seq_lengths_kv=n,
    impl="auto",
)
assert out.shape == (1, 8, 512)
```
