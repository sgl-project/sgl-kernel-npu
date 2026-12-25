# engram_verify_hash

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `auto` / `triton` | Triton | Triton |
| `torch_native` | Tensor reference | Tensor reference |

This table describes implementation scope, not hardware validation results.

## Signature

```python
from sgl_kernel_npu.operators.embedding import engram_verify_hash

def engram_verify_hash(
    input_ids, positions, req_slots, history, token_map, multipliers, primes,
    offsets, pad_id, *, image_token_id=None, mm_pad_shift=None, impl="auto",
):
    ...
```

## Description

Compute Engram embedding row IDs for equal-width target verification. Each
request supplies 4 to 8 consecutive tokens. Predecessors before the request's
block come from `history[req_slots]`, not the previous block. The operation
never updates history: only accepted tokens should be committed by the caller.
This is not a ragged verify, extend or decode operator.

## Inputs and output

All tensors are contiguous on one device. `T` is the token count and `B` the
request count. An empty batch returns an empty output. Except for wide image
placeholders, indices, positions and buffer element counts must fit int32.

| Input | Type / shape | Meaning |
| --- | --- | --- |
| `input_ids`, `positions` | int32 or int64 `[T]` | Request-major vocabulary IDs and absolute positions |
| `req_slots` | int32 or int64 `[B]` | Valid nonnegative history row indices; repeated slots allowed |
| `history` | int32 `[rows, 3]` | Previous tokens, oldest first |
| `token_map` | int64 `[vocab]` | Vocabulary to compressed ID mapping |
| `multipliers` | int64 `[2, 4]` | Nonnegative per-layer factors, newest token first; products must fit int64 |
| `primes`, `offsets` | int64 `[2, 3, 8]`, `[2, 24]` | Positive divisors and table starts for each layer and head |
| `pad_id` | int | Already compressed padding ID |
| `image_token_id`, `mm_pad_shift` | optional int | When enabled, a vocabulary ID and an int32 threshold outside the vocabulary |

Tokens at or above `mm_pad_shift` are normalized to `image_token_id` **before**
narrowing to int32. An image blocks its own and all older lookbacks. Blocked
tokens and lookbacks past position zero use `pad_id`. Each n-gram XORs the
first n products, takes the remainder for each head and adds its offset.
The output is int64 `[T, 2, 24]`, eight heads each for 2-, 3- and 4-grams.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.embedding import engram_verify_hash

with torch.device("npu"):
    args = (
        torch.arange(6), torch.arange(6), torch.tensor([0]),
        torch.zeros(1, 3, dtype=torch.int32), torch.arange(32),
        torch.arange(1, 9).view(2, 4), torch.full((2, 3, 8), 101),
        torch.arange(24).repeat(2, 1) * 101, 0,
    )
    ids = engram_verify_hash(*args)
    assert ids.shape == (6, 2, 24)
    torch.testing.assert_close(ids, engram_verify_hash(*args, impl="torch_native"))
```
