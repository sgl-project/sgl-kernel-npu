## Introduction

LoRA (Low-Rank Adaptation) batched operators for multi-adapter serving. Each operator evaluates a batched low-rank projection where every token (or batch row) selects its own adapter through an index tensor, and accumulates the result into an output buffer. The family is adapted from the vllm-project/vllm-ascend LoRA kernels.

Two projection directions are provided:

- **expand**: up-projection `y[b, off:off+size] += x[b, :rank] @ weight[idx[b], off:off+size, :rank]^T`, writing into a slice of `y` selected by `slice_offset` / `slice_size` (or `slice_offsets`).
- **shrink**: down-projection `y[b] += scale * x[b] @ weight[idx[b]]^T`, reducing back to the model hidden dimension (or storing the intermediate rank activation).

Four selection schemes cover the common serving shapes:

| Scheme | Adapter selection | Slice / rank selection | Ops | Build availability |
|--------|-------------------|------------------------|-----|--------------------|
| bgmv | per-batch `indices` | fixed `slice_offset` / `slice_size` (expand) or implicit full slice (shrink) | `bgmv_expand`, `bgmv_shrink` | Legacy CMake (`build.sh`) only |
| sgmv | per-sequence `lora_indices` + `seq_len` | fixed `slice_offset` / `slice_size` (expand) or implicit full slice (shrink) | `sgmv_expand`, `sgmv_shrink` | Legacy CMake (`build.sh`) only |
| sgemmv | per-sequence `lora_indices` + `seq_len` | per-adapter `lora_ranks` + `slice_offsets` | `sgemmv_expand`, `sgemmv_shrink` | Current package (`setup.py`) & Legacy CMake |
| sgemmc | per-sequence `lora_indices` + `seq_len` | per-adapter `lora_ranks` + `slice_offsets` (cube-based variant) | `sgemmc_expand`, `sgemmc_shrink` | Current package (`setup.py`) & Legacy CMake |

The `sgemmv_*` and `sgemmc_*` operators are migrated to the independent CANN operator framework (`SUPPORTED_ARCHS 2201 3510`), registered under `torch.ops.npu`, and exposed via `sgl_kernel_npu.operators.lora`. Note that `sgemmc_shrink` requires `slice_count` explicitly (unlike `sgemmv_shrink`, which defaults `slice_count=1`) and uses activation dtype (`float16`/`bfloat16`) for both inputs and outputs rather than `float32` intermediates. The legacy `bgmv_*` and `sgmv_*` operators are registered under `torch.ops.npu` only in builds produced through the legacy root-CMake path (`cmake/legacy_kernels.cmake` / `csrc/pytorch_extensions.cpp`).

## Sheet 1: Parameters

### bgmv_expand / bgmv_shrink (legacy CMake build only)

| Parameter | Dimension | Data Type | Format | Description |
|-----------|-----------|-----------|--------|-------------|
| x | [batch_size, hidden_in] | float16/bfloat16 | ND | Input activations. |
| weight | [num_loras, hidden_out, hidden_in] or [num_loras, 1, hidden_out, hidden_in] | float16/bfloat16 | ND | LoRA weights, one matrix per adapter. |
| indices | [batch_size] | int64 | ND | Adapter index per batch row. |
| y | [batch_size, hidden_out] | float16/bfloat16 | ND | Output buffer, mutated in place. |
| slice_offset / slice_size | scalar | int64 | / | expand only: output slice window inside `hidden_out`. |
| scale | scalar | float | / | shrink only: scaling applied to the projection. |

### sgmv_expand / sgmv_shrink (legacy CMake build only)

Same as `bgmv_*`, except the adapter selection is per sequence: `lora_indices` is `[num_seqs]` and `seq_len` is `[num_seqs]`, so `x` and `y` are laid out as concatenated sequences `[total_tokens, hidden]`.

### sgemmv_expand / sgemmv_shrink / sgemmc_expand / sgemmc_shrink

| Parameter | Dimension | Data Type | Format | Description |
|-----------|-----------|-----------|--------|-------------|
| x | [tokens, slice_count * max_rank] (expand) / [tokens, hidden_in] (shrink) | `sgemmv_expand`: float32; others: float16/bfloat16 | ND | Input activations. |
| weight | [num_loras, hidden_out, max_rank] (expand) / [num_loras, slice_count * max_rank, hidden_in] (shrink) (3D or 4D with dim-1 == 1) | float16/bfloat16 (matches `y` on expand, `x` on shrink) | ND | LoRA weights. |
| lora_indices | [num_seqs] | int32 | ND | Adapter index per sequence block (`-1` skips). |
| seq_len | [num_seqs] | int32 | ND | Token count per sequence block. |
| lora_ranks | [num_loras] | int32 | ND | Active rank per adapter. |
| slice_offsets | [slice_count + 1] | int32 | ND | expand only: cumulative output slice boundaries. |
| lora_scales | [num_loras] | float16 | ND | shrink only: scaling per adapter. |
| slice_count | scalar | int | / | shrink only (`sgemmv_shrink`: default `1`; `sgemmc_shrink`: required, `> 0`): number of fused slices. |
| y | [tokens, hidden_out] (expand) / [tokens, slice_count * max_rank] (shrink) | `sgemmv_shrink`: float32; others: float16/bfloat16 | ND | Output buffer, mutated in place. |

## Restrictions

1. Hardware support: legacy `bgmv_*` / `sgmv_*` target Ascend A2/A3 (`arch22`); migrated `sgemmv_*` / `sgemmc_*` declare `SUPPORTED_ARCHS 2201 3510` (`arch22` and `arch35`), as documented in `docs/api/{en,zh}/operators/lora/`.
2. Dtype contracts:
   - `bgmv_*`, `sgmv_*`, `sgemmc_expand`, and `sgemmc_shrink`: `x`, `weight`, and `y` must share one dtype (`float16` or `bfloat16`).
   - `sgemmv_expand`: `x` must be `float32`, while `weight` and `y` share `float16` or `bfloat16`.
   - `sgemmv_shrink`: `x` and `weight` share `float16` or `bfloat16`, while `y` must be `float32`.
   - Both `sgemmv_shrink` and `sgemmc_shrink` require `lora_scales` to be `float16`.
3. `x` must be 2-D `[tokens, hidden_in]`; `y` must be 2-D `[tokens, hidden_out]`.
4. `weight` must be 3-D `[num_loras, dim1, dim2]` or 4-D `[num_loras, 1, dim1, dim2]`.
5. Index dimensions: for `bgmv_*`, `x.size(0) == y.size(0) == indices.size(0)`; for `sgmv_*`, `sgemmv_*`, and `sgemmc_*`, `lora_indices` and `seq_len` are 1-D `[num_seqs]` and partition the token dimension.
6. For `bgmv_expand` / `sgmv_expand`: `hidden_in <= slice_size`, `slice_offset >= 0`, and `slice_offset + slice_size <= hidden_out`.
7. For shrink ops: `hidden_in > hidden_out`.
8. For `sgemmv_*` / `sgemmc_*`: all tensors must be contiguous and reside on the same NPU as `y`; `sgemmv_*` supports `lora_ranks` in `{0, 8, 16, 32, 64}` while `sgemmc_*` requires `0` or `{16, 32, 64}` with per-slice rank width divisible by `16`; `sgemmv_shrink` requires `hidden_in % 64 == 0` and `sgemmc_shrink` requires `hidden_in % 16 == 0`.

## Sample Code

### Python API (current package)

The `sgemmv_*` and `sgemmc_*` operators are exposed through `sgl_kernel_npu.operators.lora` with explicit implementation selection (`impl="auto"` for the Ascend C kernel or `impl="torch_native"` for the reference implementation):

```python
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.lora import sgemmc_expand, sgemmc_shrink

tokens, slices, max_rank, hidden = 4, 1, 16, 2048
x = torch.randn(tokens, hidden, dtype=torch.float16, device="npu")
w_a = torch.randn(2, slices * max_rank, hidden, dtype=torch.float16, device="npu") * 0.02
w_b = torch.randn(2, hidden, max_rank, dtype=torch.float16, device="npu") * 0.02
lora_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device="npu")
seq_len = torch.ones(4, dtype=torch.int32, device="npu")
lora_ranks = torch.tensor([16, 16], dtype=torch.int32, device="npu")
lora_scales = torch.tensor([1.0, 0.5], dtype=torch.float16, device="npu")
slice_offsets = torch.tensor([0, hidden], dtype=torch.int32, device="npu")

h = torch.zeros(tokens, slices * max_rank, dtype=torch.float16, device="npu")
y = torch.zeros(tokens, hidden, dtype=torch.float16, device="npu")

# shrink: h = scale * x @ w_a^T
sgemmc_shrink(x, w_a, lora_indices, seq_len, lora_ranks, lora_scales, h, slices)
# expand: y += h @ w_b^T
sgemmc_expand(h, w_b, lora_indices, seq_len, lora_ranks, slice_offsets, y)
```

### Legacy `bgmv_*` (`torch.ops.npu`, legacy CMake build only)

```python
import torch
import torch_npu  # noqa: F401
import sgl_kernel_npu  # noqa: F401

dtype = torch.float16
batch_size = 8
hidden_in = 512
hidden_out = 1024
num_loras = 4

x = torch.randn(batch_size, hidden_in, dtype=dtype, device="npu")
weight = torch.randn(num_loras, hidden_out, hidden_in, dtype=dtype, device="npu")
indices = torch.randint(0, num_loras, (batch_size,), dtype=torch.int64, device="npu")
y = torch.zeros(batch_size, hidden_out, dtype=dtype, device="npu")

# expand: y[:, :hidden_in] += x @ weight[indices]^T
y = torch.ops.npu.bgmv_expand(x, weight, indices, y, 0, hidden_in)

# shrink: y += scale * x @ weight[indices]^T
x_down = torch.randn(batch_size, hidden_out, dtype=dtype, device="npu")
weight_down = torch.randn(num_loras, hidden_in, hidden_out, dtype=dtype, device="npu")
y_down = torch.zeros(batch_size, hidden_in, dtype=dtype, device="npu")
torch.ops.npu.bgmv_shrink(x_down, weight_down, indices, y_down, 1.0)
```
