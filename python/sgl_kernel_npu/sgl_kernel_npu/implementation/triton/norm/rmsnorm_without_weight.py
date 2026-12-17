import torch
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)

# 8192 FP32 elements = 32 KB per buffer, sized so live x, x_sq, and
# auto multi-buffering (2x) stay within vector-core UB (192 KB arch22 /
# 248 KB arch35; 16384 overflows 248 KB under CANN 9.1.0 multi_buffer=2).
_MAX_BLOCK_ELEMENTS = 8192


@triton.jit(do_not_specialize=["num_tokens"])
def fused_rmsnorm_without_weight_kernel(
    x_ptr,
    eps,
    output_ptr,
    num_tokens,
    hidden_size: tl.constexpr,
    block_l: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_tasks = tl.cdiv(num_tokens, block_l)

    for task_id in tl.range(pid, total_tasks, num_programs):
        token_offsets = task_id * block_l + tl.arange(0, block_l)
        dim_offsets = tl.arange(0, hidden_size)

        offsets = (
            token_offsets[:, None].to(tl.int64) * hidden_size + dim_offsets[None, :]
        )
        mask_token = token_offsets[:, None] < num_tokens
        mask_dim = dim_offsets[None, :] < hidden_size
        mask = mask_token & mask_dim

        # Accumulate in FP32 to match the reference and prevent FP16
        # sum-of-squares overflow.
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x_sq = x * x
        var = tl.sum(x_sq, axis=1) * (1.0 / hidden_size)
        rstd = tl.math.rsqrt(var + eps)

        y = (x * rstd[:, None]).to(output_ptr.dtype.element_ty)
        tl.store(output_ptr + offsets, y, mask=mask)


def fused_rmsnorm_without_weight(x, eps):
    _, num_vectorcore = get_device_properties()
    B, L, C = x.shape[0], x.shape[1], x.shape[2]
    if C > _MAX_BLOCK_ELEMENTS:
        raise ValueError(
            f"hidden_size C={C} exceeds max supported {_MAX_BLOCK_ELEMENTS} "
            "for single-row UB reduction"
        )
    num_tokens = B * L
    output = torch.empty_like(x)
    if num_tokens == 0:
        return output

    max_block_l = max(1, min(64, _MAX_BLOCK_ELEMENTS // max(C, 1)))
    rows_per_core = triton.cdiv(num_tokens, num_vectorcore)
    block_l = min(max_block_l, triton.next_power_of_2(rows_per_core))
    num_programs = min(triton.cdiv(num_tokens, block_l), num_vectorcore)
    grid = (num_programs,)

    fused_rmsnorm_without_weight_kernel[grid](
        x,
        eps,
        output,
        num_tokens,
        C,
        block_l=block_l,
    )

    return output
