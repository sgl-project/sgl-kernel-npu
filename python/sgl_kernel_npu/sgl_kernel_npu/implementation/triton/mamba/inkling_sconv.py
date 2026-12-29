"""Triton-Ascend implementation for Inkling ShortConv rolling cache update."""

import torch
import triton
import triton.language as tl


@triton.jit
def _update_sconv_cache_npu_kernel(
    x,
    sconv_cache,
    cache_indices,
    has_initial_state,
    query_start_loc,
    stride_x_t,
    stride_x_d,
    stride_cache_slot,
    stride_cache_w,
    stride_cache_d,
    B,
    D,
    W_MINUS_1: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """NPU-friendly scalar-sequence update_sconv_cache kernel (1D contiguous D loads)."""
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    if pid_b >= B:
        return
    ci_raw = tl.load(cache_indices + pid_b)
    if ci_raw == -1:
        return
    end = tl.load(query_start_loc + pid_b + 1).to(tl.int64)
    start = tl.load(query_start_loc + pid_b).to(tl.int64)
    query_len = end - start
    if query_len <= 0:
        return
    has_state = tl.load(has_initial_state + pid_b) != 0
    ci = ci_raw.to(tl.int64)
    d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_off < D
    cache_base = sconv_cache + ci * stride_cache_slot + d_off * stride_cache_d
    for w in tl.static_range(W_MINUS_1):
        need_from_x = W_MINUS_1 - w
        if query_len >= need_from_x:
            x_idx = end - need_from_x
            new_val = tl.load(
                x + x_idx * stride_x_t + d_off * stride_x_d, mask=d_mask, other=0
            )
        else:
            if has_state:
                src_w = w + query_len
                new_val = tl.load(
                    cache_base + src_w * stride_cache_w, mask=d_mask, other=0
                )
            else:
                new_val = tl.zeros([BLOCK_D], dtype=sconv_cache.dtype.element_ty)
        tl.store(cache_base + w * stride_cache_w, new_val, mask=d_mask)


def update_sconv_cache(
    x: torch.Tensor,
    sconv_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    B = cache_indices.shape[0]
    D = x.shape[-1]
    W_minus_1 = sconv_cache.shape[1]
    BLOCK_D = min(triton.next_power_of_2(D), 1024)
    grid = (B, triton.cdiv(D, BLOCK_D))
    _update_sconv_cache_npu_kernel[grid](
        x,
        sconv_cache,
        cache_indices,
        has_initial_state,
        query_start_loc,
        x.stride(0),
        x.stride(1),
        sconv_cache.stride(0),
        sconv_cache.stride(1),
        sconv_cache.stride(2),
        B,
        D,
        W_MINUS_1=W_minus_1,
        BLOCK_D=BLOCK_D,
    )


def update_sconv_cache_torch(
    x: torch.Tensor,
    sconv_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Reference PyTorch implementation for Inkling update_sconv_cache."""
    w_minus_1 = sconv_cache.shape[1]
    ci_cpu = cache_indices.tolist()
    qsl_cpu = query_start_loc.tolist()
    his_cpu = has_initial_state.tolist()
    for b, ci in enumerate(ci_cpu):
        if ci < 0:
            continue
        s, e = qsl_cpu[b], qsl_cpu[b + 1]
        qlen = e - s
        if qlen <= 0:
            continue
        if qlen >= w_minus_1:
            sconv_cache[ci].copy_(x[e - w_minus_1 : e])
        else:
            keep = w_minus_1 - qlen
            if his_cpu[b]:
                sconv_cache[ci, :keep].copy_(sconv_cache[ci, qlen:].clone())
            else:
                sconv_cache[ci, :keep].zero_()
            sconv_cache[ci, keep:].copy_(x[s:e])
