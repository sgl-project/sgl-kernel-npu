"""Torch-native Markov projection with fused, dtype-correct add and argmax."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)

# The small-batch path splits a row into 4096-token tiles to expose parallel
# work across the vocabulary when there are fewer rows than vector cores.
_BLOCK_V = 4096
_IDX_SENTINEL = tl.constexpr(2147483647)
_STEP_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


@triton.jit
def _maximum_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _load_step_logits(
    base_ptr,
    bias_ptr,
    row,
    v,
    V: tl.constexpr,
    BASE_STRIDE: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    STEP_DTYPE: tl.constexpr,
):
    # Explicit FP32 arithmetic followed by a cast is necessary on Triton-Ascend
    # 3.2: an implicit BF16 add can reach the reduction without BF16 rounding.
    base = tl.load(base_ptr + row * BASE_STRIDE + v, v < V, 0).to(tl.float32)
    bias = tl.load(bias_ptr + row * BIAS_STRIDE + v, v < V, 0).to(tl.float32)
    return (base + bias).to(STEP_DTYPE).to(tl.float32)


@triton.jit(do_not_specialize=["ROWS"])
def _markov_greedy_row_kernel(
    base_ptr,
    bias_ptr,
    out_ptr,
    V: tl.constexpr,
    ROWS,
    BASE_STRIDE: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
    INDEX_TILE: tl.constexpr,
    STEP_DTYPE: tl.constexpr,
):
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        row64 = row.to(tl.int64)
        best = float("-inf")
        best_start = 0
        for part in range(tl.cdiv(V, TILE)):
            v = part * TILE + tl.arange(0, TILE)
            score = _load_step_logits(
                base_ptr, bias_ptr, row64, v, V, BASE_STRIDE, BIAS_STRIDE, STEP_DTYPE
            )
            cur = tl.reduce(tl.where(v < V, score, float("-inf")), 0, _maximum_with_nan)
            take = (cur > best) | ((cur != cur) & (best == best))
            best_start = tl.where(take, part * TILE, best_start)
            best = tl.where(take, cur, best)
        # Resolve indices only in the winning tile. Smaller index blocks keep
        # the compare/select/reduce working set within A3's UB capacity.
        result = _IDX_SENTINEL
        for sub in range(tl.cdiv(TILE, INDEX_TILE)):
            v = best_start + sub * INDEX_TILE + tl.arange(0, INDEX_TILE)
            score = _load_step_logits(
                base_ptr, bias_ptr, row64, v, V, BASE_STRIDE, BIAS_STRIDE, STEP_DTYPE
            )
            wins = tl.where(best != best, score != score, score == best)
            idx = tl.min(tl.where((v < V) & wins, v, _IDX_SENTINEL), 0)
            result = tl.minimum(result, idx)
        tl.store(out_ptr + row, result.to(tl.int64))


@triton.jit(do_not_specialize=["ROWS"])
def _markov_greedy_add_argmax_kernel(
    base_ptr,
    bias_ptr,
    vals_ptr,
    idxs_ptr,
    V: tl.constexpr,
    ROWS,
    BASE_STRIDE: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    STEP_DTYPE: tl.constexpr,
):
    for task in range(tl.program_id(0), ROWS * PARTS, tl.num_programs(0)):
        row = (task // PARTS).to(tl.int64)
        part = task % PARTS
        v = part * BLOCK + tl.arange(0, BLOCK)
        valid = v < V
        # Match torch.add's promoted output dtype before selecting a token.
        rounded = _load_step_logits(
            base_ptr, bias_ptr, row, v, V, BASE_STRIDE, BIAS_STRIDE, STEP_DTYPE
        )
        score = tl.where(valid, rounded, float("-inf"))
        best = tl.reduce(score, 0, _maximum_with_nan)
        wins = tl.where(best != best, score != score, score == best)
        idx = tl.min(tl.where(valid & wins, v, _IDX_SENTINEL), 0)
        tl.store(vals_ptr + task, best)
        tl.store(idxs_ptr + task, idx)


@triton.jit(do_not_specialize=["ROWS"])
def _markov_greedy_split_row_kernel(
    base_ptr,
    bias_ptr,
    vals_ptr,
    idxs_ptr,
    V: tl.constexpr,
    ROWS,
    BASE_STRIDE: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    PARTS: tl.constexpr,
    CHUNK: tl.constexpr,
    TILE: tl.constexpr,
    INDEX_TILE: tl.constexpr,
    STEP_DTYPE: tl.constexpr,
):
    """Split each row into PARTS chunks to saturate all vector cores for mid batches."""
    for task in range(tl.program_id(0), ROWS * PARTS, tl.num_programs(0)):
        row = (task // PARTS).to(tl.int64)
        part = task - (task // PARTS) * PARTS
        c_start = part * CHUNK
        c_end = tl.minimum(c_start + CHUNK, V)
        best = float("-inf")
        best_start = c_start
        for t in range(tl.cdiv(CHUNK, TILE)):
            s = c_start + t * TILE
            v = s + tl.arange(0, TILE)
            valid = v < c_end
            b1 = tl.load(base_ptr + row * BASE_STRIDE + v, valid, 0).to(tl.float32)
            b2 = tl.load(bias_ptr + row * BIAS_STRIDE + v, valid, 0).to(tl.float32)
            score = tl.where(
                valid, (b1 + b2).to(STEP_DTYPE).to(tl.float32), float("-inf")
            )
            cur = tl.reduce(score, 0, _maximum_with_nan)
            take = (cur > best) | ((cur != cur) & (best == best))
            best_start = tl.where(take, s, best_start)
            best = tl.where(take, cur, best)
        result = _IDX_SENTINEL
        for sub in range(tl.cdiv(TILE, INDEX_TILE)):
            v = best_start + sub * INDEX_TILE + tl.arange(0, INDEX_TILE)
            valid = v < c_end
            b1 = tl.load(base_ptr + row * BASE_STRIDE + v, valid, 0).to(tl.float32)
            b2 = tl.load(bias_ptr + row * BIAS_STRIDE + v, valid, 0).to(tl.float32)
            score = (b1 + b2).to(STEP_DTYPE).to(tl.float32)
            wins = tl.where(best != best, score != score, score == best)
            idx = tl.min(tl.where(valid & wins, v, _IDX_SENTINEL), 0)
            result = tl.minimum(result, idx)
        tl.store(vals_ptr + task, best)
        tl.store(idxs_ptr + task, result)


@triton.jit(do_not_specialize=["ROWS"])
def _markov_greedy_combine_kernel(
    vals_ptr,
    idxs_ptr,
    out_ptr,
    PARTS: tl.constexpr,
    ROWS,
    BLOCK: tl.constexpr,
):
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        part = tl.arange(0, BLOCK)
        valid = part < PARTS
        vals = tl.load(vals_ptr + row * PARTS + part, valid, float("-inf"))
        idxs = tl.load(idxs_ptr + row * PARTS + part, valid, _IDX_SENTINEL)
        best = tl.reduce(vals, 0, _maximum_with_nan)
        wins = tl.where(best != best, vals != vals, vals == best)
        idx = tl.min(tl.where(valid & wins, idxs, _IDX_SENTINEL), 0)
        tl.store(out_ptr + row, idx.to(tl.int64))


def markov_greedy_add_argmax_triton(
    *,
    base_logits: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Fused dtype-correct ``(base_logits + bias).argmax(-1)`` for Markov greedy steps."""
    assert base_logits.ndim == bias.ndim == 2
    assert base_logits.shape == bias.shape
    assert base_logits.device == bias.device
    assert base_logits.stride(1) == 1 and bias.stride(1) == 1
    bs, vocab = base_logits.shape
    assert vocab > 0
    out = torch.empty((bs,), dtype=torch.int64, device=base_logits.device)
    if bs == 0:
        return out
    step_dtype = _STEP_DTYPES[torch.promote_types(base_logits.dtype, bias.dtype)]
    cores = get_device_properties()[1]
    if 16 <= bs < cores and vocab >= 16384:
        parts = 4
        chunk = triton.cdiv(vocab, parts)
        tile = 4096 if step_dtype == tl.float32 else 8192
        tile = min(tile, triton.next_power_of_2(chunk))
        vals = torch.empty((bs, parts), dtype=torch.float32, device=base_logits.device)
        idxs = torch.empty((bs, parts), dtype=torch.int32, device=base_logits.device)
        _markov_greedy_split_row_kernel[(min(cores, bs * parts),)](
            base_logits,
            bias,
            vals,
            idxs,
            vocab,
            bs,
            base_logits.stride(0),
            bias.stride(0),
            parts,
            chunk,
            tile,
            min(tile, 2048),
            step_dtype,
            multibuffer=False,
        )
        _markov_greedy_combine_kernel[(min(cores, bs),)](
            vals, idxs, out, parts, bs, triton.next_power_of_2(parts)
        )
        return out
    if bs >= 32:
        # 4096 FP32 values or 8192 16-bit values take 16 KiB per input tile.
        # The winning-index pass uses up to 2048 values to limit its UB usage.
        tile = 4096 if step_dtype == tl.float32 else 8192
        tile = min(tile, triton.next_power_of_2(vocab))
        # Assign up to one program per vector core and stride over remaining rows.
        _markov_greedy_row_kernel[(min(cores, bs),)](
            base_logits,
            bias,
            out,
            vocab,
            bs,
            base_logits.stride(0),
            bias.stride(0),
            tile,
            min(tile, 2048),
            step_dtype,
            multibuffer=False,
        )
        return out
    if 16 <= bs < 32:
        return (base_logits + bias).argmax(-1)

    parts = triton.cdiv(vocab, _BLOCK_V)
    vals = torch.empty((bs, parts), dtype=torch.float32, device=base_logits.device)
    idxs = torch.empty((bs, parts), dtype=torch.int32, device=base_logits.device)
    # Partial work is split by (row, tile), then combined by row. Both grids
    # are capped at the vector-core count since programs loop over excess work.
    _markov_greedy_add_argmax_kernel[(min(cores, bs * parts),)](
        base_logits,
        bias,
        vals,
        idxs,
        vocab,
        bs,
        base_logits.stride(0),
        bias.stride(0),
        parts,
        _BLOCK_V,
        step_dtype,
    )
    _markov_greedy_combine_kernel[(min(cores, bs),)](
        vals, idxs, out, parts, bs, triton.next_power_of_2(parts)
    )
    return out


def markov_greedy_step_triton(
    *,
    base_logits: torch.Tensor,
    prev_embeds: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    """Match ``(base_logits + F.linear(prev_embeds, w2_weight)).argmax(-1)``.

    Projection and addition both retain Torch native's rounding behavior.
    NaNs win over finite values; ties select the first vocabulary index.
    """
    assert base_logits.ndim == prev_embeds.ndim == w2_weight.ndim == 2
    assert base_logits.device == prev_embeds.device == w2_weight.device
    bs, vocab = base_logits.shape
    assert vocab > 0 and w2_weight.shape[0] == vocab
    assert prev_embeds.shape == (bs, w2_weight.shape[1])
    assert base_logits.stride(1) == 1, "base_logits rows must be contiguous"
    assert w2_weight.stride(1) == 1, "markov_w2 weight rows must be contiguous"
    if bs == 0:
        return torch.empty((bs,), dtype=torch.int64, device=base_logits.device)
    # Let CANN select the matrix-multiply implementation for the actual SoC.
    bias = F.linear(prev_embeds, w2_weight)
    return markov_greedy_add_argmax_triton(base_logits=base_logits, bias=bias)
