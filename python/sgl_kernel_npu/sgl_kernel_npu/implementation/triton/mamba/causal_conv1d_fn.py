# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/causal_conv1d.py
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties

PAD_SLOT_ID = -1


@triton.jit
def _causal_conv1d_fn_stream_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    query_start_loc_ptr,
    dim,
    total_tokens,
    batch_size,
    stride_x_c,
    stride_x_t,
    stride_w_c,
    stride_w_w,
    stride_out_c,
    stride_out_t,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Pass 1: weight-stationary 1D contiguous vector conv1d across total_tokens."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cu_seq_len = tl.load(query_start_loc_ptr + batch_size).to(tl.int64)
    t_range = tl.arange(0, BLOCK_T)

    for c in tl.range(pid, dim, num_progs):
        c64 = c.to(tl.int64)
        w_base = w_ptr + c64 * stride_w_c
        if WIDTH == 2:
            w0 = tl.load(w_base + 0 * stride_w_w).to(tl.float32)
            w1 = tl.load(w_base + 1 * stride_w_w).to(tl.float32)
        elif WIDTH == 3:
            w0 = tl.load(w_base + 0 * stride_w_w).to(tl.float32)
            w1 = tl.load(w_base + 1 * stride_w_w).to(tl.float32)
            w2 = tl.load(w_base + 2 * stride_w_w).to(tl.float32)
        else:
            w0 = tl.load(w_base + 0 * stride_w_w).to(tl.float32)
            w1 = tl.load(w_base + 1 * stride_w_w).to(tl.float32)
            w2 = tl.load(w_base + 2 * stride_w_w).to(tl.float32)
            w3 = tl.load(w_base + 3 * stride_w_w).to(tl.float32)

        b_val = tl.load(bias_ptr + c64).to(tl.float32) if HAS_BIAS else 0.0
        x_row = x_ptr + c64 * stride_x_c
        out_row = out_ptr + c64 * stride_out_c

        for t_base in tl.range(0, total_tokens, BLOCK_T):
            offs = t_base + t_range
            mask_out = offs < total_tokens
            mask_valid = offs < cu_seq_len

            x_cur = tl.load(
                x_row + offs * stride_x_t, mask=mask_valid, other=0.0
            ).to(tl.float32)
            if WIDTH == 2:
                xm1 = tl.load(
                    x_row + (offs - 1) * stride_x_t,
                    mask=(offs >= 1) & mask_valid,
                    other=0.0,
                ).to(tl.float32)
                acc = b_val + w0 * xm1 + w1 * x_cur
            elif WIDTH == 3:
                xm1 = tl.load(
                    x_row + (offs - 1) * stride_x_t,
                    mask=(offs >= 1) & mask_valid,
                    other=0.0,
                ).to(tl.float32)
                xm2 = tl.load(
                    x_row + (offs - 2) * stride_x_t,
                    mask=(offs >= 2) & mask_valid,
                    other=0.0,
                ).to(tl.float32)
                acc = b_val + w0 * xm2 + w1 * xm1 + w2 * x_cur
            else:
                xm1 = tl.load(
                    x_row + (offs - 1) * stride_x_t,
                    mask=(offs >= 1) & mask_valid,
                    other=0.0,
                ).to(tl.float32)
                xm2 = tl.load(
                    x_row + (offs - 2) * stride_x_t,
                    mask=(offs >= 2) & mask_valid,
                    other=0.0,
                ).to(tl.float32)
                xm3 = tl.load(
                    x_row + (offs - 3) * stride_x_t,
                    mask=(offs >= 3) & mask_valid,
                    other=0.0,
                ).to(tl.float32)
                acc = b_val + w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x_cur

            if SILU_ACTIVATION:
                acc = acc * tl.sigmoid(acc)
            acc = tl.where(mask_valid, acc, 0.0)
            tl.store(
                out_row + offs * stride_out_t,
                acc.to(out_ptr.dtype.element_ty),
                mask=mask_out,
            )


@triton.jit
def _causal_conv1d_fn_boundary_state_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    conv_states_ptr,
    query_start_loc_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    dim,
    batch_size,
    pad_slot_id,
    stride_x_c,
    stride_x_t,
    stride_w_c,
    stride_w_w,
    stride_out_c,
    stride_out_t,
    stride_s_b,
    stride_s_c,
    stride_s_w,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE: tl.constexpr,
    HAS_CONV_STATES: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Pass 2: channel-block weight-stationary boundary repair and conv_states update."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_c_blocks = tl.cdiv(dim, BLOCK_C)
    c_range = tl.arange(0, BLOCK_C)
    out_dtype = out_ptr.dtype.element_ty
    st_dtype = conv_states_ptr.dtype.element_ty

    for cb in tl.range(pid, num_c_blocks, num_progs):
        c_offs = cb * BLOCK_C + c_range
        c_mask = c_offs < dim
        c64 = c_offs.to(tl.int64)

        w_base = w_ptr + c64 * stride_w_c
        b_val = (
            tl.load(bias_ptr + c64, mask=c_mask, other=0.0).to(tl.float32)
            if HAS_BIAS
            else tl.zeros((BLOCK_C,), dtype=tl.float32)
        )
        if WIDTH == 2:
            w0 = tl.load(w_base + 0 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_base + 1 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
        elif WIDTH == 3:
            w0 = tl.load(w_base + 0 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_base + 1 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_base + 2 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
        else:
            w0 = tl.load(w_base + 0 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_base + 1 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_base + 2 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_base + 3 * stride_w_w, mask=c_mask, other=0.0).to(tl.float32)

        x_col = x_ptr + c64 * stride_x_c
        out_col = out_ptr + c64 * stride_out_c

        for b in tl.range(0, batch_size):
            seq_start = tl.load(query_start_loc_ptr + b).to(tl.int64)
            seq_end = tl.load(query_start_loc_ptr + b + 1).to(tl.int64)
            seq_len = seq_end - seq_start

            if HAS_CACHE_INDICES:
                slot = tl.load(cache_indices_ptr + b).to(tl.int64)
            else:
                slot = b.to(tl.int64)

            is_pad_slot = USE_PAD_SLOT and HAS_CACHE_INDICES and (slot == pad_slot_id)
            if (not is_pad_slot) and HAS_CONV_STATES:
                has_init = (
                    tl.load(has_initial_state_ptr + b).to(tl.int1)
                    if HAS_INITIAL_STATE
                    else False
                )
                state_base = conv_states_ptr + slot * stride_s_b + c64 * stride_s_c
                s_mask = c_mask & has_init
                if WIDTH == 2:
                    s0 = tl.load(
                        state_base + 0 * stride_s_w, mask=s_mask, other=0.0
                    ).to(tl.float32)
                elif WIDTH == 3:
                    s0 = tl.load(
                        state_base + 0 * stride_s_w, mask=s_mask, other=0.0
                    ).to(tl.float32)
                    s1 = tl.load(
                        state_base + 1 * stride_s_w, mask=s_mask, other=0.0
                    ).to(tl.float32)
                else:
                    s0 = tl.load(
                        state_base + 0 * stride_s_w, mask=s_mask, other=0.0
                    ).to(tl.float32)
                    s1 = tl.load(
                        state_base + 1 * stride_s_w, mask=s_mask, other=0.0
                    ).to(tl.float32)
                    s2 = tl.load(
                        state_base + 2 * stride_s_w, mask=s_mask, other=0.0
                    ).to(tl.float32)
            else:
                if WIDTH == 2:
                    s0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
                elif WIDTH == 3:
                    s0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
                    s1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
                else:
                    s0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
                    s1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
                    s2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

            if seq_len > 0:
                if WIDTH == 2:
                    xk0 = tl.load(
                        x_col + seq_start * stride_x_t, mask=c_mask, other=0.0
                    ).to(tl.float32)
                    y0 = b_val + w0 * s0 + w1 * xk0
                    if SILU_ACTIVATION:
                        y0 = y0 * tl.sigmoid(y0)
                    tl.store(
                        out_col + seq_start * stride_out_t,
                        y0.to(out_dtype),
                        mask=c_mask,
                    )
                elif WIDTH == 3:
                    xk0 = tl.load(
                        x_col + seq_start * stride_x_t, mask=c_mask, other=0.0
                    ).to(tl.float32)
                    y0 = b_val + w0 * s0 + w1 * s1 + w2 * xk0
                    if SILU_ACTIVATION:
                        y0 = y0 * tl.sigmoid(y0)
                    tl.store(
                        out_col + seq_start * stride_out_t,
                        y0.to(out_dtype),
                        mask=c_mask,
                    )
                    if seq_len > 1:
                        xk1 = tl.load(
                            x_col + (seq_start + 1) * stride_x_t,
                            mask=c_mask,
                            other=0.0,
                        ).to(tl.float32)
                        y1 = b_val + w0 * s1 + w1 * xk0 + w2 * xk1
                        if SILU_ACTIVATION:
                            y1 = y1 * tl.sigmoid(y1)
                        tl.store(
                            out_col + (seq_start + 1) * stride_out_t,
                            y1.to(out_dtype),
                            mask=c_mask,
                        )
                else:
                    xk0 = tl.load(
                        x_col + seq_start * stride_x_t, mask=c_mask, other=0.0
                    ).to(tl.float32)
                    y0 = b_val + w0 * s0 + w1 * s1 + w2 * s2 + w3 * xk0
                    if SILU_ACTIVATION:
                        y0 = y0 * tl.sigmoid(y0)
                    tl.store(
                        out_col + seq_start * stride_out_t,
                        y0.to(out_dtype),
                        mask=c_mask,
                    )
                    if seq_len > 1:
                        xk1 = tl.load(
                            x_col + (seq_start + 1) * stride_x_t,
                            mask=c_mask,
                            other=0.0,
                        ).to(tl.float32)
                        y1 = b_val + w0 * s1 + w1 * s2 + w2 * xk0 + w3 * xk1
                        if SILU_ACTIVATION:
                            y1 = y1 * tl.sigmoid(y1)
                        tl.store(
                            out_col + (seq_start + 1) * stride_out_t,
                            y1.to(out_dtype),
                            mask=c_mask,
                        )
                        if seq_len > 2:
                            xk2 = tl.load(
                                x_col + (seq_start + 2) * stride_x_t,
                                mask=c_mask,
                                other=0.0,
                            ).to(tl.float32)
                            y2 = b_val + w0 * s2 + w1 * xk0 + w2 * xk1 + w3 * xk2
                            if SILU_ACTIVATION:
                                y2 = y2 * tl.sigmoid(y2)
                            tl.store(
                                out_col + (seq_start + 2) * stride_out_t,
                                y2.to(out_dtype),
                                mask=c_mask,
                            )

            if HAS_CONV_STATES and (not is_pad_slot):
                state_base = conv_states_ptr + slot * stride_s_b + c64 * stride_s_c
                if WIDTH == 2:
                    ns0 = (
                        tl.load(
                            x_col + (seq_end - 1) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                        if seq_len >= 1
                        else s0
                    )
                    tl.store(state_base + 0 * stride_s_w, ns0.to(st_dtype), mask=c_mask)
                elif WIDTH == 3:
                    if seq_len >= 2:
                        ns0 = tl.load(
                            x_col + (seq_end - 2) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                        ns1 = tl.load(
                            x_col + (seq_end - 1) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                    elif seq_len == 1:
                        ns0 = s1
                        ns1 = tl.load(
                            x_col + (seq_end - 1) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                    else:
                        ns0 = s0
                        ns1 = s1
                    tl.store(state_base + 0 * stride_s_w, ns0.to(st_dtype), mask=c_mask)
                    tl.store(state_base + 1 * stride_s_w, ns1.to(st_dtype), mask=c_mask)
                else:
                    if seq_len >= 3:
                        ns0 = tl.load(
                            x_col + (seq_end - 3) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                        ns1 = tl.load(
                            x_col + (seq_end - 2) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                        ns2 = tl.load(
                            x_col + (seq_end - 1) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                    elif seq_len == 2:
                        ns0 = s2
                        ns1 = tl.load(
                            x_col + (seq_end - 2) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                        ns2 = tl.load(
                            x_col + (seq_end - 1) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                    elif seq_len == 1:
                        ns0 = s1
                        ns1 = s2
                        ns2 = tl.load(
                            x_col + (seq_end - 1) * stride_x_t, mask=c_mask, other=0.0
                        ).to(tl.float32)
                    else:
                        ns0 = s0
                        ns1 = s1
                        ns2 = s2
                    tl.store(state_base + 0 * stride_s_w, ns0.to(st_dtype), mask=c_mask)
                    tl.store(state_base + 1 * stride_s_w, ns1.to(st_dtype), mask=c_mask)
                    tl.store(state_base + 2 * stride_s_w, ns2.to(st_dtype), mask=c_mask)


def _select_block_t(num_tokens: int) -> int:
    if num_tokens <= 64:
        return 64
    if num_tokens <= 256:
        return 256
    if num_tokens <= 1024:
        return 1024
    return 2048


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: Optional[int] = PAD_SLOT_ID,
    **kwargs,
) -> torch.Tensor:
    """Zero-host-sync Triton depthwise causal conv1d for 2D packed varlen inputs.

    Uses a two-pass design on Ascend NPU:
      1. Whole-stream 1D contiguous vector conv1d across ``[dim, total_tokens]`` with
         on-device ``cu_seq_len`` zero-fill for tail padding.
      2. Channel-block weight-stationary boundary repair (up to ``width - 1`` tokens
         per sequence) and exact in-place ``conv_states`` writeback.

    Eliminates CPU-NPU synchronizations (``seqlens.max()``, ``has_initial_state.any()``)
    and ``O(B * max_T)`` dense padding buffers, making it NPU Graph capture/replay safe.
    """
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError("activation must be None, silu, or swish")

    if x.ndim != 2 or query_start_loc is None:
        raise NotImplementedError(
            "Triton causal_conv1d_fn currently supports 2D packed varlen input with "
            "query_start_loc; use impl='auto' or impl='torch_native' for 3D batched input."
        )

    dim, width = weight.shape
    if width not in (2, 3, 4):
        raise NotImplementedError(
            f"Triton causal_conv1d_fn supports kernel width in (2, 3, 4), got {width}"
        )

    if x.stride(-1) != 1:
        x = x.contiguous()
    if bias is not None and bias.stride(0) != 1:
        bias = bias.contiguous()

    silu_activation = activation in ("silu", "swish")
    use_pad_slot = pad_slot_id is not None
    pad_id = int(pad_slot_id) if use_pad_slot else -1
    _, num_vectorcore = get_device_properties()

    total_tokens = x.shape[1]
    batch_size = query_start_loc.shape[0] - 1
    out = torch.empty_like(x)
    bias_arg = bias if bias is not None else x
    states_arg = conv_states if conv_states is not None else x
    stride_s_b = conv_states.stride(0) if conv_states is not None else 0
    stride_s_c = conv_states.stride(1) if conv_states is not None else 0
    stride_s_w = conv_states.stride(2) if conv_states is not None else 0

    if total_tokens > 0:
        block_t = _select_block_t(total_tokens)
        _causal_conv1d_fn_stream_kernel[(min(num_vectorcore, dim),)](
            x,
            weight,
            bias_arg,
            out,
            query_start_loc,
            dim,
            total_tokens,
            batch_size,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=bias is not None,
            SILU_ACTIVATION=silu_activation,
            WIDTH=width,
            BLOCK_T=block_t,
            multibuffer=True,
        )

    if batch_size > 0:
        block_c = 128
        num_c_blocks = triton.cdiv(dim, block_c)
        _causal_conv1d_fn_boundary_state_kernel[(min(num_vectorcore, num_c_blocks),)](
            x,
            weight,
            bias_arg,
            out,
            states_arg,
            query_start_loc,
            cache_indices if cache_indices is not None else query_start_loc,
            has_initial_state if has_initial_state is not None else query_start_loc,
            dim,
            batch_size,
            pad_id,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            stride_s_b,
            stride_s_c,
            stride_s_w,
            HAS_BIAS=bias is not None,
            SILU_ACTIVATION=silu_activation,
            HAS_CACHE_INDICES=cache_indices is not None,
            HAS_INITIAL_STATE=has_initial_state is not None,
            HAS_CONV_STATES=conv_states is not None,
            USE_PAD_SLOT=use_pad_slot,
            WIDTH=width,
            BLOCK_C=block_c,
        )

    return out
