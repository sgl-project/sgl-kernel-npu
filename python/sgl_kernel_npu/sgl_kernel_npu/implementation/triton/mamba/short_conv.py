"""General NPU dilated depthwise 1D short convolution; state handling and SiLU stay outside."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

_MAX_TILE_ELEMS = 8192


@lru_cache(None)
def _vector_cores(device_index):
    cores = triton.runtime.driver.active.utils.get_device_properties(device_index).get(
        "num_vectorcore", 0
    )
    if cores <= 0:
        raise RuntimeError("NPU vector core count is unavailable")
    return cores


def _validate(x, weight, dilation, single_token):
    if x.ndim != 3 or weight.ndim != 3:
        raise ValueError("Expected input [B,C,T] and weight [C,1,K]")
    c = x.shape[1]
    k = weight.shape[2]
    if c <= 0 or k <= 0 or weight.shape[0] != c or weight.shape[1] != 1:
        raise ValueError(
            f"Expected positive C and K with weight [C,1,K], got x={tuple(x.shape)}, weight={tuple(weight.shape)}"
        )
    if x.device != weight.device or x.device.type != "npu":
        raise ValueError("Input and weight must be on the same NPU")
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        raise ValueError("Input and weight must have the same BF16 or FP16 dtype")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Input and weight must be contiguous")
    if not isinstance(dilation, int) or isinstance(dilation, bool) or dilation <= 0:
        raise ValueError("short_conv requires positive integer dilation")
    if not isinstance(single_token, bool):
        raise ValueError("single_token must be a bool")
    state_len = (k - 1) * dilation
    width = x.shape[2] - state_len
    if width <= 0 or (single_token and width != 1):
        raise ValueError(
            f"short_conv requires output width >= 1 (T > (K-1)*dilation={state_len}); "
            "single_token=True requires width=1"
        )
    return width, k


def _choose_block(b: int, c: int, t: int, width: int) -> int:
    # Preserve tuned tile sizes for decode/verify PLE shapes while keeping UB bounded
    # for arbitrary (C, K, dilation, W).
    if width == 1 and t <= 16:
        block = 512 if b == 1 else 1024
    elif width <= 4 and t <= 16:
        block = 256 if b == 1 else 512
    else:
        target = max(16, _MAX_TILE_ELEMS // max(1, t))
        block = 1 << (target.bit_length() - 1)
        block = min(block, 512)
    while block > 16 and block * t > _MAX_TILE_ELEMS and not (t <= 16 and block <= 1024):
        block //= 2
    # Avoid massively oversizing block when C is small.
    if c < block:
        block = max(16, triton.next_power_of_2(c))
    return block


def launch_info(x, weight, dilation, *, single_token=False):
    """Validate depthwise convolution inputs and choose the channel tile.

    x is contiguous [B, C, (K-1)*dilation + W] and weight is contiguous [C, 1, K]
    on the same NPU with matching BF16 or FP16 dtype, positive integer dilation,
    and W >= 1. single_token=True requires W=1 and returns [B, C]; otherwise
    returns [B, W, C].
    """
    width, k = _validate(x, weight, dilation, single_token)
    b, c, t = x.shape
    block = _choose_block(b, c, t, width)
    # Input span plus the padded tile load bounds all relative int32 offsets.
    if b * c * t + triton.next_power_of_2(block * t) >= 2**31:
        raise ValueError("short_conv input span plus tile margin exceeds safe int32 indexing")
    tasks = b * triton.cdiv(c, block)
    return dict(
        branch="empty" if b == 0 else "triton",
        output_width=width,
        kernel_size=k,
        block_size=block if b else None,
        tasks=tasks,
        grid=min(tasks, _vector_cores(x.device.index)) if b else 0,
        index_bits=32 if b else None,
    )


@triton.jit
def _packed_conv(
    X,
    Weight,
    Out,
    C: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    LOAD: tl.constexpr,
    WLOAD: tl.constexpr,
    TASKS: tl.constexpr,
    GRID: tl.constexpr,
):
    channel = tl.arange(0, BLOCK)
    iw = tl.arange(0, WLOAD)
    num_c_tiles: tl.constexpr = (C + BLOCK - 1) // BLOCK
    # Reuse is safe only if this program visits the same channels in each batch.
    REUSE: tl.constexpr = K == 4 and TASKS > GRID and GRID % num_c_tiles == 0
    if REUSE:
        c0 = (tl.program_id(0) % num_c_tiles) * BLOCK
        w = tl.load(
            Weight + c0 * K + iw,
            (iw < BLOCK * K) & (c0 * K + iw < C * K),
            other=0,
        )
        w0 = tl.gather(w, channel * K, 0).to(tl.float32)
        w1 = tl.gather(w, channel * K + 1, 0).to(tl.float32)
        w2 = tl.gather(w, channel * K + 2, 0).to(tl.float32)
        w3 = tl.gather(w, channel * K + 3, 0).to(tl.float32)
    for task in range(tl.program_id(0), TASKS, GRID):
        # One task covers one batch row and one consecutive group of channels.
        b = task // num_c_tiles
        c0 = (task % num_c_tiles) * BLOCK
        c_mask = (c0 + channel) < C
        ix = tl.arange(0, LOAD)
        x = tl.load(
            X + b * C * T + c0 * T + ix,
            (ix < BLOCK * T) & (c0 * T + ix < C * T),
            other=0,
        )
        if not REUSE:
            w = tl.load(
                Weight + c0 * K + iw,
                (iw < BLOCK * K) & (c0 * K + iw < C * K),
                other=0,
            ).to(X.dtype.element_ty)
        for token in tl.static_range(W):
            acc = tl.full((BLOCK,), 0, tl.float32)
            for tap in tl.static_range(K):
                a = tl.gather(x, channel * T + token + tap * D, 0)
                if REUSE:
                    if tap == 0:
                        v = w0
                    elif tap == 1:
                        v = w1
                    elif tap == 2:
                        v = w2
                    else:
                        v = w3
                else:
                    v = tl.gather(w, channel * K + tap, 0)
                prod = a.to(tl.float32) * v.to(tl.float32)
                acc = acc + prod
            # Write directly in the model's [batch, token, channel] order.
            tl.store(Out + (b * W + token) * C + c0 + channel, acc, mask=c_mask)


def short_conv(conv_input, weight, dilation, *, single_token=False):
    """Compute depthwise 1D convolution; see launch_info for the full contract."""
    info = launch_info(conv_input, weight, dilation, single_token=single_token)
    width = info["output_width"]
    k = info["kernel_size"]
    b, c, t = conv_input.shape
    out = torch.empty((b, width, c), dtype=conv_input.dtype, device=conv_input.device)
    if b:
        block = info["block_size"]
        _packed_conv[(info["grid"],)](
            conv_input,
            weight,
            out,
            c,
            t,
            width,
            k,
            dilation,
            block,
            triton.next_power_of_2(block * t),
            triton.next_power_of_2(block * k),
            info["tasks"],
            info["grid"],
            enable_fp_fusion=False,
        )
    return out.squeeze(1) if single_token else out
