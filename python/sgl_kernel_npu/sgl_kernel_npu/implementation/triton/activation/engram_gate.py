"""Fused per-copy Engram gate for Ascend."""

import torch
import triton
import triton.language as tl

from ...utils.device_utils import is_arch35


@triton.jit
def _engram_gate_kernel(
    residual,
    key_value,
    query_weight,
    key_weight,
    query,
    input_ids,
    output,
    eps,
    clamp_value,
    inv_sqrt_width,
    image_token_id,
    HAS_IMAGE: tl.constexpr,
    SIGN_BIT: tl.constexpr,
    COPIES: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // COPIES
    copy = row % COPIES
    base = row * WIDTH
    if HAS_IMAGE:
        if tl.load(input_ids + token) == image_token_id:
            for start in range(0, WIDTH, BLOCK):
                columns = start + tl.arange(0, BLOCK)
                tl.store(output + base + columns, tl.load(residual + base + columns))
            return
    key_base = (row + token) * WIDTH
    value_base = (token * (COPIES + 1) + COPIES) * WIDTH
    query_sum = 0.0
    key_sum = 0.0
    product = 0.0
    for start in range(0, WIDTH, BLOCK):
        columns = start + tl.arange(0, BLOCK)
        query_values = tl.load(query + base + columns).to(tl.float32)
        keys = tl.load(key_value + key_base + columns).to(tl.float32)
        query_gain = tl.load(query_weight + copy * WIDTH + columns).to(tl.float32)
        key_gain = tl.load(key_weight + copy * WIDTH + columns).to(tl.float32)
        query_sum += tl.sum(query_values * query_values, axis=0)
        key_sum += tl.sum(keys * keys, axis=0)
        product += tl.sum(query_values * (query_gain * key_gain) * keys, axis=0)
    inv_query = tl.rsqrt(query_sum * (1.0 / WIDTH) + eps)
    inv_key = tl.rsqrt(key_sum * (1.0 / WIDTH) + eps)
    dot = product * (inv_query * inv_key) * inv_sqrt_width
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), clamp_value))
    negative = dot.to(tl.int32, bitcast=True) < 0 if SIGN_BIT else dot < 0.0
    signed_root = tl.where(negative, -magnitude, magnitude)
    gate = 1.0 / (1.0 + tl.exp(-signed_root))
    for start in range(0, WIDTH, BLOCK):
        columns = start + tl.arange(0, BLOCK)
        original = tl.load(residual + base + columns).to(tl.float32)
        value = tl.load(key_value + value_base + columns).to(tl.float32)
        tl.store(output + base + columns, (original + gate * value).to(tl.bfloat16))


def engram_gate(
    residual,
    key_value,
    query_weight,
    key_weight,
    eps,
    clamp_value,
    query,
    input_ids,
    image_token_id,
):
    if residual.device.type != "npu":
        raise ValueError("Triton Engram gating requires an NPU")
    output = torch.empty_like(residual)
    if not output.numel():
        return output
    tokens, copies, width = residual.shape
    with torch.npu.device(residual.device):
        _engram_gate_kernel[(tokens * copies,)](
            residual,
            key_value,
            query_weight,
            key_weight,
            query,
            residual if input_ids is None else input_ids,
            output,
            eps,
            clamp_value,
            width**-0.5,
            image_token_id if input_ids is not None else -1,
            HAS_IMAGE=input_ids is not None,
            SIGN_BIT=not is_arch35(),
            COPIES=copies,
            WIDTH=width,
            BLOCK=1024,
        )
    return output
