"""Fuse the four-stream BF16 fold and RMSNorm with an optional post-mix."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit
def _post_stream(layer, first, second, third, fourth, post, comb, DEST: tl.constexpr):
    return (
        tl.load(post + DEST) * layer
        + tl.load(comb + DEST) * first
        + tl.load(comb + 4 + DEST) * second
        + tl.load(comb + 8 + DEST) * third
        + tl.load(comb + 12 + DEST) * fourth
    ).to(tl.bfloat16)


@triton.jit
def _fold_tile(
    residual,
    pre,
    layer_output,
    post,
    comb,
    updated,
    columns,
    WITH_POST: tl.constexpr,
    WIDTH: tl.constexpr,
):
    first = tl.load(residual + columns).to(tl.float32)
    second = tl.load(residual + WIDTH + columns).to(tl.float32)
    third = tl.load(residual + 2 * WIDTH + columns).to(tl.float32)
    fourth = tl.load(residual + 3 * WIDTH + columns).to(tl.float32)
    if WITH_POST:
        layer = tl.load(layer_output + columns).to(tl.float32)
        stream0 = _post_stream(layer, first, second, third, fourth, post, comb, 0)
        stream1 = _post_stream(layer, first, second, third, fourth, post, comb, 1)
        stream2 = _post_stream(layer, first, second, third, fourth, post, comb, 2)
        stream3 = _post_stream(layer, first, second, third, fourth, post, comb, 3)
        tl.store(updated + columns, stream0)
        tl.store(updated + WIDTH + columns, stream1)
        tl.store(updated + 2 * WIDTH + columns, stream2)
        tl.store(updated + 3 * WIDTH + columns, stream3)
        first = stream0.to(tl.float32)
        second = stream1.to(tl.float32)
        third = stream2.to(tl.float32)
        fourth = stream3.to(tl.float32)
    folded = (
        tl.load(pre) * first
        + tl.load(pre + 1) * second
        + tl.load(pre + 2) * third
        + tl.load(pre + 3) * fourth
    )
    return folded.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["tokens"])
def _mhc_combine_norm_kernel(
    residual,
    pre,
    norm_weight,
    layer_output,
    post,
    comb,
    updated,
    normalized,
    tokens,
    eps,
    WITH_POST: tl.constexpr,
    WIDTH: tl.constexpr,
):
    main = tl.arange(0, 4096)
    tail = 4096 + tl.arange(0, 1024)
    main_gain = tl.load(norm_weight + main).to(tl.float32)
    tail_gain = tl.load(norm_weight + tail).to(tl.float32)
    for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
        row = token.to(tl.int64) * WIDTH
        source = residual + row * 4
        destination = updated + row * 4
        coeff = pre + token * 4
        layer = layer_output + row
        post_row = post + token * 4
        matrix = comb + token * 16
        first = _fold_tile(
            source, coeff, layer, post_row, matrix, destination, main, WITH_POST, WIDTH
        )
        last = _fold_tile(
            source, coeff, layer, post_row, matrix, destination, tail, WITH_POST, WIDTH
        )
        square_sum = tl.sum(first * first, axis=0) + tl.sum(last * last, axis=0)
        inv_rms = tl.rsqrt(square_sum * (1.0 / WIDTH) + eps)
        tl.store(normalized + row + main, (first * inv_rms * main_gain).to(tl.bfloat16))
        tl.store(normalized + row + tail, (last * inv_rms * tail_gain).to(tl.bfloat16))


def mhc_combine_norm(residual, pre, norm_weight, layer_output, post, comb, eps):
    if residual.device.type != "npu":
        raise ValueError("Triton mHC combine requires an NPU")
    tokens, _, width = residual.shape
    with_post = layer_output is not None
    updated = torch.empty_like(residual) if with_post else residual
    normalized = residual.new_empty((tokens, width))
    if tokens:
        with torch.npu.device(residual.device):
            _, cores = get_device_properties()
            _mhc_combine_norm_kernel[(min(tokens, cores),)](
                residual,
                pre,
                norm_weight,
                layer_output if with_post else residual,
                post if with_post else pre,
                comb if with_post else pre,
                updated,
                normalized,
                tokens,
                eps,
                WITH_POST=with_post,
                WIDTH=width,
            )
    return updated, normalized
