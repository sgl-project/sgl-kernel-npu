"""One Markov draft step: add the step bias and pick one token per row, the
argmax at temperature 0 and a Gumbel-max sample otherwise.

Ported from SGLang's DSpark MarkovSampleStep for Triton-Ascend.
"""

import functools
from typing import Callable, Optional

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

# A 1024-word tile keeps the live Philox and reduction vectors within UB.
_BLOCK = 1024
# Triton-Ascend 3.2 int64 Philox uses smaller blocks to stay within 192 KB UB.
_PHILOX_BLOCK_TRITON32 = 512
# Without Philox temporaries, larger tiles reduce the number of partials on A3/A5;
# arch22 caps at 2048 so softcap/vocab_limit/store stay within 192 KB UB.
_PRECOMPUTED_BLOCK = 4096
_PRECOMPUTED_BLOCK_ARCH22 = 2048
_NO_INDEX = tl.constexpr(2147483647)
# 2**-32: maps a 32-bit Philox word to a uniform in (0, 1].
_UNIFORM_SCALE = tl.constexpr(2.3283064365386963e-10)
_PHILOX_ROUNDS = 10
_ROUND_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


def _triton_version_lt_33() -> bool:
    parts = []
    for token in triton.__version__.split(".")[:2]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts) < (3, 3)


_IS_TRITON_LT_33 = _triton_version_lt_33()


@triton.jit
def _tanh(x):
    # Numerically stable exp-based tanh; libdevice.tanh fails in Triton-Ascend 3.2.
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _mul32_i64(a, b: tl.constexpr):
    # (high, low) 32-bit words of unsigned a * b using non-overflowing int64 halves.
    b_lo: tl.constexpr = b & 0xFFFF
    b_hi: tl.constexpr = b >> 16
    p_lo = a * b_lo
    p_hi = a * b_hi
    high = (p_hi + (p_lo >> 16)) >> 16
    low = (((p_hi & 0xFFFF) << 16) + p_lo) & 0xFFFFFFFF
    return high, low


@triton.jit
def _philox_i64(key, c0, c1, c2, c3, n_rounds: tl.constexpr):
    # Bit-exact Philox4x32-10 in int64 for Triton-Ascend 3.2, avoiding both its
    # tl.philox umulhi mismatch and tl.interleave expand_shape alignment errors.
    key64 = key.to(tl.int64)
    k0 = key64 & 0xFFFFFFFF
    k1 = (key64 >> 32) & 0xFFFFFFFF
    c0 = c0.to(tl.int64) & 0xFFFFFFFF
    c1 = c1.to(tl.int64) & 0xFFFFFFFF
    c2 = c2.to(tl.int64) & 0xFFFFFFFF
    c3 = c3.to(tl.int64) & 0xFFFFFFFF
    for _ in tl.static_range(n_rounds):
        hi_b, lo_b = _mul32_i64(c2, 0xCD9E8D57)
        hi_a, lo_a = _mul32_i64(c0, 0xD2511F53)
        c0 = (hi_b ^ c1 ^ k0) & 0xFFFFFFFF
        c1 = lo_b
        c2 = (hi_a ^ c3 ^ k1) & 0xFFFFFFFF
        c3 = lo_a
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


@triton.jit
def _round_to_step_dtype(
    value, ROUND: tl.constexpr, BITEXACT_CAST: tl.constexpr = False
):
    if ROUND == 1:
        if BITEXACT_CAST:
            # Triton-Ascend 3.2 folds .to(tl.bfloat16).to(tl.float32) into a no-op.
            bits = value.to(tl.uint32, bitcast=True)
            rounding_bias = 0x7FFF + ((bits >> 16) & 1)
            rounded = ((bits + rounding_bias) & 0xFFFF0000).to(
                tl.float32, bitcast=True
            )
            value = tl.where(value == value, rounded, value)
        else:
            value = value.to(tl.bfloat16).to(tl.float32)
    if ROUND == 2:
        if BITEXACT_CAST:
            # Triton-Ascend 3.2 also folds .to(tl.float16).to(tl.float32); match
            # IEEE-754 FP16 round-to-nearest-even (normal, subnormal, overflow).
            bits = value.to(tl.uint32, bitcast=True)
            rounding_bias = 0x0FFF + ((bits >> 13) & 1)
            normal = ((bits + rounding_bias) & 0xFFFFE000).to(
                tl.float32, bitcast=True
            )
            ax = tl.abs(value)
            sub_mag = (ax + 0.5) - 0.5
            sub = tl.where(value < 0.0, -sub_mag, sub_mag)
            out = tl.where(ax < 6.103515625e-5, sub, normal)
            inf_val = tl.where(value < 0.0, -float("inf"), float("inf"))
            out = tl.where(tl.abs(out) >= 65536.0, inf_val, out)
            value = tl.where(value == value, out, value)
        else:
            value = value.to(tl.float16).to(tl.float32)
    return value


@triton.jit
def _negative_log1p_negative(uniform):
    # Compensate the rounding of 1-u: the CANN libdevice log1p loses small u.
    complement = 1.0 - uniform
    correction = (1.0 - complement) - uniform
    noise = -tl.log(complement) - correction / complement
    noise = tl.where(complement == 0.0, float("inf"), noise)
    return tl.where(uniform == 0.0, 0.0, noise)


@triton.jit(do_not_specialize=["ROWS", "KEY", "STEP", "vocab_limit"])
def _markov_sample_partial_kernel(
    B,
    X,
    T,
    OFFSET,
    L,
    P,
    E,
    BS,
    XS,
    LS,
    ES,
    WIDTH,
    PADDED,
    VOCAB_START,
    PARTS,
    ROWS,
    KEY,
    STEP,
    softcap,
    vocab_limit,
    BLOCK: tl.constexpr,
    ROUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    STORE: tl.constexpr,
    SELECT: tl.constexpr,
    SAMPLE: tl.constexpr,
    USE_EXP_NOISE: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    SOFTCAP: tl.constexpr = False,
    LIMIT: tl.constexpr = False,
    BITEXACT_CAST: tl.constexpr = False,
    USE_I64_PHILOX: tl.constexpr = False,
):
    for task in range(tl.program_id(0), ROWS * PARTS, tl.num_programs(0)):
        row, part = task // PARTS, task % PARTS
        i = part * BLOCK + tl.arange(0, BLOCK)
        valid = i < WIDTH
        in_shard = i < PADDED
        value = tl.load(X + row * XS + i, in_shard, 0).to(tl.float32)
        if HAS_BIAS:
            value += tl.load(B + row * BS + i, valid, 0).to(tl.float32)
        value = _round_to_step_dtype(value, ROUND, BITEXACT_CAST)
        if SOFTCAP:
            value = _round_to_step_dtype(
                _tanh(value / softcap) * softcap, ROUND, BITEXACT_CAST
            )
        if LIMIT:
            value = tl.where(i + VOCAB_START < vocab_limit, value, -float("inf"))
        if STORE:
            tl.store(L + row * LS + i, value.to(L.dtype.element_ty), in_shard)
        if SELECT:
            _select_block(
                value,
                T,
                OFFSET,
                P,
                E,
                ES,
                row,
                part,
                i,
                valid,
                PARTS,
                KEY,
                STEP,
                VOCAB_START,
                BLOCK,
                SAMPLE,
                USE_EXP_NOISE,
                PHILOX_ROUNDS,
                USE_I64_PHILOX,
            )


@triton.jit
def _select_block(
    value,
    T,
    OFFSET,
    P,
    E,
    ES,
    row,
    part,
    i,
    valid,
    PARTS,
    KEY,
    STEP,
    VOCAB_START,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    USE_EXP_NOISE: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    USE_I64_PHILOX: tl.constexpr = False,
):
    key = value
    if SAMPLE:
        temperature = tl.load(T + row)
    else:
        temperature = 0.0
    if temperature != 0.0:
        if USE_EXP_NOISE:
            exp_noise = tl.load(E + row * ES + i, valid, 1.0)
        else:
            if USE_I64_PHILOX:
                g = i + VOCAB_START
                quad = g // 4
                rem = g & 3
                lane = tl.zeros([BLOCK], tl.int64)
                w0, w1, w2, w3 = _philox_i64(
                    KEY,
                    quad,
                    lane + row,
                    lane + STEP,
                    (lane + tl.load(OFFSET)) & 0xFFFFFFFF,
                    PHILOX_ROUNDS,
                )
                w01 = tl.where((rem & 1) == 0, w0, w1)
                w23 = tl.where((rem & 1) == 0, w2, w3)
                bits = tl.where((rem & 2) == 0, w01, w23)
            else:
                # One Philox call yields four words; word k goes to token 4 * q + k.
                quad = (part * BLOCK + VOCAB_START) // 4 + tl.arange(0, BLOCK // 4)
                lane = tl.zeros([BLOCK // 4], tl.int64)
                w0, w1, w2, w3 = tl.philox(
                    KEY,
                    quad.to(tl.uint32),
                    (lane + row).to(tl.uint32),
                    (lane + STEP).to(tl.uint32),
                    ((lane + tl.load(OFFSET)) & 0xFFFFFFFF).to(tl.uint32),
                    PHILOX_ROUNDS,
                )
                bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
                # Triton-Ascend can sign-extend Philox uint32 words when widening.
                bits = bits.to(tl.int64) & 0xFFFFFFFF
            uniform = (bits.to(tl.float32) + 0.5) * _UNIFORM_SCALE
            exp_noise = _negative_log1p_negative(uniform)
        key = value / temperature - tl.log(exp_noise)
    nan = valid & (key != key)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, key, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (key == maximum))
    idx = tl.min(tl.where(wins, i + VOCAB_START, _NO_INDEX), 0)
    maximum = tl.where(has_nan, float("nan"), maximum)
    tl.store(P + (row * PARTS + part) * 2, maximum)
    tl.store(P + (row * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


@triton.jit(do_not_specialize=["BS"])
def _markov_sample_finish_kernel(
    P,
    OUT,
    BS,
    PARTS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for row in range(tl.program_id(0), BS, tl.num_programs(0)):
        i = tl.arange(0, BLOCK)
        valid = i < PARTS * WORLD
        rank, part = i // PARTS, i % PARTS
        offset = ((rank * BS + row) * PARTS + part) * 2
        value = tl.load(P + offset, valid, -float("inf"))
        idx = tl.load(P + offset + 1, valid, 0).to(tl.int32, bitcast=True)
        # Candidate indices are nonnegative int32 bit patterns.
        idx &= _NO_INDEX
        valid &= idx != _NO_INDEX
        nan = valid & (value != value)
        has_nan = tl.sum(nan.to(tl.int32), 0) > 0
        maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
        wins = tl.where(has_nan, nan, valid & (value == maximum))
        result = tl.min(tl.where(wins, idx, _NO_INDEX), 0)
        tl.store(OUT + row, result.to(tl.int64))


def _launch_partial(
    base_logits,
    bias,
    *,
    width,
    store,
    temperatures,
    key,
    offset,
    step,
    step_dtype,
    has_sampled_rows,
    exp_noise=None,
    vocab_start=0,
    select=True,
    softcap=None,
    vocab_limit=None,
):
    # Returns the [rows, parts * 2] (value, index bits) candidates of each block.
    rows, padded = base_logits.shape
    is_arch35 = get_hardware().generation == Generation.ARCH35
    use_i64_philox = _IS_TRITON_LT_33 and exp_noise is None
    bitexact_cast = _IS_TRITON_LT_33 and step_dtype != torch.float32
    # The padded width fixes the transport shape on every rank; WIDTH masks padding.
    if exp_noise is None:
        block = _PHILOX_BLOCK_TRITON32 if use_i64_philox else _BLOCK
    else:
        max_precomputed = (
            _PRECOMPUTED_BLOCK if is_arch35 else _PRECOMPUTED_BLOCK_ARCH22
        )
        block = min(max_precomputed, triton.next_power_of_2(padded))
    parts = triton.cdiv(padded, block)
    assert parts > 0
    partial = torch.empty(
        (rows, parts, 2), device=base_logits.device, dtype=torch.float32
    )
    launch_kwargs = {"num_warps": 1}
    if not is_arch35 and use_i64_philox:
        launch_kwargs["multibuffer"] = False
    _markov_sample_partial_kernel[(min(rows * parts, get_device_properties()[1]),)](
        base_logits if bias is None else bias,
        base_logits,
        temperatures,
        offset,
        base_logits if store is None else store,
        partial,
        base_logits if exp_noise is None else exp_noise,
        0 if bias is None else bias.stride(0),
        base_logits.stride(0),
        0 if store is None else store.stride(0),
        0 if exp_noise is None else exp_noise.stride(0),
        width,
        padded,
        vocab_start,
        parts,
        rows,
        key,
        step,
        float(softcap or 0.0),
        int(vocab_limit or 0),
        block,
        _ROUND_CODE[step_dtype],
        bias is not None,
        store is not None,
        select,
        has_sampled_rows is not False,
        exp_noise is not None,
        _PHILOX_ROUNDS,
        softcap is not None and softcap > 0,
        vocab_limit is not None,
        bitexact_cast,
        use_i64_philox,
        **launch_kwargs,
    )
    return partial.view(rows, parts * 2)


def _check(
    base_logits,
    bias,
    temperatures,
    offset,
    step_dtype,
    vocab_start,
    gather,
    gather_logits,
    logits_out,
):
    assert base_logits.ndim == bias.ndim == 2
    assert bias.shape[0] == base_logits.shape[0]
    assert bias.shape[1] <= base_logits.shape[1]
    assert bias.stride(1) == base_logits.stride(1) == 1
    assert temperatures.shape == (base_logits.shape[0],)
    assert temperatures.dtype == torch.float32 and temperatures.stride(0) == 1
    assert offset.dtype == torch.int64 and offset.numel() == 1
    assert step_dtype in _ROUND_CODE, step_dtype
    # Philox words go to tokens in quads of global ids.
    assert vocab_start % 4 == 0, vocab_start
    if logits_out is not None:
        assert logits_out.dtype == step_dtype and logits_out.stride(1) == 1
        if gather is None:
            assert logits_out.shape == base_logits.shape
        else:
            assert gather_logits is not None
            assert logits_out.shape[0] == base_logits.shape[0]


def markov_sample_step_triton(
    *,
    base_logits: torch.Tensor,
    bias: torch.Tensor,
    temperatures: torch.Tensor,
    key: int,
    offset: torch.Tensor,
    step: int,
    step_dtype: torch.dtype,
    vocab_start: int = 0,
    gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    gather_logits: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    logits_out: Optional[torch.Tensor] = None,
    has_sampled_rows: Optional[bool] = None,
    exp_noise: Optional[torch.Tensor] = None,
    softcap: Optional[float] = None,
    vocab_limit: Optional[int] = None,
) -> torch.Tensor:
    """Add bias, round to step_dtype and select global token ids on NPU.

    Zero temperatures use argmax; other rows use Philox-keyed Gumbel sampling.
    bias covers valid columns of each padded base_logits shard. gather exchanges
    per-block candidates; when logits_out is kept, gather_logits exchanges the
    step logits instead. has_sampled_rows=False compiles a greedy-only kernel.

    exp_noise optionally supplies precomputed FP32 Exp(1) samples. Generate them
    before this call, for example with ``torch.empty(...).exponential_()`` on NPU,
    to bypass Triton Philox. They must be positive, with unit column stride and
    the same shape as base_logits (or logits_out for gathered kept logits).
    The caller owns their RNG sequence; key/offset/step apply only without them.
    Capturing exponential_() requires support from the installed torch-npu build.
    Otherwise, refresh exp_noise outside the graph before each replay.
    """
    _check(
        base_logits,
        bias,
        temperatures,
        offset,
        step_dtype,
        vocab_start,
        gather,
        gather_logits,
        logits_out,
    )
    if exp_noise is not None:
        noise_shape = (
            logits_out.shape
            if gather is not None and logits_out is not None
            else base_logits.shape
        )
        assert exp_noise.shape == noise_shape
        assert exp_noise.device == base_logits.device
        assert exp_noise.dtype == torch.float32 and exp_noise.stride(1) == 1
    rows, width = bias.shape
    launch = functools.partial(
        _launch_partial,
        temperatures=temperatures,
        key=key,
        offset=offset,
        step=step,
        step_dtype=step_dtype,
        has_sampled_rows=has_sampled_rows,
        exp_noise=exp_noise,
    )
    if gather is not None and logits_out is not None:
        local = torch.empty(
            base_logits.shape, device=base_logits.device, dtype=step_dtype
        )
        launch(
            base_logits,
            bias,
            width=width,
            store=local,
            select=False,
            vocab_start=vocab_start,
            softcap=softcap,
            vocab_limit=vocab_limit,
        )
        full = gather_logits(local)[:, : logits_out.shape[1]]
        gathered = launch(full, None, width=full.shape[1], store=logits_out)
    else:
        partial = launch(
            base_logits,
            bias,
            width=width,
            store=logits_out,
            vocab_start=vocab_start,
            softcap=softcap,
            vocab_limit=vocab_limit,
        )
        gathered = partial if gather is None else gather(partial)
    parts = gathered.shape[1] // 2
    world = gathered.shape[0] // rows
    result = torch.empty(rows, device=base_logits.device, dtype=torch.int64)
    _markov_sample_finish_kernel[(min(rows, get_device_properties()[1]),)](
        gathered,
        result,
        rows,
        parts,
        world,
        triton.next_power_of_2(parts * world),
        num_warps=1,
    )
    return result
