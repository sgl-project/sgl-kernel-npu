"""Fused RMSNorm/RoPE/FP8-FP4 cast and paged KV-cache store operator."""

import importlib
from dataclasses import replace

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.implementation.torch_native.utils.kv_quant_ref import (
    ref_cast_to_bf16,
)
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    FP4_INDEX_KV_FORMAT,
    PLATFORM,
    V41_FORMAT,
    V41_FP4_FORMAT,
    KVCacheFormat,
    KVCacheTensors,
    split_kv_cache,
)
from sgl_kernel_npu.operators.mem_cache import (
    CastArgs,
    ContiguousOutArgs,
    KVCacheOutArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_cast_store_kvcache,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from sgl_kernel_npu.operators.utils.registry import UnsupportedGenerationError

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_test_impls,
    make_executor,
    skip_unless_tilelang_available,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="This operator targets arch22 and arch35",
)

# Allow one FP8 rounding step in dense scale outputs; fused norm/RoPE outputs
# may differ from the unfused PyTorch reference by a BF16 ulp, so written KV
# cache rows are compared after dequantization with BF16 tolerance.
QUANT_STANDARD = {"torch.float8_e4m3fn": AccuracyStandard(atol=0.01, rtol=0.13)}

# Production token volumes selected for performance collection.
perf_shape = [
    ("dense", "e4m3-g32-ue8m0", 4096),
    ("cache", V41_FORMAT, 4096, None),
    ("cache", V41_FP4_FORMAT, 4096, None),
    ("cache", FP4_INDEX_KV_FORMAT, 4096, None),
]


def _raw(tensor):
    """Compare BF16 through raw bits so NPU BF16 equal restrictions do not apply."""
    if tensor.dtype == torch.bfloat16:
        return tensor.contiguous().view(torch.uint8)
    return tensor


def _snapshot(kwargs):
    saved = {"x": _raw(kwargs["x"]).clone()}
    if kwargs["norm_args"] is not None:
        saved["weight"] = _raw(kwargs["norm_args"].weight).clone()
    if kwargs["rope_args"] is not None:
        saved["positions"] = kwargs["rope_args"].positions.clone()
        saved["cos_sin"] = kwargs["rope_args"].cos_sin_cache.clone()
    return saved


def _assert_unchanged(kwargs, saved, slots=None):
    assert torch.equal(_raw(kwargs["x"]), saved["x"])
    if kwargs["norm_args"] is not None:
        assert torch.equal(_raw(kwargs["norm_args"].weight), saved["weight"])
    if kwargs["rope_args"] is not None:
        assert torch.equal(kwargs["rope_args"].positions, saved["positions"])
        assert torch.equal(kwargs["rope_args"].cos_sin_cache, saved["cos_sin"])
    if slots is not None:
        assert torch.equal(slots, saved["slots"])


def _make_inputs(case):
    n = case["n"]
    num_heads = case["num_heads"]
    head_dim = case["head_dim"]
    seed = case.get("seed", 17)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ndim = case.get("input_ndim", 3)
    token_padding = case.get("token_padding", 0)

    x_cpu = torch.randn(
        (n, num_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
        device="cpu",
    )
    if token_padding:
        assert token_padding >= num_heads * head_dim and token_padding % 16 == 0
        storage = torch.zeros((n, token_padding), dtype=torch.bfloat16, device="cpu")
        storage[:, : num_heads * head_dim] = x_cpu.reshape(n, -1)
        x = storage.to("npu")[:, : num_heads * head_dim].view(n, num_heads, head_dim)
    else:
        x = x_cpu.to("npu")
    if input_ndim == 2:
        assert num_heads == 1
        x = x[:, 0]

    norm_args = None
    if case.get("do_norm", False):
        weight = torch.randn(
            head_dim, generator=generator, dtype=torch.bfloat16, device="cpu"
        ).to("npu")
        norm_args = NormArgs(weight, eps=case.get("eps", 1e-6))

    rope_args = None
    if case.get("do_rope", True):
        rotary_dim = case.get("rotary_dim", 64)
        max_pos = max(64, n + 8)
        positions_dtype = case.get("positions_dtype", torch.int32)
        positions = (
            torch.randint(
                0,
                max_pos,
                (n,),
                generator=generator,
                dtype=torch.int64,
                device="cpu",
            )
            .to(positions_dtype)
            .to("npu")
        )
        cos_sin = torch.randn(
            (max_pos, rotary_dim),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        ).to("npu")
        rope_args = RopeArgs(
            positions=positions,
            cos_sin_cache=cos_sin,
            rotary_dim=rotary_dim,
            is_neox=case.get("is_neox", False),
            offset=case.get("offset"),
            conjugate=case.get("conjugate", False),
            round_coefficients=case.get("round_coefficients", False),
        )

    return {
        "x": x,
        "norm_args": norm_args,
        "rope_args": rope_args,
        "cast_args": case.get("cast_args"),
        "out_args": None,
    }


def _make_slots(n, num_blocks, block_size, seed, *, all_invalid=False):
    if n == 0:
        return torch.empty(0, dtype=torch.int32, device="npu")
    if all_invalid:
        return torch.full((n,), -1, dtype=torch.int32, device="npu")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    total = num_blocks * block_size
    valid = max(1, n * 3 // 4)
    assert valid <= total
    chosen = torch.randperm(total, generator=generator, device="cpu")[:valid].to(
        torch.int32
    )
    slots = torch.full((n,), -1, dtype=torch.int32, device="cpu")
    rows = torch.randperm(n, generator=generator, device="cpu")[:valid]
    slots[rows] = chosen
    return slots.to("npu")


def _make_guarded_pair(layout, num_blocks, block_size, seed):
    alignment = 512 if layout.do_cast else 32
    page_bytes = block_size * layout.bytes_per_token
    page_stride = (page_bytes + alignment - 1) // alignment * alignment + 3 * alignment
    storage_offset = 2 * alignment
    total = storage_offset + num_blocks * page_stride + 2 * alignment
    shape = (num_blocks, block_size, 1, layout.bytes_per_token)
    strides = (page_stride, layout.bytes_per_token, layout.bytes_per_token, 1)
    generator = torch.Generator(device="cpu").manual_seed(seed + 700)
    initial = torch.randint(
        0, 256, shape, generator=generator, dtype=torch.uint8, device="cpu"
    )
    initial_npu = initial.to("npu")

    def make():
        backing = torch.full((total,), 0xA5, dtype=torch.uint8, device="npu")
        cache = backing.as_strided(shape, strides, storage_offset)
        cache.copy_(initial_npu)
        return backing, cache

    actual_backing, actual_cache = make()
    expected_backing, expected_cache = make()
    return actual_backing, actual_cache, expected_backing, expected_cache


def _assert_cache_backing_matches(
    actual_backing,
    actual_cache,
    expected_backing,
    expected_cache,
    layout,
    slots,
):
    """Keep guard/untouched bytes exact and compare written rows by value."""
    cache_bytes = torch.zeros_like(actual_backing, dtype=torch.bool)
    cache_bytes.as_strided(
        actual_cache.shape, actual_cache.stride(), actual_cache.storage_offset()
    ).fill_(True)
    guard = ~cache_bytes
    assert torch.equal(actual_backing[guard], expected_backing[guard])

    num_blocks, block_size = actual_cache.shape[:2]
    written = torch.zeros(
        num_blocks * block_size, dtype=torch.bool, device=actual_cache.device
    )
    valid_slots = slots[slots >= 0].to(torch.int64)
    written[valid_slots] = True
    written = written.view(num_blocks, block_size)
    assert torch.equal(actual_cache[~written], expected_cache[~written])
    if valid_slots.numel() == 0:
        return

    _, actual_parts = split_kv_cache(actual_cache, layout)
    _, expected_parts = split_kv_cache(expected_cache, layout)
    quantized_bytes = layout.quantized_bytes
    sf_bytes = layout.sf_bytes
    quantized_dtype = actual_parts.quantized_data.dtype
    sf_dtype = actual_parts.sf_data.dtype

    def gather_rows(parts):
        # Index through uint8: NPU Index does not accept FP8 tensors.
        quantized = (
            parts.quantized_data.view(torch.uint8)
            .reshape(num_blocks * block_size, quantized_bytes)[valid_slots]
            .view(quantized_dtype)
        )
        sf = parts.sf_data.view(torch.uint8).reshape(num_blocks * block_size, sf_bytes)[
            valid_slots
        ]
        if layout.sf_format == "ue8m0":
            sf = sf.view(PLATFORM.fp8_sf_type)
        else:
            sf = sf.view(sf_dtype)
        return quantized, sf

    actual_quantized, actual_sf = gather_rows(actual_parts)
    expected_quantized, expected_sf = gather_rows(expected_parts)
    actual_bf16 = ref_cast_to_bf16(
        KVCacheTensors(actual_quantized, actual_sf, None), layout
    )
    expected_bf16 = ref_cast_to_bf16(
        KVCacheTensors(expected_quantized, expected_sf, None), layout
    )
    assert_accuracy(actual_bf16, expected_bf16)


def _resolve_impls(impl, impl_ref):
    if impl is None or impl_ref is None:
        default_impl, default_ref = get_test_impls()
        if impl is None:
            impl = default_impl
        if impl_ref is None:
            impl_ref = default_ref
    return impl, impl_ref


_BF16_CASES = [
    pytest.param(
        dict(
            n=37,
            num_heads=12,
            head_dim=128,
            do_norm=False,
            do_rope=True,
            rotary_dim=64,
        ),
        id="rope-only-12x128",
    ),
    pytest.param(
        dict(
            n=33,
            num_heads=4,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            rotary_dim=64,
            token_padding=2304,
        ),
        id="norm-rope-padded-4x512",
    ),
    pytest.param(
        dict(
            n=17,
            num_heads=1,
            head_dim=128,
            do_norm=True,
            do_rope=False,
            input_ndim=2,
        ),
        id="norm-only-2d",
    ),
    pytest.param(
        dict(
            n=19,
            num_heads=1,
            head_dim=128,
            do_norm=False,
            do_rope=True,
            rotary_dim=128,
            is_neox=True,
            conjugate=True,
            positions_dtype=torch.int64,
            input_ndim=2,
        ),
        id="neox-conj-i64-r128-2d",
    ),
    pytest.param(
        dict(
            n=21,
            num_heads=2,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            rotary_dim=64,
            round_coefficients=True,
        ),
        id="rounded-rope-2x128",
    ),
    pytest.param(
        dict(n=0, num_heads=4, head_dim=128, do_norm=True, do_rope=True),
        id="empty",
    ),
]


def _check_plain(case, impl=None, impl_ref=None):
    kwargs = _make_inputs(case)
    saved = _snapshot(kwargs)
    executor = check_accuracy(
        fused_norm_rope_cast_store_kvcache,
        kwargs=kwargs,
        impl=impl,
        impl_ref=impl_ref,
        standard=QUANT_STANDARD,
    )
    if not executor.accuracy_checked:
        executor()
    _assert_unchanged(kwargs, saved)
    return executor


@pytest.mark.parametrize("case", _BF16_CASES)
def test_fused_bf16_transform_accuracy(case):
    _check_plain(case)


_DENSE_CASES = [
    pytest.param(
        dict(
            name="e4m3-g32-ue8m0",
            n=17,
            num_heads=4,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            token_padding=640,
            cast_args=CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
        ),
        id="e4m3-g32-ue8m0-3d-padded",
    ),
    pytest.param(
        dict(
            name="e4m3-g32-native-mx-ceil",
            n=11,
            num_heads=2,
            head_dim=128,
            do_norm=False,
            do_rope=True,
            cast_args=CastArgs(
                "e4m3",
                32,
                round_sf=True,
                sf_format="ue8m0",
                native_mx_ceil=True,
            ),
        ),
        id="e4m3-g32-native-mx-ceil",
    ),
    pytest.param(
        dict(
            name="e4m3-g64-ue8m0",
            n=9,
            num_heads=1,
            head_dim=128,
            do_norm=False,
            do_rope=False,
            input_ndim=2,
            cast_args=CastArgs("e4m3", 64, round_sf=True, sf_format="ue8m0"),
        ),
        id="e4m3-g64-ue8m0-no-transform",
    ),
    pytest.param(
        dict(
            name="e4m3-g128-fp32",
            n=13,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=False,
            input_ndim=2,
            cast_args=CastArgs("e4m3", 128, round_sf=True, sf_format="fp32"),
        ),
        id="e4m3-g128-fp32-2d",
    ),
    pytest.param(
        dict(
            name="e2m1-g32-ue8m0",
            n=19,
            num_heads=4,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            token_padding=768,
            cast_args=CastArgs("e2m1", 32, round_sf=True, sf_format="ue8m0"),
        ),
        id="e2m1-g32-ue8m0-3d-padded",
    ),
    pytest.param(
        dict(
            name="e2m1-g16-e4m3",
            n=13,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=False,
            input_ndim=2,
            cast_args=CastArgs("e2m1", 16, round_sf=False, sf_format="e4m3"),
        ),
        id="e2m1-g16-e4m3-2d",
    ),
    pytest.param(
        dict(
            name="e4m3-cast-back",
            n=11,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            token_padding=1792,
            input_ndim=2,
            cast_args=CastArgs(
                "e4m3", 32, round_sf=True, sf_format="ue8m0", cast_back=True
            ),
        ),
        id="e4m3-g32-cast-back-padded-2d",
    ),
    pytest.param(
        dict(
            name="e4m3-g32-perf",
            n=4096,
            num_heads=4,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            cast_args=CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
        ),
        id="e4m3-g32-perf-n4096",
    ),
]


@pytest.mark.parametrize("case", _DENSE_CASES)
def test_fused_dense_quant_accuracy(case):
    executor = _check_plain(case)
    check_performance(
        executor,
        enable_perf=("dense", case["name"], case["n"]) in perf_shape,
    )


def _empty_npu(shape, dtype, fill=None):
    if dtype == torch.float8_e4m3fn:
        tensor = torch.empty(shape, dtype=dtype).to("npu")
    else:
        tensor = torch.empty(shape, dtype=dtype, device="npu")
    if fill is not None:
        tensor.fill_(fill)
    return tensor


@pytest.mark.parametrize(
    "case,case_kind",
    [
        pytest.param(
            dict(
                n=11,
                num_heads=2,
                head_dim=128,
                do_norm=True,
                do_rope=True,
                input_ndim=3,
            ),
            "tensor",
            id="bf16-tensor-3d",
        ),
        pytest.param(
            dict(
                n=9,
                num_heads=1,
                head_dim=128,
                do_norm=True,
                do_rope=False,
                input_ndim=2,
            ),
            "tensor",
            id="bf16-tensor-2d",
        ),
        pytest.param(
            dict(
                n=13,
                num_heads=2,
                head_dim=128,
                do_norm=True,
                do_rope=True,
                input_ndim=3,
            ),
            "contiguous",
            id="bf16-contiguous-3d",
        ),
    ],
)
def test_fused_preallocated_bf16_outputs(case, case_kind):
    impl, impl_ref = _resolve_impls(None, None)
    kwargs = _make_inputs(case)
    saved = _snapshot(kwargs)
    out_actual = _empty_npu(kwargs["x"].shape, torch.bfloat16, fill=-7.0)
    out_expected = out_actual.clone()
    if case_kind == "tensor":
        out_actual_args, out_expected_args = out_actual, out_expected
    else:
        out_actual_args = ContiguousOutArgs(out=out_actual)
        out_expected_args = ContiguousOutArgs(out=out_expected)
    actual = fused_norm_rope_cast_store_kvcache(
        **{**kwargs, "out_args": out_actual_args}, impl=impl
    )
    expected = fused_norm_rope_cast_store_kvcache(
        **{**kwargs, "out_args": out_expected_args}, impl=impl_ref
    )
    assert actual.data_ptr() == out_actual.data_ptr()
    assert expected.data_ptr() == out_expected.data_ptr()
    assert_accuracy(actual, expected)
    assert_accuracy(out_actual, out_expected)
    _assert_unchanged(kwargs, saved)


@pytest.mark.parametrize(
    "case,case_kind",
    [
        pytest.param(
            dict(
                n=11,
                num_heads=2,
                head_dim=128,
                do_norm=True,
                do_rope=True,
                input_ndim=3,
                cast_args=CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
            ),
            "contiguous",
            id="quant-contiguous-3d",
        ),
        pytest.param(
            dict(
                n=9,
                num_heads=1,
                head_dim=128,
                do_norm=True,
                do_rope=True,
                input_ndim=2,
                cast_args=CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
            ),
            "contiguous",
            id="quant-contiguous-2d",
        ),
        pytest.param(
            dict(
                n=7,
                num_heads=1,
                head_dim=128,
                do_norm=False,
                do_rope=True,
                input_ndim=2,
                cast_args=CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
            ),
            "tensor",
            id="quant-tensor-2d",
        ),
    ],
)
def test_fused_preallocated_dense_outputs(case, case_kind):
    impl, impl_ref = _resolve_impls(None, None)
    kwargs = _make_inputs(case)
    saved = _snapshot(kwargs)
    x = kwargs["x"]
    n = x.shape[0]
    if x.ndim == 2:
        shape = (n, 128)
        sf_shape = (n, 2)
    else:
        shape = (n, 2, 128)
        sf_shape = (n, 2, 2)
    out_actual = _empty_npu(shape, torch.float8_e4m3fn)
    out_expected = _empty_npu(shape, torch.float8_e4m3fn)
    sf_actual = _empty_npu(sf_shape, torch.int16)
    sf_expected = _empty_npu(sf_shape, torch.int16)
    if case_kind == "contiguous":
        out_actual_args = ContiguousOutArgs(out=out_actual, sf=sf_actual)
        out_expected_args = ContiguousOutArgs(out=out_expected, sf=sf_expected)
    else:
        out_actual_args, out_expected_args = out_actual, out_expected
    actual = fused_norm_rope_cast_store_kvcache(
        **{**kwargs, "out_args": out_actual_args}, impl=impl
    )
    expected = fused_norm_rope_cast_store_kvcache(
        **{**kwargs, "out_args": out_expected_args}, impl=impl_ref
    )
    assert isinstance(actual, tuple) and isinstance(expected, tuple)
    assert actual[0].data_ptr() == out_actual.data_ptr()
    assert actual[1].shape == sf_shape and expected[1].shape == sf_shape
    if case_kind == "contiguous":
        assert actual[1].data_ptr() == sf_actual.data_ptr()
        assert torch.equal(sf_actual, sf_expected)
    assert_accuracy(actual, expected, QUANT_STANDARD)
    _assert_unchanged(kwargs, saved)


_CACHE_CASES = [
    pytest.param(
        dict(
            layout=V41_FORMAT,
            block_size=64,
            n=97,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
        ),
        id="v41-cache-only",
    ),
    pytest.param(
        dict(
            layout=V41_FORMAT,
            block_size=64,
            n=4096,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
        ),
        id="v41-cache-only-perf",
    ),
    pytest.param(
        dict(
            layout=V41_FORMAT,
            block_size=64,
            n=37,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage="norm",
        ),
        id="v41-out-norm",
    ),
    pytest.param(
        dict(
            layout=V41_FORMAT,
            block_size=64,
            n=41,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=3,
            out_stage="transform",
        ),
        id="v41-out-transform-3d",
    ),
    pytest.param(
        dict(
            layout=V41_FORMAT,
            block_size=64,
            n=29,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage="cast_back",
        ),
        id="v41-out-cast-back",
    ),
    pytest.param(
        dict(
            layout=V41_FORMAT,
            block_size=64,
            n=19,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
            all_invalid=True,
        ),
        id="v41-all-invalid",
    ),
    pytest.param(
        dict(
            layout=V41_FP4_FORMAT,
            block_size=64,
            n=83,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
        ),
        id="v41-fp4-cache-only",
    ),
    pytest.param(
        dict(
            layout=V41_FP4_FORMAT,
            block_size=64,
            n=4096,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
        ),
        id="v41-fp4-cache-only-perf",
    ),
    pytest.param(
        dict(
            layout=V41_FP4_FORMAT,
            block_size=64,
            n=37,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage="norm",
        ),
        id="v41-fp4-out-norm",
    ),
    pytest.param(
        dict(
            layout=V41_FP4_FORMAT,
            block_size=64,
            n=29,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage="transform",
        ),
        id="v41-fp4-out-transform",
    ),
    pytest.param(
        dict(
            layout=FP4_INDEX_KV_FORMAT,
            block_size=8,
            n=73,
            num_heads=1,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
        ),
        id="fp4-index-cache-only",
    ),
    pytest.param(
        dict(
            layout=FP4_INDEX_KV_FORMAT,
            block_size=8,
            n=4096,
            num_heads=1,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage=None,
        ),
        id="fp4-index-cache-only-perf",
    ),
    pytest.param(
        dict(
            layout=FP4_INDEX_KV_FORMAT,
            block_size=8,
            n=25,
            num_heads=1,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            out_stage="norm",
        ),
        id="fp4-index-out-norm",
    ),
]


def _run_cache_case(case, impl=None, impl_ref=None):
    impl, impl_ref = _resolve_impls(impl, impl_ref)
    inputs = _make_inputs(case)
    saved = _snapshot(inputs)
    x = inputs["x"]
    n = x.shape[0]
    layout = case["layout"]
    block_size = case["block_size"]
    seed = case.get("seed", 33)
    num_blocks = max(4, (n + block_size - 1) // block_size + 4)
    slots = _make_slots(
        n,
        num_blocks,
        block_size,
        seed,
        all_invalid=case.get("all_invalid", False),
    )
    saved["slots"] = slots.clone()
    (
        actual_backing,
        actual_cache,
        expected_backing,
        expected_cache,
    ) = _make_guarded_pair(layout, num_blocks, block_size, seed)
    out_stage = case.get("out_stage")
    if out_stage:
        out_actual = _empty_npu(x.shape, torch.bfloat16, fill=-7.0)
        out_expected = out_actual.clone()
    else:
        out_actual = out_expected = None
    cast_args = CastArgs.from_cache_format(layout)
    actual_out_args = KVCacheOutArgs(
        actual_cache,
        slots,
        out=out_actual,
        out_stage=out_stage or "transform",
        layout=layout,
    )
    expected_out_args = replace(
        actual_out_args, kv_cache=expected_cache, out=out_expected
    )
    kwargs = {**inputs, "cast_args": cast_args}
    expected = fused_norm_rope_cast_store_kvcache(
        **{**kwargs, "out_args": expected_out_args}, impl=impl_ref
    )
    actual = fused_norm_rope_cast_store_kvcache(
        **{**kwargs, "out_args": actual_out_args}, impl=impl
    )
    _assert_unchanged(inputs, saved, slots)
    if out_stage:
        assert actual.shape == out_actual.shape == expected.shape
        assert actual.data_ptr() == out_actual.data_ptr()
        assert expected.data_ptr() == out_expected.data_ptr()
        assert_accuracy(actual, expected)
        assert_accuracy(out_actual, out_expected)
    else:
        assert actual is None and expected is None
    _assert_cache_backing_matches(
        actual_backing,
        actual_cache,
        expected_backing,
        expected_cache,
        layout,
        slots,
    )
    return make_executor(
        fused_norm_rope_cast_store_kvcache,
        args=(
            inputs["x"],
            inputs["norm_args"],
            inputs["rope_args"],
            cast_args,
            actual_out_args,
        ),
        impl=impl,
        impl_ref=impl_ref,
        accuracy_checked=True,
    )


@pytest.mark.parametrize("case", _CACHE_CASES)
def test_fused_cache_store_accuracy(case):
    executor = _run_cache_case(case)
    check_performance(
        executor,
        enable_perf=(
            "cache",
            case["layout"],
            case["n"],
            case.get("out_stage"),
        )
        in perf_shape
        and not case.get("all_invalid", False),
    )


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                n=37,
                num_heads=12,
                head_dim=128,
                do_norm=False,
                do_rope=True,
                rotary_dim=64,
            ),
            id="tilelang-bf16-rope-only",
        ),
        pytest.param(
            dict(
                n=17,
                num_heads=4,
                head_dim=128,
                do_norm=True,
                do_rope=True,
                token_padding=640,
                cast_args=CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
            ),
            id="tilelang-e4m3-g32",
        ),
        pytest.param(
            dict(
                n=13,
                num_heads=1,
                head_dim=512,
                do_norm=True,
                do_rope=False,
                input_ndim=2,
                cast_args=CastArgs("e2m1", 16, round_sf=False, sf_format="e4m3"),
            ),
            id="tilelang-e2m1-g16-e4m3",
        ),
        pytest.param(
            dict(
                n=11,
                num_heads=1,
                head_dim=512,
                do_norm=True,
                do_rope=True,
                input_ndim=2,
                cast_args=CastArgs(
                    "e4m3",
                    32,
                    round_sf=True,
                    sf_format="ue8m0",
                    cast_back=True,
                ),
            ),
            id="tilelang-e4m3-cast-back",
        ),
    ],
)
def test_fused_tilelang_explicit_plain(case):
    _check_plain(case, impl="tilelang", impl_ref="torch_native")


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                layout=V41_FORMAT,
                block_size=64,
                n=37,
                num_heads=1,
                head_dim=512,
                do_norm=True,
                do_rope=True,
                input_ndim=2,
                out_stage="transform",
            ),
            id="tilelang-v41-out-transform-2d",
        ),
        pytest.param(
            dict(
                layout=V41_FORMAT,
                block_size=64,
                n=29,
                num_heads=1,
                head_dim=512,
                do_norm=True,
                do_rope=True,
                input_ndim=2,
                out_stage="cast_back",
            ),
            id="tilelang-v41-out-cast-back",
        ),
        pytest.param(
            dict(
                layout=V41_FP4_FORMAT,
                block_size=64,
                n=37,
                num_heads=1,
                head_dim=512,
                do_norm=True,
                do_rope=True,
                input_ndim=2,
                out_stage="norm",
            ),
            id="tilelang-v41-fp4-out-norm",
        ),
        pytest.param(
            dict(
                layout=FP4_INDEX_KV_FORMAT,
                block_size=8,
                n=73,
                num_heads=1,
                head_dim=128,
                do_norm=True,
                do_rope=True,
                input_ndim=2,
                out_stage=None,
            ),
            id="tilelang-fp4-index-cache-only",
        ),
    ],
)
def test_fused_tilelang_explicit_cache(case):
    _run_cache_case(case, impl="tilelang", impl_ref="torch_native")


def test_fused_tilelang_unsupported_on_arch22():
    if get_hardware().generation is not Generation.ARCH22:
        pytest.skip("arch22-only unsupported-generation check")
    case = dict(
        n=9,
        num_heads=1,
        head_dim=128,
        do_norm=True,
        do_rope=True,
        input_ndim=2,
    )
    with pytest.raises(UnsupportedGenerationError):
        fused_norm_rope_cast_store_kvcache(**_make_inputs(case), impl="tilelang")


@skip_unless_tilelang_available()
def test_fused_disable_tilelang_env_fallback(monkeypatch):
    fused_op_module = importlib.import_module(
        "sgl_kernel_npu.operators.mem_cache.fused_norm_rope_cast_store_kvcache"
    )
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

    case = dict(
        n=9,
        num_heads=1,
        head_dim=128,
        do_norm=True,
        do_rope=True,
        input_ndim=2,
    )
    kwargs = _make_inputs(case)
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert not tilelang_available()

    original = fused_op_module._torch_native_impl
    calls = []

    def spy(*args, **kw):
        calls.append(True)
        return original(*args, **kw)

    with monkeypatch.context() as context:
        context.setattr(fused_op_module, "_torch_native_impl", spy)
        context.setattr(
            fused_op_module,
            "_get_tilelang_mod",
            lambda: (_ for _ in ()).throw(
                AssertionError("auto must not call TileLang when disabled")
            ),
        )
        executor = check_accuracy(
            fused_norm_rope_cast_store_kvcache,
            kwargs=kwargs,
            impl="auto",
            impl_ref="torch_native",
        )
        if not executor.accuracy_checked:
            executor()
    assert calls

    check_accuracy(
        fused_norm_rope_cast_store_kvcache,
        kwargs=kwargs,
        impl="tilelang",
        impl_ref="torch_native",
    )


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "layout,block_size,n",
    [
        pytest.param(V41_FORMAT, 64, 37, id="v41"),
        pytest.param(V41_FP4_FORMAT, 64, 37, id="v41-fp4"),
        pytest.param(FP4_INDEX_KV_FORMAT, 8, 25, id="fp4-index"),
    ],
)
def test_fused_cache_store_graph_replay(layout, block_size, n):
    case = dict(
        layout=layout,
        block_size=block_size,
        n=n,
        num_heads=1,
        head_dim=layout.num_elements,
        do_norm=True,
        do_rope=True,
        input_ndim=2,
        out_stage=None,
    )
    inputs = _make_inputs(case)
    seed = 41
    num_blocks = max(4, (n + block_size - 1) // block_size + 4)
    slots = _make_slots(n, num_blocks, block_size, seed)
    (
        actual_backing,
        actual_cache,
        expected_backing,
        expected_cache,
    ) = _make_guarded_pair(layout, num_blocks, block_size, seed)
    cast_args = CastArgs.from_cache_format(layout)
    actual_out_args = KVCacheOutArgs(
        actual_cache, slots, layout=layout, out_stage="transform"
    )
    expected_out_args = replace(actual_out_args, kv_cache=expected_cache)
    kwargs = {**inputs, "cast_args": cast_args}

    for _ in range(3):
        fused_norm_rope_cast_store_kvcache(
            **{**kwargs, "out_args": actual_out_args}, impl="tilelang"
        )
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_norm_rope_cast_store_kvcache(
            **{**kwargs, "out_args": actual_out_args}, impl="tilelang"
        )

    for step in range(2):
        new_slots = _make_slots(n, num_blocks, block_size, seed + 100 + step)
        slots.copy_(new_slots)
        actual_backing.fill_(0xA5)
        actual_cache.copy_(expected_cache)
        graph.replay()
        torch.npu.synchronize()
        fused_norm_rope_cast_store_kvcache(
            **{**kwargs, "out_args": expected_out_args},
            impl="torch_native",
        )
        _assert_cache_backing_matches(
            actual_backing,
            actual_cache,
            expected_backing,
            expected_cache,
            layout,
            slots,
        )


@skip_unless_tilelang_available()
@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "bad",
    [
        "x_dtype",
        "x_ndim",
        "x_last_stride",
        "x_token_stride",
        "norm_weight_shape",
        "norm_weight_dtype",
        "norm_weight_noncontiguous",
        "norm_weight_cpu",
        "positions_shape",
        "positions_dtype",
        "positions_noncontiguous",
        "positions_cpu",
        "cos_sin_dtype",
        "cos_sin_width",
        "cos_sin_noncontiguous",
        "cos_sin_cpu",
        "rope_rotary_dim",
        "rope_offset",
        "cast_sf_format",
        "cast_bad_fmt",
        "cast_head_dim",
        "cast_ue8m0_unrounded",
        "cast_e4m3_rounded",
        "cast_e2m1_combo",
        "cast_e4m3_groups",
        "cast_native_mx_ceil_fp4",
        "cast_back_with_fp4",
        "cache_without_cast",
        "cache_dtype",
        "cache_3d",
        "cache_layout_mismatch",
        "cache_out_stage_cast_back_fp4",
        "slot_shape",
        "slot_dtype",
        "slot_noncontiguous",
        "slot_cpu",
        "out_dtype",
        "out_shape",
        "out_noncontiguous",
        "out_stage_bad",
        "out_args_bad_type",
    ],
)
def test_fused_rejects_invalid_metadata(bad):
    layout = V41_FORMAT
    if (
        bad.startswith("cache_")
        or bad.startswith("slot_")
        or bad == "out_dtype"
        or bad == "out_shape"
        or bad == "out_noncontiguous"
        or bad == "out_stage_bad"
    ):
        cast_args = CastArgs.from_cache_format(layout)
        case = dict(
            n=9,
            num_heads=1,
            head_dim=512,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
            cast_args=cast_args,
        )
    else:
        case = dict(
            n=9,
            num_heads=1,
            head_dim=128,
            do_norm=True,
            do_rope=True,
            input_ndim=2,
        )
    kwargs = _make_inputs(case)
    n = kwargs["x"].shape[0]

    if (
        bad.startswith("cache_")
        or bad.startswith("slot_")
        or bad == "out_dtype"
        or bad == "out_shape"
        or bad == "out_noncontiguous"
        or bad == "out_stage_bad"
    ):
        block_size = 64
        cache = torch.zeros(
            (4, block_size, 1, layout.bytes_per_token),
            dtype=torch.uint8,
            device="npu",
        )
        slots = torch.zeros(n, dtype=torch.int32, device="npu")
        out_bf16 = torch.zeros(
            (n, layout.num_elements), dtype=torch.bfloat16, device="npu"
        )
        kwargs["out_args"] = KVCacheOutArgs(cache, slots, out=out_bf16, layout=layout)

    if bad == "x_dtype":
        kwargs["x"] = kwargs["x"].float()
    elif bad == "x_ndim":
        kwargs["x"] = kwargs["x"].unsqueeze(0).unsqueeze(0)
    elif bad == "x_last_stride":
        storage = torch.randn((n, 128 * 2), dtype=torch.bfloat16, device="npu")
        kwargs["x"] = storage[:, ::2]
    elif bad == "x_token_stride":
        storage = torch.randn((n, 128 + 1), dtype=torch.bfloat16, device="npu")
        kwargs["x"] = storage[:, :128]
    elif bad == "norm_weight_shape":
        weight = kwargs["norm_args"].weight
        kwargs["norm_args"] = NormArgs(weight[:-1], eps=1e-6)
    elif bad == "norm_weight_dtype":
        weight = kwargs["norm_args"].weight
        kwargs["norm_args"] = NormArgs(weight.float(), eps=1e-6)
    elif bad == "norm_weight_noncontiguous":
        weight = torch.randn((128 * 2,), dtype=torch.bfloat16, device="npu")[::2]
        kwargs["norm_args"] = NormArgs(weight, eps=1e-6)
    elif bad == "norm_weight_cpu":
        kwargs["norm_args"] = NormArgs(kwargs["norm_args"].weight.cpu(), eps=1e-6)
    elif bad == "positions_shape":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, positions=rope.positions[:-1])
    elif bad == "positions_dtype":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, positions=rope.positions.float())
    elif bad == "positions_noncontiguous":
        rope = kwargs["rope_args"]
        positions = torch.zeros(n * 2, dtype=torch.int32, device="npu")[::2]
        kwargs["rope_args"] = replace(rope, positions=positions)
    elif bad == "positions_cpu":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, positions=rope.positions.cpu())
    elif bad == "cos_sin_dtype":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(
            rope, cos_sin_cache=rope.cos_sin_cache.to(torch.float16)
        )
    elif bad == "cos_sin_width":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, cos_sin_cache=rope.cos_sin_cache[:, :32])
    elif bad == "cos_sin_noncontiguous":
        rope = kwargs["rope_args"]
        cos_sin = torch.randn((64, 64 * 2), dtype=torch.float32, device="npu")[:, ::2]
        kwargs["rope_args"] = replace(rope, cos_sin_cache=cos_sin)
    elif bad == "cos_sin_cpu":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, cos_sin_cache=rope.cos_sin_cache.cpu())
    elif bad == "rope_rotary_dim":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, rotary_dim=32, offset=96)
    elif bad == "rope_offset":
        rope = kwargs["rope_args"]
        kwargs["rope_args"] = replace(rope, rotary_dim=64, offset=32)
    elif bad == "cast_sf_format":
        kwargs["cast_args"] = CastArgs("e4m3", 32, round_sf=True, sf_format="bad")
    elif bad == "cast_bad_fmt":
        kwargs["cast_args"] = CastArgs("e5m2", 32, round_sf=True, sf_format="ue8m0")
    elif bad == "cast_head_dim":
        kwargs["cast_args"] = CastArgs("e4m3", 48, round_sf=True, sf_format="ue8m0")
    elif bad == "cast_ue8m0_unrounded":
        kwargs["cast_args"] = CastArgs("e4m3", 32, round_sf=False, sf_format="ue8m0")
    elif bad == "cast_e4m3_rounded":
        kwargs["cast_args"] = CastArgs("e4m3", 32, round_sf=True, sf_format="e4m3")
    elif bad == "cast_e2m1_combo":
        kwargs["cast_args"] = CastArgs("e2m1", 16, round_sf=True, sf_format="ue8m0")
    elif bad == "cast_e4m3_groups":
        kwargs["cast_args"] = CastArgs("e4m3", 16, round_sf=True, sf_format="fp32")
    elif bad == "cast_native_mx_ceil_fp4":
        kwargs["cast_args"] = CastArgs(
            "e2m1",
            32,
            round_sf=True,
            sf_format="ue8m0",
            native_mx_ceil=True,
        )
    elif bad == "cast_back_with_fp4":
        kwargs["cast_args"] = CastArgs(
            "e2m1", 16, round_sf=False, sf_format="e4m3", cast_back=True
        )
    elif bad == "cache_without_cast":
        kwargs["cast_args"] = None
    elif bad == "cache_dtype":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(
            out_args,
            kv_cache=out_args.kv_cache.view(torch.int8),
        )
    elif bad == "cache_3d":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(out_args, kv_cache=out_args.kv_cache[:, :, 0, :])
    elif bad == "cache_layout_mismatch":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(out_args, layout=V41_FP4_FORMAT)
    elif bad == "cache_out_stage_cast_back_fp4":
        fp4_layout = V41_FP4_FORMAT
        fp4_cache = torch.zeros(
            (4, 64, 1, fp4_layout.bytes_per_token),
            dtype=torch.uint8,
            device="npu",
        )
        kwargs["cast_args"] = CastArgs("e2m1", 16, round_sf=False, sf_format="e4m3")
        kwargs["out_args"] = KVCacheOutArgs(
            fp4_cache,
            kwargs["out_args"].slot_mapping,
            out=kwargs["out_args"].out,
            out_stage="cast_back",
            layout=fp4_layout,
        )
    elif bad == "slot_shape":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(out_args, slot_mapping=out_args.slot_mapping[:-1])
    elif bad == "slot_dtype":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(
            out_args, slot_mapping=out_args.slot_mapping.long()
        )
    elif bad == "slot_noncontiguous":
        out_args = kwargs["out_args"]
        slots = torch.zeros(n * 2, dtype=torch.int32, device="npu")[::2]
        kwargs["out_args"] = replace(out_args, slot_mapping=slots)
    elif bad == "slot_cpu":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(out_args, slot_mapping=out_args.slot_mapping.cpu())
    elif bad == "out_dtype":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(
            out_args,
            out=torch.zeros(
                (n, layout.num_elements),
                dtype=torch.float32,
                device="npu",
            ),
        )
    elif bad == "out_shape":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(
            out_args,
            out=torch.zeros(
                (n + 1, layout.num_elements),
                dtype=torch.bfloat16,
                device="npu",
            ),
        )
    elif bad == "out_noncontiguous":
        out_args = kwargs["out_args"]
        storage = torch.zeros(
            (n, layout.num_elements * 2),
            dtype=torch.bfloat16,
            device="npu",
        )
        kwargs["out_args"] = replace(out_args, out=storage[:, : layout.num_elements])
    elif bad == "out_stage_bad":
        out_args = kwargs["out_args"]
        kwargs["out_args"] = replace(out_args, out_stage="bad")
    elif bad == "out_args_bad_type":
        kwargs["out_args"] = "bad"
    else:
        raise AssertionError(bad)

    with pytest.raises(ValueError):
        fused_norm_rope_cast_store_kvcache(**kwargs, impl="tilelang")
