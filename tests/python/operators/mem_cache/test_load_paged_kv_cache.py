"""Gather compact physical-block ranges from the three DSV4.1 paged caches."""

import importlib

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.implementation.torch_native.mem_cache.store_kv_cache import (
    store_kv_cache_ref,
)
from sgl_kernel_npu.implementation.torch_native.utils.kv_quant_ref import (
    ref_cast_to_bf16,
)
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    FP4_INDEX_KV_FORMAT,
    PLATFORM,
    V41_FORMAT,
    V41_FP4_FORMAT,
)
from sgl_kernel_npu.operators.mem_cache import load_paged_kv_cache
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from sgl_kernel_npu.operators.utils.registry import UnsupportedGenerationError

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import skip_unless_tilelang_available
from tests.python.utils.performance import check_performance

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="This operator targets arch22 and arch35",
)

# (layout, block_size, total_k, segment_pattern); production load shapes.
perf_shape = [
    (V41_FORMAT, 64, 4096, "aligned"),
    (V41_FP4_FORMAT, 64, 4096, "aligned"),
    (FP4_INDEX_KV_FORMAT, 8, 4096, "aligned"),
]


def _make_guarded_cache(layout, num_blocks, block_size, source):
    """Allocate a padded cache with guard bytes and fill it via the reference."""
    alignment = 512 if layout.do_cast else 32
    page_bytes = block_size * layout.bytes_per_token
    page_stride = (page_bytes + alignment - 1) // alignment * alignment + 3 * alignment
    storage_offset = 2 * alignment
    backing = torch.full(
        (storage_offset + num_blocks * page_stride + 2 * alignment,),
        0xA5,
        dtype=torch.uint8,
        device="npu",
    )
    shape = (num_blocks, block_size, 1, layout.bytes_per_token)
    strides = (
        page_stride,
        layout.bytes_per_token,
        layout.bytes_per_token,
        1,
    )
    cache = backing.as_strided(shape, strides, storage_offset)
    generator = torch.Generator(device="cpu").manual_seed(2026 + block_size)
    random_bytes = torch.randint(
        0, 256, shape, generator=generator, dtype=torch.uint8, device="cpu"
    ).to("npu")
    cache.copy_(random_bytes)
    slots = torch.arange(num_blocks * block_size, dtype=torch.int32, device="npu")
    store_kv_cache_ref(source, cache, slots, layout=layout)
    return cache, backing


def _make_segments_cpu(num_blocks, block_size, total_k, pattern, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if pattern == "empty":
        return torch.empty((0, 4), dtype=torch.int32, device="cpu")
    if pattern == "partial":
        assert total_k == 12 and block_size >= 6 and num_blocks >= 3
        return torch.tensor(
            [[0, 2, 6, 1], [2, 0, 3, 7]],
            dtype=torch.int32,
            device="cpu",
        )
    if pattern == "merged":
        assert num_blocks >= 12 and total_k >= 4 * block_size + 1
        ranges = [
            (11, 0, block_size),
            (-1, 0, block_size),
            (3, 0, block_size),
            (7, 0, block_size),
            (4, block_size - 1, block_size),
        ]
        remaining = total_k - (4 * block_size + 1)
        while remaining:
            length = min(block_size, remaining)
            block = len(ranges) * 17 % num_blocks if len(ranges) % 11 else -1
            ranges.append((block, block_size - length, block_size))
            remaining -= length
        dst_offset = 0
        segments = []
        for src_block_id, src_begin, src_end in ranges:
            segments.append((src_block_id, src_begin, src_end, dst_offset))
            dst_offset += src_end - src_begin
        assert dst_offset == total_k
        # Unordered final segments exercise the non-sequential fallback.
        segments[-4:] = reversed(segments[-4:])
        return torch.tensor(segments, dtype=torch.int32, device="cpu")
    if pattern == "aligned":
        segments = []
        dst_offset = 0
        block_id = 0
        while dst_offset < total_k:
            length = min(block_size, total_k - dst_offset)
            src_block_id = -1 if (len(segments) + 1) % 7 == 0 else block_id % num_blocks
            segments.append((src_block_id, 0, length, dst_offset))
            dst_offset += length
            block_id += 3
        return torch.tensor(segments, dtype=torch.int32, device="cpu")
    if pattern == "short":
        ranges = []
        remaining = total_k
        while remaining:
            src_block_id = int(
                torch.randint(0, num_blocks, (), generator=generator, device="cpu")
            )
            if torch.rand((), generator=generator, device="cpu") < 0.1:
                src_block_id = -1
            length = min(
                remaining,
                (
                    block_size
                    if src_block_id == -1
                    else int(
                        torch.randint(
                            1, block_size + 1, (), generator=generator, device="cpu"
                        )
                    )
                ),
            )
            src_begin = int(
                torch.randint(
                    0,
                    block_size - length + 1,
                    (),
                    generator=generator,
                    device="cpu",
                )
            )
            ranges.append((src_block_id, src_begin, src_begin + length))
            remaining -= length
        segments = []
        dst_offset = 0
        for src_block_id, src_begin, src_end in ranges:
            segments.append((src_block_id, src_begin, src_end, dst_offset))
            dst_offset += src_end - src_begin
        assert dst_offset == total_k
        return torch.tensor(segments, dtype=torch.int32, device="cpu")
    raise AssertionError(pattern)


def _expected_rows(source_cpu, block_size, segments_cpu, total_k):
    expected = torch.zeros(
        (total_k, source_cpu.shape[1]), dtype=torch.bfloat16, device="cpu"
    )
    covered = torch.zeros(total_k, dtype=torch.bool, device="cpu")
    for src_block, begin, end, dst in segments_cpu.tolist():
        length = end - begin
        if length == 0:
            continue
        if src_block != -1:
            start = src_block * block_size + begin
            expected[dst : dst + length] = source_cpu[start : start + length]
        covered[dst : dst + length] = True
    return expected.to("npu"), covered.to("npu")


def make_load_case(layout, block_size, total_k, pattern, seed=0):
    if pattern == "merged":
        num_blocks = 32
    else:
        num_blocks = max(16, (total_k + block_size - 1) // block_size + 4)
    generator = torch.Generator(device="cpu").manual_seed(seed + 303)
    source_cpu = torch.randn(
        (num_blocks * block_size, layout.num_elements),
        generator=generator,
        dtype=torch.bfloat16,
        device="cpu",
    )
    cache, backing = _make_guarded_cache(
        layout, num_blocks, block_size, source_cpu.to("npu")
    )
    segments_cpu = _make_segments_cpu(
        num_blocks, block_size, total_k, pattern, seed + 404
    )
    return {
        "source_cpu": source_cpu,
        "kv_cache": cache,
        "backing": backing,
        "load_segments": segments_cpu.to("npu"),
        "segments_cpu": segments_cpu,
        "total_k": total_k,
    }


_CASES = [
    (V41_FORMAT, 64, 256, "short", False, 0),
    (V41_FORMAT, 64, 256, "short", True, 1),
    (V41_FORMAT, 64, 12, "partial", True, 2),
    (V41_FORMAT, 64, 0, "empty", False, 3),
    (V41_FORMAT, 7, 31, "short", False, 4),
    (V41_FORMAT, 64, 4096, "aligned", False, 5),
    (V41_FP4_FORMAT, 64, 256, "short", False, 6),
    (V41_FP4_FORMAT, 64, 256, "short", True, 7),
    (V41_FP4_FORMAT, 7, 31, "short", False, 8),
    (V41_FP4_FORMAT, 64, 4096, "aligned", True, 9),
    (FP4_INDEX_KV_FORMAT, 8, 256, "short", False, 10),
    (FP4_INDEX_KV_FORMAT, 8, 0, "empty", False, 11),
    (FP4_INDEX_KV_FORMAT, 8, 73, "merged", False, 12),
    (FP4_INDEX_KV_FORMAT, 8, 4096, "aligned", False, 13),
]


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "layout,block_size,total_k,pattern,use_out,seed",
    _CASES,
    ids=[
        f"{layout.note.split(',')[0].replace(' ', '-')}-b{block_size}-k{total_k}-{pattern}"
        for layout, block_size, total_k, pattern, _, _ in _CASES
    ],
)
def test_load_paged_kv_cache_accuracy(
    layout, block_size, total_k, pattern, use_out, seed
):
    inputs = make_load_case(layout, block_size, total_k, pattern, seed)
    cache = inputs["kv_cache"]
    backing = inputs["backing"]
    segments = inputs["load_segments"]
    backing_before = backing.clone()
    segments_before = segments.clone()

    kwargs = {
        "kv_cache": cache,
        "load_segments": segments,
        "total_k": total_k,
    }
    mutable_kwargs = ()
    out = None
    if use_out:
        assert layout.do_cast
        out = torch.full(
            (total_k, layout.num_elements),
            3.0,
            dtype=torch.bfloat16,
            device="npu",
        )
        kwargs["out"] = out
        mutable_kwargs = ("out",)

    executor = check_accuracy(
        load_paged_kv_cache,
        kwargs=kwargs,
        mutable_kwargs=mutable_kwargs,
    )
    result = executor()
    assert torch.equal(backing, backing_before)
    assert torch.equal(segments, segments_before)
    if out is not None:
        assert result.bf16_data.data_ptr() == out.data_ptr()

    expected, covered = _expected_rows(
        inputs["source_cpu"],
        block_size,
        inputs["segments_cpu"],
        total_k,
    )
    if layout.do_cast:
        loaded = result.bf16_data
        assert loaded.shape == (total_k, layout.num_elements)
        if total_k:
            tolerance = 0.5 if layout.quantized_dtype == "e2m1" else 0.25
            torch.testing.assert_close(
                loaded[covered],
                expected[covered],
                atol=tolerance,
                rtol=tolerance,
            )
            if pattern == "partial":
                assert torch.equal(
                    loaded[~covered],
                    torch.full_like(loaded[~covered], 3.0),
                )
    else:
        assert result.quantized_data.shape == (
            total_k,
            layout.quantized_bytes,
        )
        assert result.sf_data.shape == (
            total_k,
            layout.sf_bytes // PLATFORM.fp8_sf_type.itemsize,
        )
        if total_k:
            loaded = ref_cast_to_bf16(result, layout)
            torch.testing.assert_close(
                loaded[covered],
                expected[covered],
                atol=0.5,
                rtol=0.5,
            )

    check_performance(
        executor,
        enable_perf=(layout, block_size, total_k, pattern) in perf_shape
        and not use_out,
    )


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(V41_FORMAT, id="v41"),
        pytest.param(V41_FP4_FORMAT, id="v41-fp4"),
        pytest.param(FP4_INDEX_KV_FORMAT, id="fp4-index"),
    ],
)
def test_load_paged_kv_cache_explicit_sf_format(layout):
    block_size = 8 if not layout.do_cast else 64
    inputs = make_load_case(layout, block_size, 17, "short", seed=20)
    check_accuracy(
        load_paged_kv_cache,
        kwargs={
            "kv_cache": inputs["kv_cache"],
            "load_segments": inputs["load_segments"],
            "total_k": 17,
            "layout": layout,
            "sf_format": layout.sf_format,
        },
    )


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(V41_FORMAT, id="v41"),
        pytest.param(V41_FP4_FORMAT, id="v41-fp4"),
    ],
)
def test_load_paged_kv_cache_empty_segments_preserves_out(layout):
    block_size = 64
    total_k = 5
    inputs = make_load_case(layout, block_size, 32, "short", seed=21)
    out = torch.full(
        (total_k, layout.num_elements),
        1.75,
        dtype=torch.bfloat16,
        device="npu",
    )
    segments = torch.empty((0, 4), dtype=torch.int32, device="npu")
    executor = check_accuracy(
        load_paged_kv_cache,
        kwargs={
            "kv_cache": inputs["kv_cache"],
            "load_segments": segments,
            "total_k": total_k,
            "out": out,
        },
        mutable_kwargs=("out",),
    )
    result = executor()
    assert result.bf16_data.data_ptr() == out.data_ptr()
    assert torch.equal(out, torch.full_like(out, 1.75))


@skip_unless_tilelang_available()
def test_load_paged_kv_cache_empty_segments_index_layout():
    inputs = make_load_case(FP4_INDEX_KV_FORMAT, 8, 32, "short", seed=22)
    segments = torch.empty((0, 4), dtype=torch.int32, device="npu")
    result_tl = load_paged_kv_cache(
        inputs["kv_cache"],
        segments,
        5,
        impl="tilelang",
    )
    result_ref = load_paged_kv_cache(
        inputs["kv_cache"],
        segments,
        5,
        impl="torch_native",
    )
    assert result_tl.quantized_data.shape == (5, FP4_INDEX_KV_FORMAT.quantized_bytes)
    assert result_tl.sf_data.shape == (
        5,
        FP4_INDEX_KV_FORMAT.sf_bytes // PLATFORM.fp8_sf_type.itemsize,
    )
    assert result_tl.bf16_data is None
    assert result_ref.quantized_data.shape == result_tl.quantized_data.shape
    assert result_ref.sf_data.shape == result_tl.sf_data.shape
    assert result_ref.bf16_data is None


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "layout,block_size,total_k",
    [
        pytest.param(V41_FORMAT, 64, 128, id="v41"),
        pytest.param(FP4_INDEX_KV_FORMAT, 8, 128, id="fp4-index"),
    ],
)
def test_load_paged_kv_cache_graph_replay(layout, block_size, total_k):
    inputs = make_load_case(layout, block_size, total_k, "short", seed=23)
    cache = inputs["kv_cache"]
    segments = inputs["load_segments"]
    out = None
    if layout.do_cast:
        out = torch.empty(
            (total_k, layout.num_elements),
            dtype=torch.bfloat16,
            device="npu",
        )
    kwargs = {"layout": layout, "impl": "tilelang"}
    if out is not None:
        kwargs["out"] = out
    for _ in range(3):
        load_paged_kv_cache(cache, segments, total_k, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = load_paged_kv_cache(cache, segments, total_k, **kwargs)
    if out is not None:
        captured_tensor = out
    else:
        captured_tensor = captured.quantized_data

    for step in range(2):
        generator = torch.Generator(device="cpu").manual_seed(900 + step)
        source = torch.randn(
            (cache.shape[0] * block_size, layout.num_elements),
            generator=generator,
            dtype=torch.bfloat16,
            device="cpu",
        ).to("npu")
        slots = torch.arange(
            cache.shape[0] * block_size, dtype=torch.int32, device="npu"
        )
        store_kv_cache_ref(source, cache, slots, layout=layout)
        graph.replay()
        torch.npu.synchronize()
        reference = load_paged_kv_cache(
            cache,
            segments,
            total_k,
            out=out.clone() if out is not None else None,
            layout=layout,
            impl="torch_native",
        )
        if layout.do_cast:
            assert captured_tensor.data_ptr() == out.data_ptr()
            assert_accuracy(captured_tensor, reference.bf16_data)
        else:
            assert_accuracy(captured_tensor, reference.quantized_data)
            assert_accuracy(captured.sf_data, reference.sf_data)


def test_load_paged_kv_cache_tilelang_unsupported_on_arch22():
    if get_hardware().generation is not Generation.ARCH22:
        pytest.skip("arch22-only unsupported-generation check")
    inputs = make_load_case(V41_FORMAT, 64, 16, "short", seed=30)
    with pytest.raises(UnsupportedGenerationError):
        load_paged_kv_cache(
            inputs["kv_cache"],
            inputs["load_segments"],
            16,
            impl="tilelang",
        )


@skip_unless_tilelang_available()
def test_load_paged_kv_cache_disable_tilelang_env_fallback(monkeypatch):
    load_op = importlib.import_module(
        "sgl_kernel_npu.operators.mem_cache.load_paged_kv_cache"
    )
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

    inputs = make_load_case(V41_FORMAT, 64, 32, "short", seed=31)
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert not tilelang_available()

    original = load_op._torch_native_impl
    calls = []

    def spy(*a, **kw):
        calls.append(True)
        return original(*a, **kw)

    with monkeypatch.context() as context:
        context.setattr(load_op, "_torch_native_impl", spy)
        context.setattr(
            load_op,
            "_get_tilelang_mod",
            lambda: (_ for _ in ()).throw(
                AssertionError("auto must not call TileLang when disabled")
            ),
        )
        result_auto = load_paged_kv_cache(
            inputs["kv_cache"],
            inputs["load_segments"],
            32,
            impl="auto",
        )
    assert calls
    result_ref = load_paged_kv_cache(
        inputs["kv_cache"],
        inputs["load_segments"],
        32,
        impl="torch_native",
    )
    assert_accuracy(result_auto, result_ref)

    check_accuracy(
        load_paged_kv_cache,
        kwargs={
            "kv_cache": inputs["kv_cache"],
            "load_segments": inputs["load_segments"],
            "total_k": 32,
        },
        impl="tilelang",
        impl_ref="torch_native",
    )


@skip_unless_tilelang_available()
@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "bad",
    [
        "total_k_negative",
        "segments_dtype",
        "segments_3d",
        "segments_columns",
        "segments_noncontiguous",
        "segments_cpu",
        "layout_mismatch",
        "sf_format_mismatch",
        "cache_dtype",
        "cache_3d",
        "cache_wrong_width",
        "cache_unaligned_block_stride",
        "out_for_index_layout",
        "out_dtype",
        "out_shape",
        "out_noncontiguous",
        "out_cpu",
    ],
)
def test_load_paged_kv_cache_rejects_invalid_metadata(bad):
    inputs = make_load_case(V41_FORMAT, 64, 32, "short", seed=40)
    total_k = 32
    kwargs = {
        "kv_cache": inputs["kv_cache"],
        "load_segments": inputs["load_segments"],
        "total_k": total_k,
    }
    if bad == "total_k_negative":
        kwargs["total_k"] = -1
    elif bad == "segments_dtype":
        kwargs["load_segments"] = kwargs["load_segments"].long()
    elif bad == "segments_3d":
        kwargs["load_segments"] = kwargs["load_segments"].unsqueeze(-1)
    elif bad == "segments_columns":
        kwargs["load_segments"] = kwargs["load_segments"][:, :3].contiguous()
    elif bad == "segments_noncontiguous":
        kwargs["load_segments"] = torch.empty(
            (kwargs["load_segments"].shape[0], 8),
            dtype=torch.int32,
            device="npu",
        )[:, ::2]
    elif bad == "segments_cpu":
        kwargs["load_segments"] = kwargs["load_segments"].cpu()
    elif bad == "layout_mismatch":
        kwargs["layout"] = V41_FP4_FORMAT
    elif bad == "sf_format_mismatch":
        kwargs["sf_format"] = "e4m3"
    elif bad == "cache_dtype":
        kwargs["kv_cache"] = kwargs["kv_cache"].view(torch.int8)
    elif bad == "cache_3d":
        kwargs["kv_cache"] = kwargs["kv_cache"][:, :, 0]
    elif bad == "cache_wrong_width":
        kwargs["kv_cache"] = kwargs["kv_cache"][..., :500].contiguous()
    elif bad == "cache_unaligned_block_stride":
        cache = kwargs["kv_cache"]
        block_stride = cache.shape[1] * V41_FORMAT.bytes_per_token + 8
        backing = torch.zeros(
            (cache.shape[0] * block_stride,), dtype=torch.uint8, device=cache.device
        )
        kwargs["kv_cache"] = backing.as_strided(
            cache.shape,
            (block_stride, V41_FORMAT.bytes_per_token, V41_FORMAT.bytes_per_token, 1),
        )
    elif bad == "out_for_index_layout":
        index_inputs = make_load_case(FP4_INDEX_KV_FORMAT, 8, total_k, "short", seed=41)
        kwargs["kv_cache"] = index_inputs["kv_cache"]
        kwargs["load_segments"] = index_inputs["load_segments"]
        kwargs["out"] = torch.empty(
            (total_k, FP4_INDEX_KV_FORMAT.num_elements),
            dtype=torch.bfloat16,
            device="npu",
        )
    elif bad == "out_dtype":
        kwargs["out"] = torch.empty((total_k, 512), dtype=torch.float16, device="npu")
    elif bad == "out_shape":
        kwargs["out"] = torch.empty((total_k, 256), dtype=torch.bfloat16, device="npu")
    elif bad == "out_noncontiguous":
        kwargs["out"] = torch.empty(
            (total_k, 1024), dtype=torch.bfloat16, device="npu"
        )[:, :512]
    elif bad == "out_cpu":
        kwargs["out"] = torch.empty((total_k, 512), dtype=torch.bfloat16, device="cpu")
    else:
        raise AssertionError(bad)

    with pytest.raises(ValueError):
        load_paged_kv_cache(**kwargs, impl="tilelang")
