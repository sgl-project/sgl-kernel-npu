"""Quantized BF16 KV-row stores into the three DSV4.1 paged cache layouts."""

import importlib

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    FP4_INDEX_KV_FORMAT,
    V41_FORMAT,
    V41_FP4_FORMAT,
    alloc_kv_cache,
)
from sgl_kernel_npu.operators.mem_cache import store_kv_cache
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from sgl_kernel_npu.operators.utils.registry import UnsupportedGenerationError

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_test_impls,
    skip_unless_tilelang_available,
)
from tests.python.utils.performance import check_performance

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="This operator targets arch22 and arch35",
)

# (layout, block_size, n, scenario); production decode/prefill token volumes.
perf_shape = [
    (V41_FORMAT, 64, 4096, "paged"),
    (V41_FP4_FORMAT, 64, 4096, "paged"),
    (FP4_INDEX_KV_FORMAT, 8, 4096, "paged"),
]


def _slots_for_scenario(block_size, n, scenario, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if scenario == "empty":
        return torch.empty(0, dtype=torch.int32, device="cpu"), 2
    if scenario == "decode":
        assert n == 1
        return torch.tensor([block_size + 3], dtype=torch.int32, device="cpu"), 3
    if scenario == "contiguous":
        num_blocks = (n + block_size - 1) // block_size + 2
        return torch.arange(n, dtype=torch.int32, device="cpu"), num_blocks
    if scenario == "paged":
        blocks_needed = (n + block_size - 1) // block_size
        num_blocks = blocks_needed + 2
        pages = torch.randperm(num_blocks, generator=generator, device="cpu")[
            :blocks_needed
        ]
        positions = torch.arange(n, dtype=torch.int64, device="cpu")
        slots = (
            pages[positions // block_size] * block_size + positions % block_size
        ).to(torch.int32)
        return slots, num_blocks
    if scenario == "padded":
        real = max(2, n * 3 // 4)
        num_blocks = max(3, (n + block_size - 1) // block_size + 2)
        total_slots = num_blocks * block_size
        chosen = torch.cat(
            (
                torch.tensor([0], dtype=torch.int32, device="cpu"),
                (
                    torch.randperm(total_slots - 1, generator=generator, device="cpu")[
                        : real - 1
                    ]
                    + 1
                ).to(torch.int32),
            )
        )
        chosen = chosen[torch.randperm(real, generator=generator, device="cpu")]
        slots = torch.full((n,), -1, dtype=torch.int32, device="cpu")
        rows = torch.randperm(n, generator=generator, device="cpu")[:real]
        slots[rows] = chosen
        return slots, num_blocks
    raise AssertionError(scenario)


def _swa_case(block_size, n, cp, seed):
    if n == 0:
        lengths = [0, 0]
    else:
        assert n >= 18
        lengths = [0, 1, 17, 0, n - 18, 0]
    boundaries = torch.tensor([0, *lengths], dtype=torch.int32, device="cpu").cumsum(
        0, dtype=torch.int32
    )
    slots = torch.full((n,), -1, dtype=torch.int32, device="cpu")
    begin = 0
    for seq, length in enumerate(lengths):
        keep = min(length, block_size)
        for pos in range(length - keep, length):
            row = begin + pos
            slots[row] = (seq + 1) * block_size + (pos + 37 * (seq + 1)) % block_size
        begin += length
    num_blocks = len(lengths) + 2
    if not cp:
        return slots, num_blocks, boundaries, None, n
    physical_rows = n * 2 + 3
    row_mapping = (
        torch.arange(n, dtype=torch.int32, device="cpu") * 2 + 1
    ).contiguous()
    return slots, num_blocks, boundaries, row_mapping, physical_rows


def make_store_case(layout, block_size, n, scenario, kv_ndim, seed=0):
    if scenario in ("swa_tail", "swa_cp", "swa_empty"):
        cp = scenario == "swa_cp"
        slots, num_blocks, boundaries, row_mapping, kv_rows = _swa_case(
            block_size, n, cp, seed
        )
        swa_cu, swa_map = boundaries.to("npu"), (
            row_mapping.to("npu") if row_mapping is not None else None
        )
    else:
        slots, num_blocks = _slots_for_scenario(block_size, n, scenario, seed)
        kv_rows = n
        swa_cu = swa_map = None

    generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    logical_shape = (n, 1, layout.num_elements)
    logical = torch.randn(
        logical_shape, generator=generator, dtype=torch.bfloat16, device="cpu"
    )
    if scenario == "swa_cp":
        physical = torch.full(
            (kv_rows, 1, layout.num_elements),
            float("nan"),
            dtype=torch.bfloat16,
            device="npu",
        )
        physical[swa_map.long()] = logical.to("npu")
        kv = physical
    else:
        physical = torch.empty(
            (kv_rows, 1, layout.num_elements), dtype=torch.bfloat16, device="npu"
        )
        physical.copy_(logical.to("npu"))
        kv = physical
    if kv_ndim == 2:
        kv = kv[:, 0]
    cache = alloc_kv_cache(layout, num_blocks, block_size, device="npu")
    cache.fill_(0xA5)
    return {
        "kv": kv,
        "kv_cache": cache,
        "slot_mapping": slots.to("npu"),
        "swa_cu_seqlens": swa_cu,
        "swa_row_mapping": swa_map,
    }


_CASES = [
    (V41_FORMAT, 64, 1, "decode", 2, 0),
    (V41_FORMAT, 133, 233, "swa_tail", 2, 1),
    (V41_FORMAT, 133, 233, "swa_cp", 2, 2),
    (V41_FORMAT, 133, 0, "swa_empty", 2, 3),
    (V41_FORMAT, 133, 300, "contiguous", 3, 4),
    (V41_FORMAT, 64, 256, "paged", 3, 5),
    (V41_FORMAT, 64, 64, "padded", 2, 6),
    (V41_FORMAT, 64, 4096, "paged", 2, 7),
    (V41_FP4_FORMAT, 64, 1, "decode", 3, 8),
    (V41_FP4_FORMAT, 64, 300, "contiguous", 3, 9),
    (V41_FP4_FORMAT, 64, 256, "paged", 2, 10),
    (V41_FP4_FORMAT, 64, 64, "padded", 3, 11),
    (V41_FP4_FORMAT, 64, 4096, "paged", 2, 12),
    (FP4_INDEX_KV_FORMAT, 8, 1, "decode", 2, 13),
    (FP4_INDEX_KV_FORMAT, 8, 37, "contiguous", 2, 14),
    (FP4_INDEX_KV_FORMAT, 8, 256, "paged", 3, 15),
    (FP4_INDEX_KV_FORMAT, 8, 64, "padded", 2, 16),
    (FP4_INDEX_KV_FORMAT, 8, 4096, "paged", 2, 17),
]


@pytest.mark.parametrize(
    "layout,block_size,n,scenario,kv_ndim,seed",
    _CASES,
    ids=[
        f"{layout.note.split(',')[0].replace(' ', '-')}-b{block_size}-n{n}-{scenario}"
        for layout, block_size, n, scenario, _, _ in _CASES
    ],
)
def test_store_kv_cache_accuracy(layout, block_size, n, scenario, kv_ndim, seed):
    inputs = make_store_case(layout, block_size, n, scenario, kv_ndim, seed)
    kv = inputs["kv"]
    cache = inputs["kv_cache"]
    slots = inputs["slot_mapping"]
    swa_cu = inputs["swa_cu_seqlens"]
    swa_map = inputs["swa_row_mapping"]
    kv_before = kv.clone()
    slots_before = slots.clone()
    cu_before = swa_cu.clone() if swa_cu is not None else None
    map_before = swa_map.clone() if swa_map is not None else None
    cache_pointer = cache.data_ptr()

    kwargs = dict(inputs)
    if kwargs["swa_cu_seqlens"] is None:
        kwargs.pop("swa_cu_seqlens")
    if kwargs["swa_row_mapping"] is None:
        kwargs.pop("swa_row_mapping")
    executor = check_accuracy(
        store_kv_cache,
        kwargs=kwargs,
        mutable_kwargs=("kv_cache",),
    )
    assert cache.data_ptr() == cache_pointer
    assert torch.equal(kv.view(torch.int16), kv_before.view(torch.int16))
    assert torch.equal(slots, slots_before)
    if swa_cu is not None:
        assert torch.equal(swa_cu, cu_before)
    if swa_map is not None:
        assert torch.equal(swa_map, map_before)
    check_performance(
        executor,
        enable_perf=(layout, block_size, n, scenario) in perf_shape,
    )


@pytest.mark.parametrize(
    "layout,block_size",
    [
        pytest.param(V41_FORMAT, 64, id="v41"),
        pytest.param(V41_FP4_FORMAT, 64, id="v41-fp4"),
        pytest.param(FP4_INDEX_KV_FORMAT, 8, id="fp4-index"),
    ],
)
def test_store_kv_cache_explicit_layout(layout, block_size):
    inputs = make_store_case(layout, block_size, 17, "padded", 2, seed=30)
    kwargs = dict(inputs)
    kwargs.pop("swa_cu_seqlens")
    kwargs.pop("swa_row_mapping")
    kwargs["layout"] = layout
    check_accuracy(
        store_kv_cache,
        kwargs=kwargs,
        mutable_kwargs=("kv_cache",),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "layout,block_size",
    [
        pytest.param(V41_FORMAT, 7, id="v41"),
        pytest.param(V41_FP4_FORMAT, 7, id="v41-fp4"),
        pytest.param(FP4_INDEX_KV_FORMAT, 5, id="fp4-index"),
    ],
)
def test_store_kv_cache_preserves_guard_bytes(layout, block_size):
    n = 31
    slots_cpu, num_blocks = _slots_for_scenario(block_size, n, "padded", 40)
    alignment = 512 if layout.do_cast else 32
    page_bytes = block_size * layout.bytes_per_token
    page_stride = (page_bytes + alignment - 1) // alignment * alignment + 3 * alignment
    storage_offset = 2 * alignment
    shape = (num_blocks, block_size, 1, layout.bytes_per_token)
    strides = (
        page_stride,
        layout.bytes_per_token,
        layout.bytes_per_token,
        1,
    )
    backing = torch.full(
        (storage_offset + num_blocks * page_stride + 2 * alignment,),
        0xA5,
        dtype=torch.uint8,
        device="npu",
    )
    cache = backing.as_strided(shape, strides, storage_offset)
    cache.copy_(
        torch.randint(
            0,
            256,
            shape,
            dtype=torch.uint8,
            device="npu",
        )
    )
    ref_backing = backing.clone()
    ref_cache = ref_backing.as_strided(shape, strides, storage_offset)
    generator = torch.Generator(device="cpu").manual_seed(41)
    kv = torch.randn(
        (n, layout.num_elements),
        generator=generator,
        dtype=torch.bfloat16,
        device="cpu",
    ).to("npu")
    slots = slots_cpu.to("npu")
    impl, _ = get_test_impls()
    store_kv_cache(kv, cache, slots, impl=impl)
    store_kv_cache(kv, ref_cache, slots, impl="torch_native")
    assert torch.equal(backing, ref_backing)


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "layout,block_size,scenario",
    [
        pytest.param(V41_FORMAT, 64, "paged", id="v41"),
        pytest.param(V41_FP4_FORMAT, 64, "padded", id="v41-fp4"),
        pytest.param(FP4_INDEX_KV_FORMAT, 8, "paged", id="fp4-index"),
        pytest.param(V41_FORMAT, 133, "swa_cp", id="v41-swa-cp"),
    ],
)
def test_store_kv_cache_tilelang_explicit(layout, block_size, scenario):
    inputs = make_store_case(layout, block_size, 37, scenario, 2, seed=50)
    kwargs = dict(inputs)
    if kwargs["swa_cu_seqlens"] is None:
        kwargs.pop("swa_cu_seqlens")
    if kwargs["swa_row_mapping"] is None:
        kwargs.pop("swa_row_mapping")
    check_accuracy(
        store_kv_cache,
        kwargs=kwargs,
        impl="tilelang",
        impl_ref="torch_native",
        mutable_kwargs=("kv_cache",),
    )


def test_store_kv_cache_tilelang_unsupported_on_arch22():
    if get_hardware().generation is not Generation.ARCH22:
        pytest.skip("arch22-only unsupported-generation check")
    inputs = make_store_case(V41_FORMAT, 64, 8, "padded", 2, seed=60)
    kwargs = dict(inputs)
    kwargs.pop("swa_cu_seqlens")
    kwargs.pop("swa_row_mapping")
    with pytest.raises(UnsupportedGenerationError):
        store_kv_cache(**kwargs, impl="tilelang")


@skip_unless_tilelang_available()
def test_store_kv_cache_disable_tilelang_env_fallback(monkeypatch):
    store_op = importlib.import_module(
        "sgl_kernel_npu.operators.mem_cache.store_kv_cache"
    )
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

    inputs = make_store_case(V41_FORMAT, 64, 19, "padded", 2, seed=70)
    kwargs = dict(inputs)
    kwargs.pop("swa_cu_seqlens")
    kwargs.pop("swa_row_mapping")
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert not tilelang_available()

    original = store_op._torch_native_impl
    calls = []

    def spy(*a, **kw):
        calls.append(True)
        return original(*a, **kw)

    with monkeypatch.context() as context:
        context.setattr(store_op, "_torch_native_impl", spy)
        context.setattr(
            store_op,
            "_get_tilelang_mod",
            lambda: (_ for _ in ()).throw(
                AssertionError("auto must not call TileLang when disabled")
            ),
        )
        executor = check_accuracy(
            store_kv_cache,
            kwargs=kwargs,
            impl="auto",
            impl_ref="torch_native",
            mutable_kwargs=("kv_cache",),
        )
        if not executor.accuracy_checked:
            executor()
    assert calls

    check_accuracy(
        store_kv_cache,
        kwargs=kwargs,
        impl="tilelang",
        impl_ref="torch_native",
        mutable_kwargs=("kv_cache",),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["torch_native", "tilelang"])
@pytest.mark.parametrize(
    "bad",
    [
        "slot_2d",
        "slot_dtype",
        "slot_noncontiguous",
        "slot_cpu",
        "kv_dtype",
        "kv_wrong_rows",
        "kv_wrong_elements",
        "kv_noncontiguous",
        "cache_dtype",
        "cache_3d",
        "cache_wrong_width",
        "cache_noncontiguous_rows",
        "layout_mismatch",
        "mapping_without_cu",
        "mapping_dtype",
        "mapping_shape",
        "cu_dtype",
        "cu_2d",
        "cu_short",
    ],
)
def test_store_kv_cache_rejects_invalid_metadata(bad, impl):
    if impl == "tilelang":
        from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

        if not tilelang_available():
            pytest.skip("TileLang is unavailable")
    inputs = make_store_case(V41_FORMAT, 64, 9, "padded", 2, seed=80)
    kwargs = {
        "kv": inputs["kv"],
        "kv_cache": inputs["kv_cache"],
        "slot_mapping": inputs["slot_mapping"],
    }
    if bad == "slot_2d":
        kwargs["slot_mapping"] = kwargs["slot_mapping"].unsqueeze(0)
    elif bad == "slot_dtype":
        kwargs["slot_mapping"] = kwargs["slot_mapping"].long()
    elif bad == "slot_noncontiguous":
        kwargs["slot_mapping"] = torch.empty(18, dtype=torch.int32, device="npu")[::2]
    elif bad == "slot_cpu":
        kwargs["slot_mapping"] = kwargs["slot_mapping"].cpu()
    elif bad == "kv_dtype":
        kwargs["kv"] = kwargs["kv"].float()
    elif bad == "kv_wrong_rows":
        kwargs["kv"] = kwargs["kv"][:-1]
    elif bad == "kv_wrong_elements":
        kwargs["kv"] = kwargs["kv"][:, :511].contiguous()
    elif bad == "kv_noncontiguous":
        storage = torch.randn((9, 1024), dtype=torch.bfloat16, device="npu")
        kwargs["kv"] = storage[:, :512]
    elif bad == "cache_dtype":
        kwargs["kv_cache"] = kwargs["kv_cache"].view(torch.int8)
    elif bad == "cache_3d":
        kwargs["kv_cache"] = kwargs["kv_cache"][:, :, 0]
    elif bad == "cache_wrong_width":
        kwargs["kv_cache"] = kwargs["kv_cache"][..., :500].contiguous()
    elif bad == "cache_noncontiguous_rows":
        cache = kwargs["kv_cache"]
        token_stride = V41_FORMAT.bytes_per_token * 2
        backing = torch.zeros(
            (cache.shape[0] * cache.shape[1] * token_stride,),
            dtype=torch.uint8,
            device=cache.device,
        )
        kwargs["kv_cache"] = backing.as_strided(
            cache.shape,
            (
                cache.shape[1] * token_stride,
                token_stride,
                token_stride,
                1,
            ),
        )
    elif bad == "layout_mismatch":
        kwargs["layout"] = V41_FP4_FORMAT
    elif bad == "mapping_without_cu":
        kwargs["swa_row_mapping"] = torch.zeros(9, dtype=torch.int32, device="npu")
    elif bad == "mapping_dtype":
        kwargs["swa_cu_seqlens"] = torch.tensor([0, 9], dtype=torch.int32, device="npu")
        kwargs["swa_row_mapping"] = torch.zeros(9, dtype=torch.int64, device="npu")
    elif bad == "mapping_shape":
        kwargs["swa_cu_seqlens"] = torch.tensor([0, 9], dtype=torch.int32, device="npu")
        kwargs["swa_row_mapping"] = torch.zeros(8, dtype=torch.int32, device="npu")
    elif bad == "cu_dtype":
        kwargs["swa_cu_seqlens"] = torch.tensor([0, 9], dtype=torch.int64, device="npu")
    elif bad == "cu_2d":
        kwargs["swa_cu_seqlens"] = torch.tensor(
            [[0, 9]], dtype=torch.int32, device="npu"
        )
    elif bad == "cu_short":
        kwargs["swa_cu_seqlens"] = torch.tensor([0], dtype=torch.int32, device="npu")
    else:
        raise AssertionError(bad)

    with pytest.raises(ValueError):
        store_kv_cache(**kwargs, impl=impl)


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["torch_native", "tilelang"])
def test_store_kv_cache_validates_swa_metadata_when_empty(impl):
    if impl == "tilelang":
        from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

        if not tilelang_available():
            pytest.skip("TileLang is unavailable")
    inputs = make_store_case(V41_FORMAT, 64, 0, "swa_empty", 2, seed=81)
    kwargs = dict(inputs)
    kwargs["swa_cu_seqlens"] = torch.tensor([0], dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        store_kv_cache(**kwargs, impl=impl)
