"""Bit-exact MLA relocation, including overlapping ND/NZ cache slots."""

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.mem_cache import move_mla_kv_cache

from tests.python.operators.mem_cache.mem_cache_utils import check_move

perf_shape = [(27, 128, 512, 64, 12)]


@pytest.mark.parametrize("impl", ["auto", "torch_native"])
@pytest.mark.parametrize(
    "case,use_nz,page_size,expected",
    [
        pytest.param("packed", False, 2, "page_size", id="nd-page-size"),
        pytest.param("packed", True, 2, "page_size", id="nz-page-size"),
        pytest.param("width", True, 4, "widths divisible by 16", id="nz-width"),
        pytest.param("stride", True, 4, "contiguous storage", id="nz-stride"),
    ],
)
def test_rejects_unsupported_cache_layout(impl, case, use_nz, page_size, expected):
    cache = torch.zeros((1, 4, 4, 1, 32), device="npu", dtype=torch.bfloat16)
    if case == "width":
        cache = cache[..., :24].contiguous()
    elif case == "stride":
        cache = cache[:, ::2]

    other = torch.zeros((*cache.shape[:-1], 16), device="npu", dtype=torch.bfloat16)
    source = torch.tensor([0], device="npu", dtype=torch.int32)
    target = torch.tensor([1], device="npu", dtype=torch.int32)
    with pytest.raises(ValueError, match=expected):
        move_mla_kv_cache(other, cache, target, source, page_size, use_nz, impl=impl)


def pack(logical, use_nz, page):
    layers, slots, dim = logical.shape
    if use_nz:
        return (
            logical.reshape(layers, -1, page, dim // 16, 16)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .reshape(layers, -1, page, 1, dim)
        )
    return logical.reshape(layers, -1, page, 1, dim)


@pytest.mark.parametrize("use_nz", [False, True], ids=["layout-ND", "layout-NZ"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "count",
    [
        pytest.param(0, id="empty"),
        pytest.param(12, id="deepseek-serving-d12"),
        *[
            pytest.param(n, id=f"cycle-{n}-slots", marks=pytest.mark.extra_checks)
            for n in (1, 3, 4, 5, 17, 64, 129)
        ],
    ],
)
def test_move_mla_overlapping_snapshots(use_nz, dtype, count):
    # DeepSeek-V2-Lite uses 27 layers and 512/64 latent/RoPE widths.
    layers, slots, page = 27, 512, 128
    generator = torch.Generator().manual_seed(42 + count)
    logical = [
        torch.randint(
            -32768, 32768, (layers, slots, dim), generator=generator, device="cpu"
        ).short()
        for dim in (512, 64)
    ]
    targets = torch.randperm(slots, generator=generator, device="cpu")[:count]
    sources = targets.roll(1)
    if count > 3:
        sources[0] = sources[1]  # repeated sources are legal
    buffers = [pack(x, use_nz, page).npu().view(dtype) for x in logical]
    expected = [x.clone() for x in logical]
    for x in expected:
        x.index_copy_(1, targets, x.index_select(1, sources))
    # Strided int32 indices avoid relying on a .long() or .contiguous() launch.
    src_loc = torch.zeros(count * 2, dtype=torch.int32, device="npu")
    dst_loc = torch.zeros_like(src_loc)
    src_loc[::2] = sources.to(torch.int32).npu()
    dst_loc[::2] = targets.to(torch.int32).npu()
    check_move(
        move_mla_kv_cache,
        buffers,
        (dst_loc[::2], src_loc[::2]),
        (page, use_nz),
        [pack(value, use_nz, page) for value in expected],
        perf=(layers, page, 512, 64, count) in perf_shape and dtype == torch.bfloat16,
    )


@pytest.mark.parametrize("use_nz", [False, True], ids=["layout-ND", "layout-NZ"])
def test_move_mla_cross_page_cycle(use_nz):
    layers, slots, page = 2, 512, 128
    logical = [
        (
            torch.arange(layers * slots * dim, device="cpu").reshape(layers, slots, dim)
            % 997
        ).short()
        for dim in (512, 64)
    ]
    source = torch.tensor([127, 128, 130], device="cpu")
    target = torch.tensor([128, 130, 127], device="cpu")
    buffers = [pack(x, use_nz, page).npu().view(torch.float16) for x in logical]
    for x in logical:
        x.index_copy_(1, target, x.index_select(1, source))
    check_move(
        move_mla_kv_cache,
        buffers,
        (target.npu(), source.npu()),
        (page, use_nz),
        [pack(value, use_nz, page) for value in logical],
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "large_slots", [False, True], ids=["int32-slots", "int64-slots"]
)
def test_nz_indices_preserve_large_physical_rows(large_slots):
    # Exercise physical-row overflow without allocating a full KV pool near
    # the int32 slot limit, which is too large for a public-interface test.
    from sgl_kernel_npu.implementation.triton.mem_cache.move_mla_kv_cache import (
        _mla_move_indices_kernel,
    )

    locations = [2**31 - 129, 2**31 - 128, 2**31 - 1]
    if large_slots:
        locations = [value + 512 for value in locations]
    source = torch.tensor(locations, dtype=torch.int64, device="npu")
    target = source.roll(1)
    outputs = [
        torch.empty(n, dtype=torch.int64, device="npu") for n in (96, 96, 12, 12)
    ]
    _mla_move_indices_kernel[(1,)](
        source,
        target,
        *outputs,
        3,
        SRC_STRIDE=1,
        TGT_STRIDE=1,
        K_TILES=32,
        R_TILES=4,
        PAGE=128,
        PAGE_SHIFT=7,
        LARGE_SLOTS=large_slots,
        BLOCK=256,
    )
    for actual, slots, tiles in zip(
        outputs, [locations, locations[-1:] + locations[:-1]] * 2, [32, 32, 4, 4]
    ):
        expected = []
        for location in slots:
            page, slot = divmod(location, 128)
            expected.extend(
                page * tiles * 128 + tile * 128 + slot for tile in range(tiles)
            )
        torch.testing.assert_close(
            actual.cpu(), torch.tensor(expected, device="cpu"), rtol=0, atol=0
        )
