import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

# Qwen3.8-Flash-Next PLE: 4 HC streams of 2560 channels, four verify steps.
perf_shape = [(1, 10240), (2, 10240), (32, 10240)]


def generate_data(shape, cache_dtype, index_dtype):
    rows, channels = shape
    source = torch.randn(rows, channels, 13, dtype=torch.bfloat16)
    valid = torch.arange(rows * 4).remainder(3) != 0
    # The extra slots and fifth step must retain their original values.
    cache = torch.full((rows + 2, 5, channels, 9), 7, dtype=cache_dtype)
    destinations = None
    if index_dtype is not None:
        destinations = torch.arange(rows, 0, -1, dtype=index_dtype)
    return source, valid, cache, 4, destinations


@pytest.mark.parametrize(
    "shape,cache_dtype,index_dtype",
    [
        pytest.param(shape, torch.bfloat16, None, id=f"verify-bs{shape[0]}-direct-bf16")
        for shape in perf_shape
    ]
    + [
        pytest.param(shape, torch.float32, torch.int64, id=f"verify-bs{shape[0]}")
        for shape in perf_shape
        if shape[0] in (1, 32)
    ]
    + [
        pytest.param((1, 128), torch.bfloat16, None, id="one-channel-tile"),
        pytest.param((5, 256), torch.float32, torch.int32, id="mapped-int32"),
        pytest.param((5, 256), torch.bfloat16, None, id="direct-bf16"),
        pytest.param((0, 128), torch.float32, None, id="empty-batch"),
    ],
)
def test_store_verify_windows(shape, cache_dtype, index_dtype):
    from sgl_kernel_npu.operators.mamba import store_verify_windows

    args = generate_data(shape, cache_dtype, index_dtype)
    executor = make_executor(store_verify_windows, args=args)
    if get_skip_acc_check():
        require_test_impl(store_verify_windows, executor.impl)
    else:
        require_distinct_impls(store_verify_windows, executor.impl, executor.impl_ref)
        source, valid, cache, width, destinations = args
        # The operator returns None. Compare independent caches, including padding.
        expected = cache.clone()
        store_verify_windows(
            source, valid, expected, width, destinations, impl=executor.impl_ref
        )
        assert executor() is None
        assert torch.equal(cache, expected)
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("channels,width", [(127, 4), (128, 3)])
def test_unsupported_verify_layout(channels, width):
    from sgl_kernel_npu.operators.mamba.store_verify_windows import (
        can_use_store_verify_windows,
        store_verify_windows,
    )

    args = (
        torch.zeros(1, channels, 9 + width, dtype=torch.bfloat16),
        torch.ones(width, dtype=torch.bool),
        torch.zeros(1, 4, channels, 9),
        width,
        None,
    )
    assert not can_use_store_verify_windows(*args)
    require_test_impl(store_verify_windows, "triton")
    with pytest.raises(ValueError, match="Expected source"):
        store_verify_windows(*args, impl="triton")


@pytest.mark.extra_checks
@pytest.mark.parametrize("shape", [(4, 2), (2, 2, 2)])
def test_verify_mask_shape(shape):
    from sgl_kernel_npu.operators.mamba.store_verify_windows import (
        can_use_store_verify_windows,
        store_verify_windows,
    )

    source, valid, cache, width, dst = generate_data((2, 128), torch.float32, None)
    args = (source, valid.view(shape), cache, width, dst)
    assert not can_use_store_verify_windows(*args)
    for impl in ("triton", "torch_native"):
        require_test_impl(store_verify_windows, impl)
        with pytest.raises(ValueError, match="valid"):
            store_verify_windows(*args, impl=impl)


def _accuracy_impls(operator):
    impl, impl_ref = get_test_impls()
    if get_skip_acc_check():
        require_test_impl(operator, impl)
        pytest.skip("Accuracy checks disabled")
    require_distinct_impls(operator, impl, impl_ref)
    return impl, impl_ref


@pytest.mark.extra_checks
@pytest.mark.parametrize("layout", ["padded", "transposed"])
def test_verify_cache_views(layout):
    from sgl_kernel_npu.operators.mamba import store_verify_windows

    impl, impl_ref = _accuracy_impls(store_verify_windows)

    def view(base):
        return base[:, :4] if layout == "padded" else base.transpose(0, 1)

    source, valid, cache, width, dst = generate_data((2, 128), torch.float32, None)
    valid = valid.view(2, width)
    expected = cache.clone()
    store_verify_windows(source, valid, view(expected), width, dst, impl=impl_ref)
    store_verify_windows(source, valid, view(cache), width, dst, impl=impl)
    # Compare the backing tensors so a write into padding also fails the test.
    assert torch.equal(cache, expected)


@pytest.mark.extra_checks
def test_verify_cache_strides():
    from sgl_kernel_npu.operators.mamba.store_verify_windows import (
        can_use_store_verify_windows,
    )

    source, valid, cache, width, _ = generate_data((2, 128), torch.float32, None)

    def supported(view):
        return can_use_store_verify_windows(source, valid, view, width, None)

    assert supported(cache)
    assert supported(cache[:, :4])  # Padding between slots.
    assert supported(cache.transpose(0, 1))
    assert not supported(cache[:1].expand_as(cache))
    assert not supported(cache[:, :1].expand_as(cache))

    slot, step, *inner = cache.stride()
    assert not supported(cache.as_strided(cache.shape, (slot - 1, step, *inner)))
    assert not supported(cache.as_strided(cache.shape, (slot, step - 1, *inner)))


@pytest.mark.parametrize(
    "slots,skip_zero,zero_valid",
    [
        pytest.param([3, 0, 2, 0, 0], True, False, id="pp-mixed"),
        pytest.param([0, 0, 0], True, False, id="pp-all-padding"),
        pytest.param([3, 0, 2], True, True, id="skip-zero-valid"),
        pytest.param([1, 0, 2], False, False, id="explicit-zero"),
        pytest.param(None, True, False, id="direct-zero"),
    ],
)
def test_verify_reserved_slot_zero(slots, skip_zero, zero_valid):
    from sgl_kernel_npu.operators.mamba import store_verify_windows

    impl, impl_ref = _accuracy_impls(store_verify_windows)
    rows = len(slots) if slots is not None else 3
    source, valid, cache, width, _ = generate_data((rows, 256), torch.float32, None)
    destinations = None if slots is None else torch.tensor(slots, dtype=torch.int32)
    # A nonzero sentinel distinguishes skipped stores from repeated zero writes.
    expected = cache.clone()
    for row, slot in enumerate(range(rows) if slots is None else slots):
        if skip_zero and slots is not None and slot == 0:
            valid[row * width : (row + 1) * width] = zero_valid
            continue
        for step in range(width):
            expected[slot, step] = torch.where(
                valid[row * width + step], source[row, :, step + 1 : step + 10], 0
            )

    kwargs = {"skip_slot_zero": True} if skip_zero else {}
    for backend in (impl_ref, impl):
        actual = cache.clone()
        store_verify_windows(
            source, valid, actual, width, destinations, impl=backend, **kwargs
        )
        assert torch.equal(actual, expected), backend
