import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(576, 2048), (656, 2048)]
exact = {dtype: AccuracyStandard(0, 0) for dtype in ("torch.float16", "torch.int8")}


def generate_data(shape, dtype=torch.float16):
    width, mappings = shape
    if mappings == 2048:
        shape = (1, mappings, 1, width)
        if dtype == torch.int8:
            src = torch.randint(-128, 128, shape, dtype=dtype)
        else:
            src = torch.randn(shape, dtype=dtype)
        dst = torch.full_like(src, -1)
        dst_index = torch.arange(mappings, dtype=torch.int64)
        return src, dst, dst_index.flip(0), dst_index, dst_index % 2 == 0, 2, 2
    src = torch.arange(8 * width, dtype=torch.int32).to(dtype).reshape(2, 2, 2, width)
    dst = torch.full((2, 2, width), -1, dtype=dtype)
    src_index = torch.tensor([0, 3, 5, 7], dtype=torch.int64)
    dst_index = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    valid_mask = torch.tensor([True, False, True, True])
    return src, dst, src_index, dst_index, valid_mask, 3, 2


@pytest.mark.parametrize(
    "shape,raw_mode,dtype",
    [
        pytest.param((32, 4), None, torch.float16, id="aligned-rows"),
        pytest.param((15, 4), None, torch.float16, id="unaligned-rows"),
        pytest.param((656, 4), "src", torch.int8, id="packed-c8-raw-source"),
        pytest.param((656, 4), "dst", torch.int8, id="packed-c8-raw-destination"),
        pytest.param((32, 4), "src", torch.float16, id="raw-source"),
        pytest.param((32, 4), "dst", torch.float16, id="raw-destination"),
        pytest.param((32, 4), "both", torch.float16, id="raw-both"),
        pytest.param(perf_shape[0], None, torch.float16, id="deepseek-v3-2-mla-row"),
        pytest.param(perf_shape[1], None, torch.int8, id="packed-c8-npu-copy"),
    ],
)
def test_unidex_copy(shape, raw_mode, dtype):
    from sgl_kernel_npu.operators.mem_cache import unidex_copy_inplace

    impl, impl_ref = get_test_impls()
    require_test_impl(unidex_copy_inplace, impl)
    if raw_mode and impl not in ("auto", "ascendc"):
        pytest.skip("Raw addresses require AscendC")
    src, dst, *mapping = generate_data(shape, dtype)
    kwargs = {"block_dim": 24 if shape in perf_shape else 8}
    if raw_mode in ("src", "both"):
        kwargs["src_ptr"] = src.data_ptr()
    if raw_mode in ("dst", "both"):
        kwargs["dst_ptr"] = dst.data_ptr()
    executor = make_executor(
        unidex_copy_inplace, args=(src, dst, *mapping), kwargs=kwargs
    )
    if not get_skip_acc_check():
        require_distinct_impls(unidex_copy_inplace, impl, impl_ref)
        expected = dst.clone()
        unidex_copy_inplace(
            src, expected, *mapping, block_dim=kwargs["block_dim"], impl=impl_ref
        )
        assert executor() is dst
        assert_accuracy(dst, expected, exact)
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize("direction", ["h2d", "d2h"])
@pytest.mark.parametrize(
    "width,dtype",
    [
        pytest.param(32, torch.float16, id="aligned"),
        pytest.param(656, torch.int8, id="packed-c8"),
    ],
)
def test_unidex_copy_registered_shm(direction, width, dtype):
    from sgl_kernel_npu.operators.mem_cache import (
        create_shm_tensor,
        free_shm,
        unidex_copy_inplace,
    )

    impl, impl_ref = get_test_impls()
    require_test_impl(unidex_copy_inplace, impl)
    if impl not in ("auto", "ascendc"):
        pytest.skip("Registered host memory requires AscendC")
    check_acc = not get_skip_acc_check()
    if check_acc:
        require_distinct_impls(unidex_copy_inplace, impl, impl_ref)
    device_id = torch.npu.current_device()
    source_cpu = torch.arange(4 * width, dtype=torch.int32, device="cpu")
    source_cpu = source_cpu.to(dtype).reshape(4, width)
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation is Generation.ARCH35:
        from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
            register_acl_host_memory,
            uninitialize_host_memory,
        )

        host_tensor = torch.empty_like(source_cpu)
        address = register_acl_host_memory(host_tensor).device_ptr
        release = uninitialize_host_memory
    else:
        host_tensor, _, address = create_shm_tensor(
            source_cpu.shape, source_cpu.dtype, device_id
        )

        def release():
            free_shm(device_id)

    try:
        if direction == "h2d":
            host_tensor.copy_(source_cpu)
            src, dst = host_tensor, torch.full((4, width), -1, dtype=dtype)
            pointers = {"src_ptr": address}
        else:
            host_tensor.fill_(-1)
            src, dst = source_cpu.to("npu"), host_tensor
            pointers = {"dst_ptr": address}
        src_index = torch.tensor([3, 1, 0], dtype=torch.int64)
        dst_index = torch.tensor([0, 2, 3], dtype=torch.int64)
        mask = torch.tensor([True, False, True])
        result = unidex_copy_inplace(
            src, dst, src_index, dst_index, mask, 1, 1, impl=impl, **pointers
        )
        torch.npu.synchronize()
        assert result is dst
        if check_acc:
            expected = torch.full_like(source_cpu, -1)
            unidex_copy_inplace(
                source_cpu,
                expected,
                src_index.cpu(),
                dst_index.cpu(),
                mask.cpu(),
                1,
                1,
                impl=impl_ref,
            )
            assert_accuracy(dst.cpu(), expected, exact)
    finally:
        torch.npu.synchronize()
        release()


@pytest.mark.extra_checks
def test_unidex_copy_empty_mapping():
    from sgl_kernel_npu.operators.mem_cache import unidex_copy_inplace

    impl, _ = get_test_impls()
    require_test_impl(unidex_copy_inplace, impl)
    src, dst, index, _, mask, src_dims, dst_dims = generate_data((32, 4))
    before = dst.clone()
    result = unidex_copy_inplace(
        src, dst, index[:0], index[:0], mask[:0], src_dims, dst_dims, impl=impl
    )
    assert result is dst
    assert_accuracy(dst, before, exact)


@pytest.mark.extra_checks
def test_unidex_copy_rejects_wrong_index_dtype():
    from sgl_kernel_npu.operators.mem_cache import unidex_copy_inplace

    impl, _ = get_test_impls()
    require_test_impl(unidex_copy_inplace, impl)
    src, dst, src_index, dst_index, mask, src_dims, dst_dims = generate_data((32, 4))
    with pytest.raises(RuntimeError, match="src_index must be int64"):
        unidex_copy_inplace(
            src, dst, src_index.int(), dst_index, mask, src_dims, dst_dims, impl=impl
        )
