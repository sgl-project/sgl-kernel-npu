import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance

# Paged allocation is model-independent; include empty extensions and page boundaries.
perf_shape = [(128, 17)]


def generate_data(page_size, batch, dtype):
    prefix = ([0, 1, page_size - 1, page_size] * batch)[:batch]
    extend = ([0, 1, page_size + 1, 2 * page_size] * batch)[:batch]
    pre = torch.tensor(prefix, dtype=dtype)
    seq = pre + torch.tensor(extend, dtype=dtype)
    last = torch.tensor([p - 1 for p in prefix], dtype=dtype)
    pages = torch.arange(100, 100 + batch * 4, dtype=dtype)
    out = torch.full((sum(extend),), -1, dtype=dtype)
    return pre, seq, last, pages, page_size, out, max(extend)


@pytest.mark.parametrize(
    "page_size,batch,dtype", [(16, 4, torch.int64), (128, 17, torch.int64)]
)
def test_alloc_extend_indices(page_size, batch, dtype):
    from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

    args = generate_data(page_size, batch, dtype)
    impl, impl_ref = get_test_impls()
    executor = make_executor(alloc_extend_indices, args=args)
    if not get_skip_acc_check():
        require_distinct_impls(alloc_extend_indices, impl, impl_ref)
        reference = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in args)
        assert alloc_extend_indices(*reference, impl=impl_ref) is None
        assert executor() is None
        assert_accuracy(args[5], reference[5])
        assert_accuracy(args[:4], reference[:4])
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=(page_size, batch) in perf_shape)


@pytest.mark.parametrize(
    "num_pages,batch,page_size",
    [
        (200, 2, 128),
        pytest.param(201, 33, 96, id="arch22-page96", marks=pytest.mark.extra_checks),
    ],
)
def test_alloc_extend_indices_large_extend(num_pages, batch, page_size):
    from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

    if page_size == 96 and not torch.npu.get_device_name().startswith("Ascend910_93"):
        pytest.skip("96-slot pages are covered on the 910_93 series")
    # The first request consumes one new page. The last consumes the rest.
    pre = torch.full((batch,), page_size - 1, dtype=torch.int64)
    seq = pre + 1
    seq[0] += page_size
    pre[-1] = 0
    seq[-1] = (num_pages - 1) * page_size - 1
    last = torch.arange(batch, dtype=torch.int64) * page_size + page_size - 2
    last[-1] = -1
    free = torch.arange(1024 + num_pages, 1024, -1, dtype=torch.int64)
    out = torch.empty(num_pages * page_size + batch - 2, dtype=torch.int32)
    executor = check_accuracy(
        alloc_extend_indices,
        args=(pre, seq, last, free, page_size),
        kwargs={
            "out_indices": out,
            "max_num_extend_tokens": out.numel(),
        },
        mutable_kwargs=("out_indices",),
    )
    check_performance(executor, enable_perf=batch == 2)
