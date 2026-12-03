from importlib import import_module
from unittest.mock import patch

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


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "hint,backend",
    [
        (None, "triton"),
        (0, "triton_small_page"),
        (199, "triton_small_page"),
        (200, "triton"),
    ],
)
def test_alloc_extend_indices_auto_dispatch(hint, backend):
    module = import_module("sgl_kernel_npu.operators.mem_cache.alloc_extend_indices")
    page_size = 128
    num_pages = 199 if hint is None else hint
    pre = torch.tensor([page_size - 1], dtype=torch.int64)
    seq = torch.tensor([(num_pages + 1) * page_size], dtype=torch.int64)
    free = torch.arange(1, num_pages + 1, dtype=torch.int64)
    out = torch.full((num_pages * page_size + 1,), -1, dtype=torch.int32)

    name = f"_{backend}_impl"
    with patch.object(module, name, wraps=getattr(module, name)) as selected:
        executor = check_accuracy(
            module.alloc_extend_indices,
            args=(pre, seq, pre - 1, free, page_size),
            kwargs={
                "out_indices": out,
                "max_num_extend_tokens": out.numel(),
                "num_new_pages": hint,
            },
            impl="auto",
            impl_ref="torch_native",
            mutable_kwargs=("out_indices",),
        )
        if get_skip_acc_check():
            executor()
        selected.assert_called_once()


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
    "page_size,batch,dtype",
    [(16, 4, torch.int64), (96, 4, torch.int64), (128, 17, torch.int64)],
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
    "page_size,batch",
    [pytest.param(96, 4, id="page-96"), pytest.param(128, 17, id="serving-page-128")],
)
def test_alloc_extend_indices_small_page(page_size, batch):
    from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

    pre, seq, last, pages, _, out, max_extend = generate_data(
        page_size, batch, torch.int64
    )
    executor = check_accuracy(
        alloc_extend_indices,
        args=(pre, seq, last, pages, page_size),
        kwargs={"out_indices": out, "max_num_extend_tokens": max_extend},
        impl="triton_small_page",
        impl_ref="torch_native",
        mutable_kwargs=("out_indices",),
    )
    check_performance(executor, enable_perf=(page_size, batch) in perf_shape)
