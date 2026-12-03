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
@pytest.mark.parametrize(
    "length_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
def test_alloc_extend_indices_small_page(page_size, batch, length_dtype):
    from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

    pre, seq, last, pages, _, out, max_extend = generate_data(
        page_size, batch, torch.int64
    )
    executor = check_accuracy(
        alloc_extend_indices,
        args=(pre.to(length_dtype), seq.to(length_dtype), last, pages, page_size),
        kwargs={"out_indices": out, "max_num_extend_tokens": max_extend},
        impl="triton_small_page",
        impl_ref="torch_native",
        mutable_kwargs=("out_indices",),
    )
    check_performance(
        executor,
        enable_perf=length_dtype == torch.int64 and (page_size, batch) in perf_shape,
    )


def _run_small_page_case(page_size, dtype, batch, extension, base, offsets):
    from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

    free_offset, last_offset = offsets
    prefix = [base + (0, 1, page_size // 2, page_size - 1)[i % 4] for i in range(batch)]
    growth = [extension if i % 3 != 1 else 0 for i in range(batch)]
    last = [
        page_size * (8000 + 8 * i) + (p - 1) % page_size if p else -1
        for i, p in enumerate(prefix)
    ]
    needed = sum(
        (p + g + page_size - 1) // page_size - (p + page_size - 1) // page_size
        for p, g in zip(prefix, growth)
    )
    pages = [20000 + 3 * i for i in range(needed)]
    pre = torch.tensor(prefix, dtype=dtype, device="npu")
    seq = torch.tensor(
        [p + g for p, g in zip(prefix, growth)], dtype=dtype, device="npu"
    )
    last_base = torch.tensor([0] * last_offset + last, dtype=torch.int64, device="npu")
    free_base = torch.tensor(
        [0] * free_offset + pages + [0], dtype=torch.int64, device="npu"
    )
    out = torch.full((sum(growth) + 64,), -99, dtype=torch.int64, device="npu")
    alloc_extend_indices(
        pre,
        seq,
        last_base[last_offset:],
        free_base[free_offset : free_offset + needed],
        page_size,
        out[32:-32],
        extension,
        impl="triton_small_page",
    )
    if get_skip_acc_check():
        return

    expected, cursor = [], 0
    for p, g, loc in zip(prefix, growth, last):
        old = min(g, (-p) % page_size)
        expected.extend(loc + j + 1 for j in range(old))
        remaining = g - old
        expected.extend(
            pages[cursor + j // page_size] * page_size + j % page_size
            for j in range(remaining)
        )
        cursor += (remaining + page_size - 1) // page_size
    assert cursor == needed
    assert out.cpu().tolist() == [-99] * 32 + expected + [-99] * 32, offsets


@pytest.mark.extra_checks
@pytest.mark.parametrize("page_size", [96, 128], ids=["page-96", "page-128"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize(
    "batch,extension,base",
    [
        pytest.param(1, 0, 256, id="zero-growth"),
        pytest.param(1, 4097, 0, id="empty-prefix-multiple-tiles"),
        pytest.param(1, 8193, 256, id="partial-prefix-multiple-tiles"),
        pytest.param(4, 1, 256, id="single-token"),
        pytest.param(5, 129, 256, id="page-crossing"),
        pytest.param(257, 4, 256, id="batch-over-256"),
        pytest.param(4, 128, None, id="large-absolute-length"),
    ],
)
def test_small_page_specialization(
    page_size, dtype, batch, extension, base, monkeypatch
):
    from sgl_kernel_npu.implementation.triton.mem_cache.alloc_extend_indices_small_page import (
        alloc_extend_kernel,
    )

    hashes = []
    launch = alloc_extend_kernel.run

    def record_launch(*args, **kwargs):
        compiled = launch(*args, **kwargs)
        hashes.append(compiled.hash)
        return compiled

    monkeypatch.setattr(alloc_extend_kernel, "run", record_launch)
    # Compare with a fixed launch within each pytest item, even under xdist.
    _run_small_page_case(page_size, dtype, 4, 1, 256, (0, 0))
    if base is None:
        base = 2**24 + (2**40 if dtype == torch.int64 else 0)
    for offsets in ((0, 0), (0, 1), (1, 0), (1, 1)):
        _run_small_page_case(page_size, dtype, batch, extension, base, offsets)
    assert len(hashes) == 5
    assert len(set(hashes)) == 1, hashes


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
