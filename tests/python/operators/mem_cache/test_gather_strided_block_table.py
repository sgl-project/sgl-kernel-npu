"""Accuracy, edge-case, and performance tests for gather_strided_block_table."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance

perf_shape = [
    (64, 131072, 16, 32, 656, 2048, 64),
]


def generate_data(shape, idx_dtype):
    (
        max_reqs,
        req_stride,
        bs,
        total_out_rows,
        max_seq_pages,
        out_cols,
        page_size,
    ) = shape
    generator = torch.Generator(device="cpu").manual_seed(42)
    req_to_token_cpu = torch.randint(
        0,
        max_reqs * req_stride,
        (max_reqs, req_stride),
        dtype=torch.int32,
        generator=generator,
        device="cpu",
    )
    if bs > 0:
        idx_cpu = torch.randint(
            0,
            max_reqs,
            (max(total_out_rows, bs),),
            dtype=idx_dtype,
            generator=generator,
            device="cpu",
        )
        if bs >= 3:
            # Exercise negative and out-of-range request pool indices alongside valid rows.
            idx_cpu[bs - 1] = -1
            idx_cpu[0] = max_reqs
    else:
        idx_cpu = torch.zeros((max(total_out_rows, 1),), dtype=idx_dtype, device="cpu")

    # Pre-fill output with non-zero sentinel values to verify both column-tail and row-tail zeroing.
    out_cpu = torch.full(
        (total_out_rows, out_cols), -77, dtype=torch.int32, device="cpu"
    )
    return dict(
        req_to_token=req_to_token_cpu.to("npu"),
        req_pool_indices=idx_cpu.to("npu"),
        out_block_tables=out_cpu.to("npu"),
        bs=bs,
        max_seq_pages=max_seq_pages,
        page_size=page_size,
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(
            (64, 131072, 16, 32, 656, 2048, 64),
            id="long-context-42k-graph-replay-p64",
        ),
        pytest.param(
            (32, 32768, 8, 16, 515, 1024, 16),
            id="multi-tile-515-pages-p16",
        ),
        pytest.param(
            (8, 1024, 1, 1, 1, 1, 8),
            id="edge-single-row-single-page-p8",
        ),
        pytest.param(
            (8, 2048, 0, 4, 16, 32, 64),
            id="edge-zero-active-batch-padded-rows",
        ),
        pytest.param(
            (8, 4096, 3, 5, 40, 24, 64),
            id="edge-max-pages-exceeds-out-cols",
        ),
    ],
)
@pytest.mark.parametrize(
    "idx_dtype", [torch.int32, torch.int64], ids=["idx-i32", "idx-i64"]
)
def test_gather_strided_block_table(shape, idx_dtype):
    from sgl_kernel_npu.operators.mem_cache import gather_strided_block_table

    impl, _ = get_test_impls()
    require_test_impl(gather_strided_block_table, impl)

    kwargs = generate_data(shape, idx_dtype)
    executor = check_accuracy(
        gather_strided_block_table,
        kwargs=kwargs,
        mutable_kwargs=("out_block_tables",),
    )
    if executor.accuracy_checked:
        assert executor().data_ptr() == kwargs["out_block_tables"].data_ptr()
    check_performance(
        executor,
        enable_perf=(shape in perf_shape and idx_dtype == torch.int32),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "page_size,req_stride,bs,out_rows,message",
    [
        (12, 256, 2, 4, "page_size must be a power of two"),
        (64, 250, 2, 4, "multiple of 8"),
        (64, 256, 5, 4, "must not exceed out_block_tables"),
    ],
    ids=["non-pow2-page-size", "unaligned-req-stride", "bs-exceeds-out-rows"],
)
def test_gather_strided_block_table_rejects_invalid_inputs(
    page_size, req_stride, bs, out_rows, message
):
    from sgl_kernel_npu.operators.mem_cache import gather_strided_block_table

    impl, _ = get_test_impls()
    require_test_impl(gather_strided_block_table, impl)

    req_to_token = torch.zeros((8, req_stride), dtype=torch.int32)
    req_pool_indices = torch.zeros((max(bs, out_rows),), dtype=torch.int32)
    out_block_tables = torch.zeros((out_rows, 4), dtype=torch.int32)
    with pytest.raises(RuntimeError, match=message):
        gather_strided_block_table(
            req_to_token,
            req_pool_indices,
            out_block_tables,
            bs=bs,
            max_seq_pages=2,
            page_size=page_size,
            impl=impl,
        )
