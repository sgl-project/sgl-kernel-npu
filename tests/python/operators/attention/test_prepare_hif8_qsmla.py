"""GLM fixed-width decode and NEXTN inputs, including padded graph slots."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.attention import prepare_hif8_qsmla

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(16, 1, "full", 2051), (16, 4, "full", 2051)]


def generate_data(batch, width, padding, count):
    rows = batch * width
    live = {"full": batch, "tail": batch - 1, "empty": 0}[padding]
    indices = torch.arange(2051, dtype=torch.int32).repeat(rows, 1, 1)
    indices[:, :, count:] = -1
    if count == 2049:
        # Count valid entries even when the draft carry has an interior hole.
        indices[:, :, 5] = -1
    ends = torch.arange(1, batch + 1, dtype=torch.int64).clamp(max=live) * width
    return dict(
        indices=indices,
        query_ends=ends,
        cu_q=torch.full((batch + 1,), -42, dtype=torch.int32),
        used_q=torch.full((batch,), -42, dtype=torch.int32),
        lengths=torch.full((rows, 1), -42, dtype=torch.int32),
        empty_rows=torch.empty((rows, 1, 1), dtype=torch.bool),
    )


@pytest.mark.parametrize("batch", [1, 8, 16], ids=lambda b: f"bs{b}")
@pytest.mark.parametrize("width", [1, 4], ids=["decode", "nextn"])
@pytest.mark.parametrize("padding", ["full", "tail", "empty"])
@pytest.mark.parametrize(
    "count", [0, 1, 2047, 2048, 2049, 2050, 2051], ids=lambda n: f"valid{n}"
)
def test_prepare_hif8_qsmla(batch, width, padding, count):
    shape = batch, width, padding, count
    executor = check_accuracy(
        prepare_hif8_qsmla,
        kwargs=generate_data(*shape),
        mutable_kwargs=("cu_q", "used_q", "lengths", "empty_rows"),
    )
    check_performance(executor, enable_perf=shape in perf_shape)
