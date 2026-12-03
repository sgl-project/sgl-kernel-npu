"""Numerical and graph replay checks for copy rows metadata."""

import pytest
import torch

pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.mem_cache import copy_rows_metadata

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    make_executor,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance


@pytest.fixture(autouse=True)
def cpu_reference_device():
    with torch.device("cpu"):
        yield


def capture(fn):
    warm = torch.npu.Stream()
    warm.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warm):
        for _ in range(3):
            fn()
    torch.npu.current_stream().wait_stream(warm)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fn()
    return graph, outputs


@pytest.mark.parametrize(
    "size",
    [0, 31, 32, 33, 64, 65],
    ids=[
        "empty",
        "before-tile",
        "one-tile",
        "after-tile",
        "two-tiles",
        "after-two-tiles",
    ],
)
def test_split_descriptors_replay(size):
    sources = [
        torch.empty((32, 1, width), device="npu", dtype=torch.bfloat16)
        for width in (512, 64)
    ]
    destinations = [torch.empty_like(tensor) for tensor in sources]
    source_rows = torch.arange(size, device="npu", dtype=torch.int32) % 32
    destination_rows = source_rows.flip(0).long()
    valid = torch.arange(size, device="npu") % 3 != 0

    inputs = sources, destinations, source_rows, destination_rows, valid
    candidate = make_executor(copy_rows_metadata, inputs)
    result = candidate()
    compare_reference = not get_skip_acc_check()
    if compare_reference:
        require_distinct_impls(copy_rows_metadata, candidate.impl, candidate.impl_ref)
        reference = make_executor(copy_rows_metadata, inputs, impl=candidate.impl_ref)
        assert_accuracy(result, reference())
        candidate.accuracy_checked = True
    if not size:
        return
    check_performance(candidate, enable_perf=size == 64)

    graph, outputs = capture(make_executor(copy_rows_metadata, inputs, impl="triton"))
    source_rows.add_(1).remainder_(32)
    destination_rows.add_(3).remainder_(32)
    valid.logical_not_()
    graph.replay()
    torch.npu.synchronize()
    if compare_reference:
        assert_accuracy(outputs, reference())
