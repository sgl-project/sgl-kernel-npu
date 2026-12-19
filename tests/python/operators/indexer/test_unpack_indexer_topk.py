"""Independent distinct-key checks for ties, reordered slots and graph replay."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 1024), (128, 1024)]


def generate_data(shape):
    rows, width = shape
    selected = torch.randint(-2, 32770, (rows, 1, width), dtype=torch.int32)
    scores = (
        torch.arange(width, dtype=torch.float32).expand(rows, 1, width).contiguous()
    )
    logical = (16383 - torch.arange(2048, dtype=torch.int32)).repeat(rows, 1)
    used = 2 * torch.randint(0, 16385, (rows,), dtype=torch.int32)
    return selected, scores, logical, used


@pytest.mark.parametrize("shape", perf_shape + [(0, 1024), (1, 1024), (51, 1024)])
def test_unpack_indexer_topk(shape):
    from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

    executor = check_accuracy(unpack_indexer_topk, args=generate_data(shape))
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize("impl", ["torch_native", "triton"])
@pytest.mark.parametrize("odd_only", [True, False])
def test_unsorted_boundary_ties(impl, odd_only):
    from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

    boundary = [1023, 1025] if odd_only else [1022, 1024]
    slots = boundary + list(range(1022))
    selected = torch.tensor(slots, dtype=torch.int32).view(1, 1, -1)
    scores = torch.tensor(
        [max(0, 511 - slot // 2) for slot in slots], dtype=torch.float32
    )
    result = unpack_indexer_topk(
        selected,
        scores.view_as(selected),
        torch.arange(2048, dtype=torch.int32).view(1, -1),
        torch.tensor([1026], dtype=torch.int32),
        impl=impl,
    )
    assert result.shape == (1, 512)
    assert result[0, :511].tolist() == list(range(511))
    assert result[0, -1].item() in (511, 512)


@pytest.mark.parametrize("impl", ["torch_native", "triton"])
def test_short_rows_and_missing_twins(impl):
    from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

    selected = torch.full((3, 1, 1024), -1, dtype=torch.int32)
    selected[:, 0, :9] = torch.tensor(
        [18, 0, 17, 16, 1, 3, 32767, 3, 32768], dtype=torch.int32
    )
    scores = torch.arange(1024, dtype=torch.float32).repeat(3, 1, 1)
    logical = torch.arange(2048, dtype=torch.int32).repeat(3, 1) + 10
    result = unpack_indexer_topk(
        selected,
        scores,
        logical,
        torch.tensor([0, 18, 32768], dtype=torch.int32),
        impl=impl,
    )
    assert result[0].tolist() == [-1] * 512
    assert result[1].tolist() == [81, 80, 88] + [-1] * 509
    assert result[2].tolist() == [81, 16463, 80, 88, 89] + [-1] * 507


def test_invalid_unpack_layouts():
    from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

    selected, scores, logical, used = generate_data((2, 1024))
    with pytest.raises(TypeError, match="scores"):
        unpack_indexer_topk(selected, scores.bfloat16(), logical, used)
    with pytest.raises(ValueError, match="selected"):
        unpack_indexer_topk(selected[:, :, :-1], scores, logical, used)
    with pytest.raises(ValueError, match="logical"):
        unpack_indexer_topk(selected, scores, logical[:, ::2], used)
    with pytest.raises(ValueError, match="used"):
        unpack_indexer_topk(selected, scores, logical, used[:1])


@pytest.mark.extra_checks
def test_unpack_indexer_topk_replay():
    from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

    selected, scores, logical, used = generate_data((9, 1024))
    for warmup in range(3):
        unpack_indexer_topk(selected, scores, logical, used)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = unpack_indexer_topk(selected, scores, logical, used)
    for size in (0, 2, 1024, 1026, 32768):
        used.fill_(size)
        scores.neg_()
        selected.random_(-2, max(size, 2) + 5)
        logical.sub_(1)
        graph.replay()
        torch.npu.synchronize()
        expected = unpack_indexer_topk(
            selected, scores, logical, used, impl="torch_native"
        )
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
