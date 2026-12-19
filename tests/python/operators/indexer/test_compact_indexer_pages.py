"""Check page order, causal visibility and lengths in duplicated key units."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance

perf_shape = [(8, 1, 1024), (128, 16, 2048)]


def generate_data(shape, bounded):
    rows, requests, pages = shape
    blocks = torch.randint(-20, 8 * pages + 7, (rows, 1, 2048), dtype=torch.int32)
    offsets = torch.arange(requests + 1, dtype=torch.int32) * rows // requests
    lengths = torch.arange(requests, dtype=torch.int32) + pages * 64 - requests
    table = torch.randint(-3, pages + 1, (requests, pages + 3), dtype=torch.int32)
    counts = torch.randint(0, 2049, (rows, 1), dtype=torch.int32) if bounded else None
    return (blocks, offsets, lengths, table[:, 1 : pages + 1], pages), dict(
        candidate_lengths=counts
    )


@pytest.mark.parametrize("shape", perf_shape + [(0, 1, 1), (5, 4, 1), (65, 64, 113)])
@pytest.mark.parametrize("bounded", [False, True])
def test_compact_indexer_pages(shape, bounded):
    from sgl_kernel_npu.operators.indexer import compact_indexer_pages

    args, kwargs = generate_data(shape, bounded)
    executor = check_accuracy(compact_indexer_pages, args=args, kwargs=kwargs)
    check_performance(executor, enable_perf=shape in perf_shape and not bounded)


def test_compaction_dispatch():
    from sgl_kernel_npu.operators.indexer import compact_indexer_pages
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
    from sgl_kernel_npu.operators.utils.registry import (
        UnsupportedGenerationError,
        get_impl,
    )

    reference = get_impl(compact_indexer_pages, "torch_native")
    if get_hardware().generation == Generation.ARCH22:
        assert get_impl(compact_indexer_pages, "auto") is get_impl(
            compact_indexer_pages, "triton"
        )
        assert get_impl(compact_indexer_pages, "auto") is not reference
    else:
        for impl in ("auto", "triton"):
            with pytest.raises(UnsupportedGenerationError):
                get_impl(compact_indexer_pages, impl)


@pytest.mark.parametrize("impl", ["torch_native", "triton"])
def test_partial_duplicate_and_padding(impl):
    from sgl_kernel_npu.operators.indexer import compact_indexer_pages

    require_test_impl(compact_indexer_pages, impl)
    blocks = torch.full((4, 1, 2048), -1, dtype=torch.int32)
    blocks[:, 0, :10] = torch.tensor(
        [9, 8, 8, -1, 1, 0, 7, 14, 100, 9], dtype=torch.int32
    )
    table = torch.tensor([[-1, -1], [2, 0], [3, -1], [2, 1]], dtype=torch.int32)
    logical, physical, used, launch = compact_indexer_pages(
        blocks,
        torch.tensor([0, 0, 2, 3, 3], dtype=torch.int32),
        torch.tensor([0, 75, 7, 12], dtype=torch.int32),
        table,
        4,
        candidate_lengths=torch.tensor([[6], [10], [10], [10]], dtype=torch.int32),
        impl=impl,
    )
    assert used.tolist() == [52, 70, 14, 0]
    assert launch.tolist() == [52, 70, 14, 1]
    assert logical[:, :5].tolist() == [
        [8, 1, 0, 9, 0],
        [8, 1, 0, 7, 9],
        [0] * 5,
        [0] * 5,
    ]
    assert physical[:, :5].tolist() == [
        [0, 17, 16, 1, 0],
        [0, 17, 16, 23, 1],
        [24, 0, 0, 0, 0],
        [0] * 5,
    ]
    assert not logical[:, 5:].count_nonzero().item()
    assert not physical[:, 5:].count_nonzero().item()


@pytest.mark.parametrize("impl", ["torch_native", "triton"])
def test_full_width_high_ordinals(impl):
    from sgl_kernel_npu.operators.indexer import compact_indexer_pages

    require_test_impl(compact_indexer_pages, impl)
    blocks = 16383 - torch.arange(2048, dtype=torch.int32)
    table = 2048 + torch.arange(2048, dtype=torch.int32)
    logical, physical, used, launch = compact_indexer_pages(
        blocks.view(1, 1, -1),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([131072], dtype=torch.int32),
        table.view(1, -1),
        4096,
        impl=impl,
    )
    assert used.item() == launch.item() == 32768
    assert logical[0].tolist() == list(range(16383, 14335, -1))
    assert physical[0].tolist() == list(range(32767, 30719, -1))


def test_invalid_shapes():
    from sgl_kernel_npu.operators.indexer import compact_indexer_pages

    args, _ = generate_data((3, 2, 3), False)
    with pytest.raises(ValueError, match="candidate_lengths"):
        compact_indexer_pages(*args, candidate_lengths=args[2])
    with pytest.raises(ValueError, match="num_key_pages"):
        compact_indexer_pages(*args[:-1], 0)
    with pytest.raises(ValueError, match="blocks"):
        compact_indexer_pages(args[0].squeeze(1), *args[1:])
    with pytest.raises(TypeError, match="int32"):
        compact_indexer_pages(args[0].long(), *args[1:])


@pytest.mark.extra_checks
@pytest.mark.parametrize("bounded", [False, True])
def test_compact_indexer_pages_replay(bounded):
    from sgl_kernel_npu.operators.indexer import compact_indexer_pages

    require_test_impl(compact_indexer_pages, "auto")
    args, kwargs = generate_data((17, 2, 31), bounded)
    for warmup in range(3):
        compact_indexer_pages(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = compact_indexer_pages(*args, **kwargs)
    for size in (0, 1, 9, 17):
        args[0].random_(-1, 260)
        args[1].copy_(torch.tensor([0, size // 2, size], dtype=torch.int32))
        args[2].fill_(size * 64 + 3)
        args[3].random_(-1, 32)
        if bounded:
            kwargs["candidate_lengths"].fill_(size)
        graph.replay()
        torch.npu.synchronize()
        expected = compact_indexer_pages(*args, **kwargs, impl="torch_native")
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
