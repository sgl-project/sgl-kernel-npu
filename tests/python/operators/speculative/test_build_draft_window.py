"""DSpark logical draft windows, including PD prefix cuts and replay."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 128, 6), (128, 128, 6)]


def generate_data(shape, dtype, bounded):
    batch, window, block = shape
    prefixes = [65537, 0, 1, max(window - 1, 0), window, window + 1, 16383, 16384]
    limits = [65535, 0, 9, 0, window, 2, 0, 16385]
    seq_lens = torch.tensor([prefixes[row % 8] for row in range(batch)], dtype=dtype)
    valid_from = None
    if bounded:
        valid_from = torch.tensor(
            [limits[row % 8] for row in range(batch)], dtype=torch.int64
        )
    return (seq_lens, window, block), {"valid_from": valid_from}


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((8, 128, 6), id="dspark-decode"),
        pytest.param((128, 128, 6), id="dspark-large-batch"),
        pytest.param((0, 128, 6), id="empty"),
        pytest.param((1, 0, 1), id="block-only"),
        pytest.param((7, 127, 1), id="exact-width"),
        pytest.param((9, 256, 7), id="masked-384-column-tile"),
        pytest.param((3, 496, 16), id="maximum-width"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("bounded", [False, True], ids=["sliding", "pd"])
def test_build_draft_window(shape, dtype, bounded):
    from sgl_kernel_npu.operators.speculative import build_draft_window

    args, kwargs = generate_data(shape, dtype, bounded)
    executor = check_accuracy(build_draft_window, args=args, kwargs=kwargs)
    check_performance(
        executor,
        enable_perf=shape in perf_shape and dtype == torch.int32 and not bounded,
    )


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_draft_window_layout(impl):
    from sgl_kernel_npu.operators.speculative import build_draft_window

    positions, lengths = build_draft_window(
        torch.tensor([0, 2, 9, 7, 11], dtype=torch.int32),
        4,
        2,
        valid_from=torch.tensor([0, 0, 0, 6, 18], dtype=torch.int64),
        impl=impl,
    )
    visible = [[0, 1], [0, 1, 2, 3], [5, 6, 7, 8, 9, 10], [6, 7, 8], [11, 12]]
    expected = [row + [-1] * (128 - len(row)) for row in visible for _ in range(2)]
    assert positions.dtype == lengths.dtype == torch.int32
    assert positions.is_contiguous() and lengths.is_contiguous()
    assert positions.cpu().tolist() == expected
    assert lengths.cpu().tolist() == [0, 0, 4, 4, 6, 6, 3, 3, 2, 2]


@pytest.mark.parametrize(
    "window, block, message",
    [(-1, 6, "window_size"), (128, 0, "block_size"), (512, 1, "512")],
)
def test_draft_window_rejects_invalid_width(window, block, message):
    from sgl_kernel_npu.operators.speculative import build_draft_window

    with pytest.raises(ValueError, match=message):
        build_draft_window(torch.zeros(1, dtype=torch.int32), window, block)


def test_draft_window_rejects_invalid_vectors():
    from sgl_kernel_npu.operators.speculative import build_draft_window

    lengths = torch.zeros(4, dtype=torch.int32)
    with pytest.raises(TypeError, match="seq_lens"):
        build_draft_window(lengths.float(), 128, 6)
    with pytest.raises(ValueError, match="seq_lens"):
        build_draft_window(lengths[::2], 128, 6)
    with pytest.raises(ValueError, match="valid_from"):
        build_draft_window(lengths, 128, 6, valid_from=lengths[:2])
    with pytest.raises(TypeError, match="valid_from"):
        build_draft_window(lengths, 128, 6, valid_from=lengths.float())


@pytest.mark.extra_checks
def test_draft_window_graph_replay():
    from sgl_kernel_npu.operators.speculative import build_draft_window

    args, kwargs = generate_data((8, 128, 6), torch.int32, True)
    for _ in range(3):
        build_draft_window(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = build_draft_window(*args, **kwargs)
    for prefix, lower in [(0, 0), (130, 128), (17, 20), (65537, 0)]:
        args[0].fill_(prefix)
        kwargs["valid_from"].fill_(lower)
        graph.replay()
        torch.npu.synchronize()
        expected = build_draft_window(*args, **kwargs, impl="torch_native")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
