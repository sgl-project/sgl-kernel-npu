"""Fixed-width verify slots, positions and the first draft token."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 6), (128, 6)]


def generate_data(shape, dtype, strided):
    batch, width = shape
    step = 2 if strided else 1
    indices = (torch.arange(batch * step, dtype=dtype) % 8)[::step]
    table = torch.arange(8 * 128 * step, dtype=torch.int32).view(8, -1)[:, ::step]
    starts = (torch.arange(batch * step, dtype=torch.int64) % 65)[::step]
    bonus = (torch.arange(batch * step, dtype=dtype) + 501)[::step]
    positions = torch.full((batch, width * step), -2, dtype=torch.int64)[:, ::step]
    anchors = torch.full((batch, (width + 1) * step), -3, dtype=torch.int64)[:, ::step]
    return (indices, table, starts, bonus), dict(
        positions_out=positions, anchor_out=anchors
    )


@pytest.mark.parametrize("shape", [*perf_shape, (0, 6), (1, 1), (37, 9), (3, 64)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_uniform_window(shape, dtype, strided):
    from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

    args, kwargs = generate_data(shape, dtype, strided)
    executor = check_accuracy(
        build_uniform_verify_window,
        args=args,
        kwargs=kwargs,
        mutable_kwargs=("positions_out", "anchor_out"),
    )
    check_performance(
        executor,
        enable_perf=shape in perf_shape and not strided and dtype == torch.int64,
    )


@pytest.mark.parametrize("impl", ["auto", "torch_native"])
def test_bounded_addresses_and_strided_outputs(impl):
    from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

    positions = torch.full((4, 8), -1, dtype=torch.int64)
    anchors = torch.full((4, 7), -9, dtype=torch.int64)
    source = torch.tensor([21, 22, 23, 24], dtype=torch.int32)
    slots = build_uniform_verify_window(
        torch.tensor([1, 0, -1, 2**32], dtype=torch.int64),
        torch.tensor([[2, 3, 4, 5], [8, 9, 10, 11]], dtype=torch.int32),
        torch.tensor([2, -1, 0, 0], dtype=torch.int32),
        source,
        positions_out=positions[:, 1:7:2],
        anchor_out=anchors[:, 1:5],
        impl=impl,
    )
    assert slots.dtype == torch.int32 and slots.is_contiguous()
    assert slots.tolist() == [10, 11, 0, 0, 2, 3, 0, 0, 0, 0, 0, 0]
    assert positions[0].tolist() == [-1, 2, -1, 3, -1, 4, -1, -1]
    assert positions[1].tolist() == [-1, -1, -1, 0, -1, 1, -1, -1]
    assert anchors.tolist() == [
        [-9, token, -9, -9, -9, -9, -9] for token in source.tolist()
    ]


def test_reject_invalid_views_before_writes():
    from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

    args, kwargs = generate_data((4, 6), torch.int64, False)
    positions = kwargs["positions_out"]
    with pytest.raises(ValueError, match="disjoint"):
        build_uniform_verify_window(
            *args, positions_out=positions, anchor_out=positions
        )
    with pytest.raises(ValueError, match="non-overlapping"):
        build_uniform_verify_window(
            *args, **dict(kwargs, positions_out=positions[:1].expand(4, -1))
        )
    with pytest.raises(TypeError, match="int64"):
        build_uniform_verify_window(
            *args, **dict(kwargs, positions_out=positions.int())
        )
    with pytest.raises(ValueError, match="vectors"):
        build_uniform_verify_window(*args[:3], args[3][:2], **kwargs)
    with pytest.raises(ValueError, match="width"):
        build_uniform_verify_window(
            *args, **dict(kwargs, positions_out=positions.new_empty(4, 65))
        )
    assert positions.eq(-2).all().item()
    assert kwargs["anchor_out"].eq(-3).all().item()


@pytest.mark.extra_checks
@pytest.mark.parametrize("strided", [False, True])
def test_uniform_verify_window_replay(strided):
    from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

    args, kwargs = generate_data((17, 6), torch.int64, strided)
    for warmup in range(3):
        build_uniform_verify_window(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        slots = build_uniform_verify_window(*args, **kwargs)
    for step in range(4):
        args[0].random_(0, 8)
        args[1].add_(1)
        args[2].random_(0, 123)
        args[3].add_(5)
        kwargs["anchor_out"].fill_(step)
        kwargs["positions_out"].fill_(-1)
        reference = {name: tensor.clone() for name, tensor in kwargs.items()}
        expected = build_uniform_verify_window(*args, **reference, impl="torch_native")
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(slots, expected, rtol=0, atol=0)
        torch.testing.assert_close(kwargs, reference, rtol=0, atol=0)
