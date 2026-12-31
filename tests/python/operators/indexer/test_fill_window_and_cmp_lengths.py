import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance

# DeepSeek V4.1 prefill graph bucket and sliding window.
perf_shape = [(1024, 128)]
_OUTPUTS = ("win_indices", "win_lengths", "cmp_c1", "cmp_c2")


def generate_data(rows, width, ratios, masked, raw):
    positions = torch.arange(rows, dtype=torch.int64) * 5
    kwargs = dict(
        positions=positions,
        index_topk=2048,
        emit_unclamped=raw,
        win_indices=torch.full((rows, 1, width), -2, dtype=torch.int32),
        win_lengths=torch.full((rows, 1), -2, dtype=torch.int32),
    )
    if masked:
        kwargs["live_mask"] = positions < (rows // 2) * 5
    if raw:
        kwargs["floor"] = (positions - 3).clamp_min(0)
    for ratio in ratios:
        kwargs[f"cmp_c{ratio}"] = torch.full((rows, 1), -2, dtype=torch.int32)
    return kwargs


# Cover the production mask and both compression outputs at full and odd widths.
@pytest.mark.parametrize(
    "rows,width",
    [
        pytest.param(0, 128, id="empty", marks=pytest.mark.extra_checks),
        pytest.param(1, 1, id="minimal-window", marks=pytest.mark.extra_checks),
        pytest.param(9, 31, id="unaligned-tail"),
        pytest.param(129, 128, id="row-tail", marks=pytest.mark.extra_checks),
        pytest.param(1024, 128, id="deepseek-v4.1-production"),
    ],
)
@pytest.mark.parametrize(
    "ratios,masked,raw",
    [
        pytest.param((1, 2), True, False, id="masked-c1-c2"),
        pytest.param((1,), False, True, id="raw-c1", marks=pytest.mark.extra_checks),
        pytest.param(
            (2,), True, True, id="masked-raw-c2", marks=pytest.mark.extra_checks
        ),
        pytest.param(
            (), False, False, id="window-only", marks=pytest.mark.extra_checks
        ),
    ],
)
def test_fill_window_and_cmp_lengths(rows, width, ratios, masked, raw):
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    kwargs = generate_data(rows, width, ratios, masked, raw)
    mutable = ("win_indices", "win_lengths", *(f"cmp_c{r}" for r in ratios))
    executor = check_accuracy(
        fill_window_and_cmp_lengths, kwargs=kwargs, mutable_kwargs=mutable
    )
    check_performance(
        executor, enable_perf=(rows, width) in perf_shape and ratios == (1, 2)
    )


# Cross the row and width tile thresholds and include the maximum window.
@pytest.mark.extra_checks
@pytest.mark.parametrize("rows", [128, 129], ids=["full-tile", "row-tail"])
@pytest.mark.parametrize(
    "width",
    [128, 129, 512, 513, 1024],
    ids=["width-128", "pad-129", "width-512", "pad-513", "max-width"],
)
def test_window_tile_boundaries(rows, width):
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    kwargs = generate_data(rows, width, (1, 2), False, False)
    # Exercise full windows even for the widest padded tile and final row.
    kwargs["positions"].add_(width)
    check_accuracy(fill_window_and_cmp_lengths, kwargs=kwargs, mutable_kwargs=_OUTPUTS)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_raw_lengths_and_clipping(dtype, impl_pair):
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    impl, _ = impl_pair
    require_test_impl(fill_window_and_cmp_lengths, impl)
    kwargs = generate_data(6, 4, (1, 2), True, True)
    kwargs["positions"] = torch.tensor([-3, -1, 4093, 4095, 4097, 4101], dtype=dtype)
    kwargs["floor"] = torch.tensor([0, 0, 4092, 4096, 0, 0], dtype=dtype)
    kwargs["live_mask"] = torch.tensor([True, True, True, True, True, False])
    raw = fill_window_and_cmp_lengths(**kwargs, impl=impl)
    assert raw[1].tolist() == [0, 0, 4094, 4096, 4098, 4102]
    assert raw[2].tolist() == [0, 0, 2047, 2048, 2049, 2051]
    assert kwargs["cmp_c1"].flatten().tolist() == [0, 0, 2048, 2048, 2048, 0]
    assert kwargs["cmp_c2"].flatten().tolist() == [0, 0, 2047, 2048, 2048, 0]
    assert kwargs["win_lengths"].flatten().tolist() == [0, 0, 2, 0, 4, 0]
    empty = [-1] * 4
    assert kwargs["win_indices"][:, 0].tolist() == [
        empty,
        empty,
        [4092, 4093, -1, -1],
        empty,
        [4094, 4095, 4096, 4097],
        empty,
    ]


@pytest.mark.extra_checks
def test_window_graph_replay(impl_pair):
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    impl, _ = impl_pair
    require_test_impl(fill_window_and_cmp_lengths, impl)
    if impl == "torch_native":
        pytest.skip("Replay checks the fused implementation")
    kwargs = generate_data(1024, 128, (1, 2), True, False)
    fill_window_and_cmp_lengths(**kwargs, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fill_window_and_cmp_lengths(**kwargs, impl=impl)
    # Reuse the bucket without resetting outputs. The shorter replay must
    # clear all indices and lengths previously written for now-inactive rows.
    for live in (1024, 17):
        ref = generate_data(1024, 128, (1, 2), True, False)
        ref["positions"].add_(live)
        ref["live_mask"].copy_(torch.arange(1024) < live)
        kwargs["positions"].copy_(ref["positions"])
        kwargs["live_mask"].copy_(ref["live_mask"])
        graph.replay()
        torch.npu.synchronize()
        fill_window_and_cmp_lengths(**ref, impl="torch_native")
        for name in _OUTPUTS:
            torch.testing.assert_close(kwargs[name], ref[name], atol=0, rtol=0)


@pytest.mark.extra_checks
@pytest.mark.parametrize("width", [0, 1025], ids=["zero-width", "above-max-width"])
def test_invalid_width(width):
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    kwargs = generate_data(2, width, (), False, False)
    with pytest.raises(ValueError, match="win_indices"):
        fill_window_and_cmp_lengths(**kwargs)


@pytest.mark.extra_checks
def test_noncontiguous_indices():
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    kwargs = generate_data(3, 128, (), False, False)
    kwargs["win_indices"] = kwargs["win_indices"][:, :, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        fill_window_and_cmp_lengths(**kwargs)


@pytest.mark.extra_checks
def test_invalid_capacity():
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    kwargs = generate_data(9, 128, (1, 2), True, False)
    kwargs["cmp_c2"] = kwargs["cmp_c2"][:-1]
    with pytest.raises(ValueError, match="length outputs"):
        fill_window_and_cmp_lengths(**kwargs)
