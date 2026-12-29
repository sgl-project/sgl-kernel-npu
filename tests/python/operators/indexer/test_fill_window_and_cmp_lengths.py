import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

# DeepSeek V4.1 prefill graph bucket and sliding window.
perf_shape = [(1024, 128)]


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


@pytest.mark.parametrize(
    "rows,width", [(0, 128), (1, 1), (9, 31), (129, 128), (1024, 128)]
)
@pytest.mark.parametrize(
    "ratios,masked,raw",
    [
        ((1, 2), True, False),
        ((1,), False, True),
        ((2,), True, True),
        ((), False, False),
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


@pytest.mark.extra_checks
def test_invalid_capacity():
    from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

    kwargs = generate_data(9, 128, (1, 2), True, False)
    kwargs["cmp_c2"] = kwargs["cmp_c2"][:-1]
    with pytest.raises(ValueError, match="length outputs"):
        fill_window_and_cmp_lengths(**kwargs)
