import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance

# DeepSeek V4.1 offload reads a strided layer slice.
perf_shape = [(1024, 8)]


def generate_data(tokens, cols, mapped):
    layers = (torch.arange(tokens * 3 * cols, dtype=torch.int64) % 4036).reshape(
        tokens, 3, cols
    )
    owners = torch.tensor([3, 1, 7, 4], dtype=torch.int64) if mapped else None
    return dict(
        ids=layers[:, 1, :],
        owners=owners,
        out=torch.full((tokens * cols + 8,), -99, dtype=torch.int64),
        count_ptr=torch.full((1,), -1, dtype=torch.int32),
        table_rows=1009,
        rows_per_slot=9000,
        block_off=123,
    )


# Exercise owner mapping at production size and across a partial token tile.
@pytest.mark.parametrize(
    "tokens,cols",
    [
        pytest.param(0, 8, id="empty", marks=pytest.mark.extra_checks),
        pytest.param(1, 8, id="single-token", marks=pytest.mark.extra_checks),
        pytest.param(129, 8, id="unaligned-tail"),
        pytest.param(1024, 8, id="deepseek-v4.1-production"),
    ],
)
@pytest.mark.parametrize(
    "mapped",
    [
        pytest.param(False, id="unmapped", marks=pytest.mark.extra_checks),
        pytest.param(True, id="mapped"),
    ],
)
def test_engram_offload_encode(tokens, cols, mapped):
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(tokens, cols, mapped)
    executor = check_accuracy(
        engram_offload_encode, kwargs=kwargs, mutable_kwargs=("out", "count_ptr")
    )
    check_performance(executor, enable_perf=(tokens, cols) in perf_shape and mapped)


def test_owner_bounds():
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(1, 4, True)
    kwargs["ids"] = torch.tensor([[-1, 0, 4035, 4036]], dtype=torch.int64)
    check_accuracy(
        engram_offload_encode, kwargs=kwargs, mutable_kwargs=("out", "count_ptr")
    )


@pytest.mark.extra_checks
def test_encode_graph_replay(impl_pair):
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    impl, _ = impl_pair
    require_test_impl(engram_offload_encode, impl)
    if impl == "torch_native":
        pytest.skip("Replay checks the fused implementation")
    kwargs = generate_data(129, 8, True)
    engram_offload_encode(**kwargs, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        engram_offload_encode(**kwargs, impl=impl)
    for offset in (1009, 3027):
        ref = generate_data(129, 8, True)
        ref["ids"].add_(offset).remainder_(4036)
        ref["owners"].add_(1)
        kwargs["ids"].copy_(ref["ids"])
        kwargs["owners"].copy_(ref["owners"])
        kwargs["count_ptr"].fill_(-1)
        kwargs["out"].fill_(-99)
        graph.replay()
        torch.npu.synchronize()
        engram_offload_encode(**ref, impl="torch_native")
        # Compare the entire allocation, including the untouched tail.
        for name in ("out", "count_ptr"):
            torch.testing.assert_close(kwargs[name], ref[name], atol=0, rtol=0)


@pytest.mark.extra_checks
def test_insufficient_capacity():
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(2, 8, False)
    kwargs["out"] = kwargs["out"][:15]
    with pytest.raises(ValueError, match="capacity"):
        engram_offload_encode(**kwargs)


@pytest.mark.extra_checks
def test_invalid_table():
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(1, 8, False)
    kwargs["table_rows"] = 0
    with pytest.raises(ValueError, match="slot"):
        engram_offload_encode(**kwargs)
