import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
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


@pytest.mark.parametrize("tokens,cols", [(0, 8), (1, 8), (129, 8), (1024, 8)])
@pytest.mark.parametrize("mapped", [False, True])
def test_engram_offload_encode(tokens, cols, mapped):
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(tokens, cols, mapped)
    executor = check_accuracy(
        engram_offload_encode, kwargs=kwargs, mutable_kwargs=("out", "count_ptr")
    )
    check_performance(executor, enable_perf=(tokens, cols) in perf_shape and mapped)


@pytest.mark.extra_checks
def test_owner_bounds():
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(1, 4, True)
    kwargs["ids"] = torch.tensor([[-1, 0, 4035, 4036]], dtype=torch.int64)
    check_accuracy(
        engram_offload_encode, kwargs=kwargs, mutable_kwargs=("out", "count_ptr")
    )


@pytest.mark.extra_checks
def test_invalid_table():
    from sgl_kernel_npu.operators.embedding import engram_offload_encode

    kwargs = generate_data(1, 8, False)
    kwargs["table_rows"] = 0
    with pytest.raises(ValueError, match="slot"):
        engram_offload_encode(**kwargs)
