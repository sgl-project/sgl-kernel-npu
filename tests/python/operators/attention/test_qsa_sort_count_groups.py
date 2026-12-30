import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(128, 512)]


def generate_data(shape):
    rows, topk = shape
    blocks = torch.arange(topk - 1, -1, -1, dtype=torch.int32).repeat(rows, 1)
    blocks[1::3, ::2] = -1
    blocks[2::3] = -1
    return blocks


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((128, 512), id="qwen3-8-flash-next-verify-b32-w4-k512"),
        pytest.param((32, 512), id="qwen3-8-flash-next-draft-b32-k512"),
        pytest.param((64, 512), id="qwen3-8-flash-next-attn-dp2-local-b16-verify-w4"),
        pytest.param((5090, 512), id="qwen3-8-flash-next-long-prefix-prefill-t5090"),
        pytest.param((9, 512), id="edge-partial-eight-row-tile"),
        pytest.param((0, 512), id="edge-no-query-rows"),
    ],
)
def test_sort_blocks_and_count_valid_entries(shape):
    from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

    executor = check_accuracy(qsa_sort_count_groups, args=(generate_data(shape),))
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_reject_incomplete_topk_width():
    from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

    with pytest.raises(ValueError, match="512"):
        qsa_sort_count_groups(generate_data((1, 511)))
