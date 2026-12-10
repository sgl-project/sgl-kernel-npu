import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(32, 3, 256)]


def generate_data(shape, head_stride):
    rows, heads, dim = shape
    result = torch.randn(shape, dtype=torch.bfloat16)
    selected = torch.arange(rows) % 2 == 0
    storage = result.new_full((rows, heads * head_stride, dim), 7)
    return (
        dict(result=result, selected=selected, output=storage[:, ::head_stride]),
        storage,
    )


@pytest.mark.parametrize(
    "shape,head_stride",
    [
        pytest.param((32, 3, 256), 1, id="qwen3-8-flash-next-tp8-prefill-t32-h3-d256"),
        pytest.param((4096, 3, 256), 1, id="qwen3-8-flash-next-full-fia-tile-h3-d256"),
        pytest.param((3, 3, 256), 2, id="edge-interleaved-output-heads"),
        pytest.param((0, 3, 256), 1, id="edge-no-query-rows"),
    ],
)
def test_copy_selected_fia_rows(shape, head_stride):
    from sgl_kernel_npu.operators.attention import copy_qsa_fia_output

    kwargs, storage = generate_data(shape, head_stride)
    executor = check_accuracy(
        copy_qsa_fia_output,
        kwargs=kwargs,
        mutable_kwargs=("output",),
        standard={"torch.bfloat16": AccuracyStandard(0, 0)},
    )
    if head_stride == 2:
        assert (storage[:, 1::2] == 7).all()
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_require_selection_flag_for_each_query():
    from sgl_kernel_npu.operators.attention import copy_qsa_fia_output

    kwargs, _ = generate_data((2, 3, 256), 1)
    kwargs["selected"] = kwargs["selected"][:1]
    with pytest.raises(ValueError, match="selected"):
        copy_qsa_fia_output(**kwargs)
