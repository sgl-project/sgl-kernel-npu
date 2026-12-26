from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(128, 2, 128)]

# Standards are selected by output dtype, including dtype overrides.
INPUT_STANDARDS = {
    "torch.float32": AccuracyStandard(atol=1e-6, rtol=1e-5),
    "torch.float16": AccuracyStandard(atol=1e-4, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=1e-3, rtol=8e-3),
}


def generate_test_data(shape, zero, dtype):
    torch.npu.manual_seed(42)
    x = torch.zeros(shape, dtype=dtype) if zero else torch.randn(shape, dtype=dtype)
    return x


@pytest.mark.parametrize(
    "layout,width",
    [
        ("row_gap", 128),
        ("row_gap", 513),
        ("feature_step", 128),
        ("feature_step", 513),
        ("offset", 128),
        ("single_column", 1),
    ],
)
def test_l2norm_input_layout(layout, width):
    from sgl_kernel_npu.operators.norm import l2norm_fwd

    if layout == "row_gap":
        x = generate_test_data((3, width + 2), False, torch.float32)[:, 1:-1]
    elif layout == "feature_step":
        x = generate_test_data((3, width * 2), False, torch.float32)[:, ::2]
    elif layout == "offset":
        x = generate_test_data((4, width), False, torch.float32)[1:]
    else:
        # A contiguous singleton dimension need not have stride one.
        x = generate_test_data((width, 3), False, torch.float32).t()
    executor = check_accuracy(
        l2norm_fwd,
        args=(x,),
        impl="triton",
        impl_ref="torch_native",
        standard=INPUT_STANDARDS,
    )
    assert executor().shape == x.shape


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize(
    "shape,eps,output_dtype,zero",
    [
        pytest.param((1, 1), 1e-6, None, False, id="minimum"),
        pytest.param((17, 127), 1e-6, None, False, id="opt-tail"),
        # With BD=256 and BT=54, the second tile has a single live row.
        pytest.param((55, 129), 1e-6, None, False, id="opt-row-and-feature-tail"),
        pytest.param(
            (2, 3, 512), 1e-6, torch.float32, False, id="opt-boundary-fp32-output"
        ),
        pytest.param(
            (17, 513), 1e-3, torch.bfloat16, False, id="kernel-tail-bf16-output"
        ),
        pytest.param((3, 1024), 0.0, torch.float16, False, id="kernel-zero-epsilon"),
        pytest.param((3, 128), 1e-6, None, True, id="zero-input"),
        pytest.param((0, 128), 1e-6, None, False, id="empty"),
        # Ascend GDN prefill passes contiguous Q/K as [tokens, key_heads / TP, 128].
        # Qwen3.5-397B at TP8. The longer case needs a second tile on
        # some programs with 48 vector cores and 109 rows per tile.
        pytest.param((128, 2, 128), 1e-6, None, False, id="qwen35-397b-t128-tp8"),
        pytest.param((2617, 2, 128), 1e-6, None, False, id="qwen35-397b-t2617-tp8"),
        # Qwen3-Next-80B-A3B and Qwen3.5-35B-A3B both have 16 key heads.
        pytest.param(
            (128, 16, 128),
            1e-6,
            None,
            False,
            id="qwen3-next-80b-a3b-prefill-t128-tp1",
        ),
        pytest.param(
            (1024, 16, 128),
            1e-6,
            None,
            False,
            id="qwen3-5-35b-a3b-prefill-t1024-tp1",
        ),
        pytest.param(
            (256, 4, 128),
            1e-6,
            None,
            False,
            id="qwen3-5-35b-a3b-prefill-t256-tp4",
        ),
    ],
)
# Cover both native width branches, epsilon semantics, leading dimensions and output dtype.
def test_l2norm_fwd(shape, eps, output_dtype, zero, dtype):
    from sgl_kernel_npu.operators.norm import l2norm_fwd

    x = generate_test_data(shape, zero, dtype)
    executor = check_accuracy(
        l2norm_fwd,
        args=(x, eps, output_dtype),
        standard=INPUT_STANDARDS,
    )
    result = executor()
    assert result.shape == x.shape
    assert result.dtype == (dtype if output_dtype is None else output_dtype)
    check_performance(
        executor, enable_perf=shape in perf_shape and dtype == torch.bfloat16
    )


@pytest.mark.parametrize(
    "rows,width", [(0, 128), (256, 128), (55, 129), (256, 256), (5233, 128)]
)
def test_l2norm_launch_grid(rows, width):
    # Repeated stores of the same normalized row are invisible to accuracy checks.
    from sgl_kernel_npu.implementation.triton.norm import l2norm_fwd as backend
    from sgl_kernel_npu.operators.norm import l2norm_fwd

    x = generate_test_data((rows, width), False, torch.bfloat16)
    with (
        patch.object(backend, "get_device_properties", return_value=(24, 48)),
        patch.object(backend, "l2norm_fwd_kernel_opt") as kernel,
    ):
        l2norm_fwd(x, impl="triton")
    if rows == 0:
        kernel.__getitem__.assert_not_called()
        return

    launch = kernel.__getitem__.return_value
    launch.assert_called_once()
    kwargs = launch.call_args.kwargs
    assert kwargs["PAD_FEATURES"] == (width < kwargs["BD"])
    bt = kwargs["BT"]
    num_tiles = (rows + bt - 1) // bt
    kernel.__getitem__.assert_called_once_with((min(num_tiles, 48),))
