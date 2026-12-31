from functools import partial

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

# Shapes taken from an OCR vision stem (640 and 1024 tiles) plus one small case.
perf_shape = [(6, 3, 640, 640), (1, 3, 1024, 1024)]


def generate_data(
    shape, out_channels, kernel, dtype, noncontiguous, use_bias=True, weight_dtype=None
):
    # Distinct neighbouring values expose patch-order and channel-order errors.
    n, c, h, w = shape
    x = torch.arange(n * c * h * w, dtype=torch.float32).reshape(shape) % 97
    if noncontiguous:
        x = x.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert not x.is_contiguous()
    weight = torch.randn(out_channels, c, kernel, kernel) / (c * kernel * kernel)
    bias = torch.randn(out_channels) if use_bias else None
    return (
        x.to(dtype),
        weight.to(dtype if weight_dtype is None else weight_dtype),
        bias.to(dtype) if bias is not None else None,
    )


def reference_patch_embed(x, weight, bias, kernel):
    # Independent reference: compute the convolution on CPU in float32, then
    # restore the input dtype/device and NHWC layout for comparison.
    x_cpu = x.detach().cpu().float()
    weight_cpu = weight.detach().cpu().float()
    bias_cpu = None if bias is None else bias.detach().cpu().float()
    y = torch.nn.functional.conv2d(x_cpu, weight_cpu, bias_cpu, stride=kernel)
    return y.permute(0, 2, 3, 1).to(dtype=x.dtype, device=x.device)


@pytest.mark.parametrize(
    "shape,kernel,out_channels,dtype,noncontiguous,use_bias,weight_dtype",
    [
        pytest.param(
            (1, 3, 64, 64), 16, 768, torch.bfloat16, False, True, None, id="ocr-stem"
        ),
        pytest.param(
            (6, 3, 640, 640),
            16,
            768,
            torch.bfloat16,
            False,
            True,
            None,
            id="sam-stem-640",
        ),
        pytest.param(
            (1, 3, 1024, 1024),
            16,
            768,
            torch.bfloat16,
            False,
            True,
            None,
            id="ocr-global",
        ),
        pytest.param(
            (2, 3, 32, 32), 2, 8, torch.float16, False, True, None, id="small-fp16"
        ),
        pytest.param((1, 2, 30, 42), 3, 5, torch.float32, False, True, None, id="fp32"),
        pytest.param(
            (1, 3, 40, 40), 8, 4, torch.bfloat16, True, True, None, id="strided-input"
        ),
        pytest.param(
            (2, 3, 32, 32), 4, 8, torch.float16, False, False, None, id="no-bias-fp16"
        ),
        pytest.param(
            (1, 3, 32, 32),
            8,
            16,
            torch.bfloat16,
            False,
            True,
            torch.float32,
            id="fp32-weight-cast",
        ),
    ],
)
def test_patch_embed(
    shape, kernel, out_channels, dtype, noncontiguous, use_bias, weight_dtype
):
    from sgl_kernel_npu.operators.multimodal import patch_embed

    x, weight, bias = generate_data(
        shape, out_channels, kernel, dtype, noncontiguous, use_bias, weight_dtype
    )
    x = x.to("npu")
    weight = weight.to("npu")
    bias = bias.to("npu") if bias is not None else None
    args = (x, weight, bias)
    impl, _ = get_test_impls()
    require_test_impl(patch_embed, impl)
    accuracy_checked = get_skip_acc_check() is not True
    if accuracy_checked:
        expected = reference_patch_embed(x, weight, bias, kernel)
        if dtype == torch.float32:
            allow_hf32 = torch.npu.matmul.allow_hf32
            torch.npu.matmul.allow_hf32 = False
            try:
                actual = patch_embed(*args, impl=impl)
            finally:
                torch.npu.matmul.allow_hf32 = allow_hf32
        else:
            actual = patch_embed(*args, impl=impl)
        assert actual.shape == expected.shape
        assert_accuracy(actual, expected)

    executor = partial(patch_embed, *args, impl=impl)
    executor.impl = impl
    executor.impl_ref = "cpu_conv_reference"
    executor.accuracy_checked = accuracy_checked
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "shape,weight_shape,kernel",
    [
        pytest.param((1, 3, 33, 32), (8, 3, 16, 16), 16, id="unaligned-height"),
        pytest.param((1, 3, 32, 32), (8, 4, 2, 2), 2, id="channel-mismatch"),
        pytest.param((1, 3, 32, 32), (8, 3, 2, 4), 2, id="non-square-kernel"),
    ],
)
@pytest.mark.extra_checks
def test_patch_embed_rejects_invalid_inputs(shape, weight_shape, kernel):
    from sgl_kernel_npu.operators.multimodal import patch_embed

    impl, _ = get_test_impls()
    require_test_impl(patch_embed, impl)
    x = torch.zeros(shape).to("npu")
    weight = torch.zeros(weight_shape).to("npu")
    with pytest.raises(ValueError):
        patch_embed(x, weight, None, impl=impl)
