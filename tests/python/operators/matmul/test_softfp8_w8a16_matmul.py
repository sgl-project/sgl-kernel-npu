"""Accuracy and performance tests for Soft-FP8 W8A16 matmul through the public API."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

_BLOCK_SIZE = 128
_ACCURACY_STANDARD = {"torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2)}

# Representative shapes monitored for performance (decode Split-K, prefill 2-stage
# B-strip reuse, and large-K K-chunked B-strip reuse Split-K).
PERF_SHAPES = [
    (16, 3584, 18944),
    (512, 4096, 4096),
    (512, 3584, 9216),
]

# Borrowed dense-LLM and MoE projection dimensions (not traced SGLang calls), plus
# unaligned and zero-row edge cases exercising every dispatch path.
MATMUL_CASES = [
    pytest.param((4, 512, 3584), id="decode-splitk-narrow-n"),
    pytest.param((16, 3584, 18944), id="decode-splitk-large-k"),
    pytest.param((512, 3584, 3584), id="prefill-strip2-256x128"),
    pytest.param((512, 4096, 4096), id="prefill-strip2-128x256"),
    pytest.param((256, 4096, 6144), id="prefill-m256-strip1-128x256"),
    pytest.param((512, 3584, 9216), id="prefill-large-k-strip1-splitk"),
    pytest.param((128, 4096, 4096), id="small-m-standard-128x256"),
    pytest.param((3, 257, 385), id="unaligned-m-n-k-tail"),
    pytest.param((0, 256, 256), id="empty-m0"),
    pytest.param(
        (16, 28672, 4096),
        id="small-m-wide-n-strip2-128x128",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (1, 128, 128),
        id="single-block-minimal",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (16, 511, 777),
        id="unaligned-multi-block",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (512, 3584, 18944),
        id="prefill-down-proj-k18944",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (1024, 2112, 7168),
        id="prefill-k7168-strip2",
        marks=pytest.mark.extra_checks,
    ),
]


def generate_data(shape):
    """Generate BF16 activations, uint8-packed FP8 E4M3FN weights, and FP32 block scales."""
    m, n, k = shape
    scale_k = (k + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    scale_n = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    gen = torch.Generator(device="cpu").manual_seed(0)
    mat1 = torch.randn((m, k), generator=gen, dtype=torch.float32, device="cpu").to(
        dtype=torch.bfloat16, device="npu"
    )
    weight_fp32 = (
        torch.randn((k, n), generator=gen, dtype=torch.float32, device="cpu") * 0.5
    )
    mat2 = (
        weight_fp32.to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device="npu")
        .contiguous()
    )
    scale = (
        torch.rand((scale_k, scale_n), generator=gen, dtype=torch.float32, device="cpu")
        + 1e-3
    ).to(device="npu")
    return mat1, mat2, scale


@pytest.mark.parametrize("shape", MATMUL_CASES)
def test_softfp8_w8a16_matmul(shape):
    from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

    mat1, mat2, scale = generate_data(shape)
    executor = check_accuracy(
        softfp8_w8a16_matmul,
        args=(mat1, mat2, scale),
        kwargs={"out_dtype": "bf16"},
        standard=_ACCURACY_STANDARD,
    )
    if shape[0] > 0:
        # M == 0 returns early on host without launching an NPU kernel.
        check_performance(executor, enable_perf=shape in PERF_SHAPES)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "invalid",
    [
        "rank",
        "mat1-dtype",
        "mat2-dtype",
        "scale-dtype",
        "k-mismatch",
        "scale-shape",
        "noncontiguous-weight",
        "out-dtype",
    ],
)
def test_softfp8_w8a16_matmul_rejects_invalid_input(invalid):
    from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

    impl, _ = get_test_impls()
    require_test_impl(softfp8_w8a16_matmul, impl)
    mat1, mat2, scale = generate_data((4, 256, 256))
    out_dtype = "bf16"

    if invalid == "rank":
        mat1 = mat1.flatten()
    elif invalid == "mat1-dtype":
        mat1 = mat1.float()
    elif invalid == "mat2-dtype":
        mat2 = mat2.to(torch.int8)
    elif invalid == "scale-dtype":
        scale = scale.to(torch.bfloat16)
    elif invalid == "k-mismatch":
        mat2 = mat2[:128, :].contiguous()
    elif invalid == "scale-shape":
        scale = scale[:1, :].contiguous()
    elif invalid == "noncontiguous-weight":
        mat2 = mat2.t()
    elif invalid == "out-dtype":
        out_dtype = "fp16"

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        softfp8_w8a16_matmul(mat1, mat2, scale, out_dtype=out_dtype, impl=impl)


@pytest.mark.extra_checks
def test_softfp8_w8a16_matmul_accepts_base_format_from_4d_reshape():
    from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

    _, mat2, scale = generate_data((16, 256, 256))
    # 4D NPU activations (e.g. attention outputs) carry ACL_FORMAT_NCHW after
    # transpose().contiguous().reshape(); contiguous base formats must be accepted.
    mat1_4d = torch.randn((1, 4, 16, 64), dtype=torch.bfloat16, device=mat2.device)
    mat1 = mat1_4d.transpose(1, 2).contiguous().reshape(16, 256)
    check_accuracy(
        softfp8_w8a16_matmul,
        args=(mat1, mat2, scale),
        kwargs={"out_dtype": "bf16"},
        standard=_ACCURACY_STANDARD,
    )
