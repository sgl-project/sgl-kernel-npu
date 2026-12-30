"""Accuracy and performance tests for Soft-FP8 W8A16 grouped matmul through the public API."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

_BLOCK_SIZE = 128
_ACCURACY_STANDARD = {"torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2)}

_SPARSE_128_EXPERTS = tuple(4 if i % 4 == 0 else 0 for i in range(128))
_SPARSE_513_EXPERTS = tuple(
    2 if i == 0 else (3 if i == 256 else (4 if i == 512 else 0)) for i in range(513)
)

# Representative MoE grouped-matmul cases monitored for performance.
PERF_CASES = [
    ((0, 512, 0, 16, 1024, 0, 128, 384), 4096, 4096),
    ((0, 256, 512, 32, 0, 1024), 4096, 7168),
]

# Borrowed MoE expert dimensions (not traced SGLang calls), plus unaligned, sparse,
# skewed, large-K, and zero-token edge cases exercising every dispatch path.
GROUPED_MATMUL_CASES = [
    pytest.param(
        (8, 16, 8, 16),
        2048,
        2048,
        id="small-g-decode-strip2-128x128",
    ),
    pytest.param(
        (0, 512, 0, 16, 1024, 0, 128, 384),
        4096,
        4096,
        id="skewed-moe-zero-experts-strip2-128x256",
    ),
    pytest.param(
        (0, 32, 0, 64, 16, 48),
        2048,
        6144,
        id="mid-k-low-m-strip2-128x128",
    ),
    pytest.param(
        (0, 256, 512, 32, 0, 1024),
        4096,
        7168,
        id="mid-k-heavy-skewed-strip1-128x256",
    ),
    pytest.param(
        _SPARSE_128_EXPERTS,
        1536,
        2048,
        id="moe-128-experts-sparse-decode",
    ),
    pytest.param(
        _SPARSE_513_EXPERTS,
        256,
        256,
        id="moe-513-experts-fallback-sparse",
    ),
    pytest.param(
        (0, 13, 257, 0, 513, 1),
        1535,
        2049,
        id="unaligned-skewed-zero-experts",
    ),
    pytest.param(
        (16, 32),
        512,
        8320,
        id="large-k-standard-128x256",
    ),
    pytest.param(
        (0, 0, 0),
        256,
        256,
        id="empty-m0",
    ),
    pytest.param(
        (1,),
        128,
        128,
        id="single-expert-minimal",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (1, 2),
        257,
        385,
        id="small-unaligned-two-experts",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (256, 512, 256),
        4096,
        4096,
        id="balanced-prefill-three-experts",
        marks=pytest.mark.extra_checks,
    ),
]


def generate_data(group_sizes, n, k):
    """Generate BF16 activations, grouped FP8 E4M3FN weights, FP32 scales, and prefix sums."""
    group_count = len(group_sizes)
    m = sum(group_sizes)
    scale_k = (k + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    scale_n = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    gen = torch.Generator(device="cpu").manual_seed(0)
    mat1 = torch.randn((m, k), generator=gen, dtype=torch.float32, device="cpu").to(
        dtype=torch.bfloat16, device="npu"
    )
    weight_fp32 = (
        torch.randn(
            (group_count, k, n), generator=gen, dtype=torch.float32, device="cpu"
        )
        * 0.5
    )
    mat2 = (
        weight_fp32.to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device="npu")
        .contiguous()
    )
    scale = (
        torch.rand(
            (group_count, scale_k, scale_n),
            generator=gen,
            dtype=torch.float32,
            device="cpu",
        )
        + 1e-3
    ).to(device="npu")
    group_list = torch.cumsum(
        torch.tensor(group_sizes, dtype=torch.int64, device="cpu"), dim=0
    ).to(device="npu")
    return mat1, mat2, scale, group_list


@pytest.mark.parametrize("group_sizes, n, k", GROUPED_MATMUL_CASES)
def test_softfp8_w8a16_grouped_matmul(group_sizes, n, k):
    from sgl_kernel_npu.operators.matmul import softfp8_w8a16_grouped_matmul

    mat1, mat2, scale, group_list = generate_data(group_sizes, n, k)
    executor = check_accuracy(
        softfp8_w8a16_grouped_matmul,
        args=(mat1, mat2, scale, group_list),
        kwargs={"out_dtype": "bf16"},
        standard=_ACCURACY_STANDARD,
    )
    if sum(group_sizes) > 0:
        # M == 0 returns early on host without launching an NPU kernel.
        check_performance(executor, enable_perf=(group_sizes, n, k) in PERF_CASES)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "invalid",
    [
        "rank",
        "mat1-dtype",
        "mat2-dtype",
        "scale-dtype",
        "group-list-dtype",
        "k-mismatch",
        "scale-shape",
        "group-list-length",
        "group-list-negative",
        "group-list-decreasing",
        "group-list-final-below-m",
        "group-list-final-above-m",
        "group-list-empty-m-nonzero",
        "noncontiguous-weight",
        "out-dtype",
    ],
)
def test_softfp8_w8a16_grouped_matmul_rejects_invalid_input(invalid):
    from sgl_kernel_npu.operators.matmul import softfp8_w8a16_grouped_matmul

    impl, _ = get_test_impls()
    require_test_impl(softfp8_w8a16_grouped_matmul, impl)
    mat1, mat2, scale, group_list = generate_data((2, 2, 1), 256, 256)
    out_dtype = "bf16"

    if invalid == "rank":
        mat1 = mat1.flatten()
    elif invalid == "mat1-dtype":
        mat1 = mat1.float()
    elif invalid == "mat2-dtype":
        mat2 = mat2.to(torch.int8)
    elif invalid == "scale-dtype":
        scale = scale.to(torch.bfloat16)
    elif invalid == "group-list-dtype":
        group_list = group_list.to(torch.int32)
    elif invalid == "k-mismatch":
        mat2 = mat2[:, :128, :].contiguous()
    elif invalid == "scale-shape":
        scale = scale[:, :1, :].contiguous()
    elif invalid == "group-list-length":
        group_list = group_list[:1].contiguous()
    elif invalid == "group-list-negative":
        group_list = torch.tensor([-1, 2, 5], dtype=torch.int64, device="npu")
    elif invalid == "group-list-decreasing":
        # Interior decrease with valid final prefix sum equal to M=5.
        group_list = torch.tensor([3, 2, 5], dtype=torch.int64, device="npu")
    elif invalid == "group-list-final-below-m":
        group_list = torch.tensor([2, 3, 4], dtype=torch.int64, device="npu")
    elif invalid == "group-list-final-above-m":
        group_list = torch.tensor([2, 4, 6], dtype=torch.int64, device="npu")
    elif invalid == "group-list-empty-m-nonzero":
        mat1 = mat1[:0].contiguous()
        group_list = torch.tensor([0, 0, 1], dtype=torch.int64, device="npu")
    elif invalid == "noncontiguous-weight":
        mat2 = mat2.transpose(1, 2)
    elif invalid == "out-dtype":
        out_dtype = "fp16"

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        softfp8_w8a16_grouped_matmul(
            mat1, mat2, scale, group_list, out_dtype=out_dtype, impl=impl
        )
