import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard, get_standard

perf_shape = [(1, 8), (256, 8)]

INPUT_STANDARDS = {
    torch.float32: get_standard("torch.float32"),
    torch.float16: AccuracyStandard(atol=0, rtol=5e-3),
    torch.bfloat16: AccuracyStandard(atol=0, rtol=5e-3),
}


def generate_test_data(shape, router_experts, dtype):
    torch.npu.manual_seed(42)
    if router_experts is None:
        x = 0.5 + torch.rand(shape, dtype=dtype)
        x[:, 1::2] *= -0.25
    else:
        # Model routing weights are positive top-k softmax scores before renormalization.
        logits = torch.randn(shape[0], router_experts, dtype=torch.float32)
        x = logits.softmax(dim=-1).topk(shape[1], dim=-1).values.to(dtype)
    return x


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize(
    "shape,router_experts",
    [
        pytest.param((1, 8), None, id="shape0"),
        pytest.param((17, 16), None, id="shape1"),
        pytest.param((0, 8), None, id="shape2"),
        pytest.param(
            (33, 32), 256, marks=pytest.mark.extra_checks, id="partial-final-tile"
        ),
        pytest.param((257, 2), 8, marks=pytest.mark.extra_checks, id="tail-top2"),
        pytest.param(
            (128, 4), 32, marks=pytest.mark.extra_checks, id="full-tiles-top4"
        ),
        pytest.param(
            (4096, 13), 512, marks=pytest.mark.extra_checks, id="long-prefill-top13"
        ),
        pytest.param((1, 4), 256, marks=pytest.mark.extra_checks, id="decode-top4"),
        pytest.param((49, 4), 256, marks=pytest.mark.extra_checks, id="narrow-rows"),
        pytest.param((257, 4), 256, marks=pytest.mark.extra_checks, id="tail-top4"),
        pytest.param((257, 10), 256, marks=pytest.mark.extra_checks, id="tail-top10"),
        pytest.param((49, 13), 256, marks=pytest.mark.extra_checks, id="tail-top13"),
        pytest.param((17, 64), 256, marks=pytest.mark.extra_checks, id="tail-top64"),
        pytest.param((17, 128), 256, marks=pytest.mark.extra_checks, id="wide-rows"),
        pytest.param((4096, 8), 256, marks=pytest.mark.extra_checks, id="long-prefill"),
        # Qwen3-Next's default router selects 10 of 512 experts per token.
        pytest.param((16, 10), 512, id="qwen3-next-t16-top10"),
        # Exercise an odd batch size and an odd routing width together.
        pytest.param((23, 13), 512, id="odd-rows-t23-top13"),
        # Qwen3-30B-A3B routes each token to 8 of 128 experts.
        # Token counts below represent selected decode/prefill workloads.
        pytest.param((1, 8), 128, id="qwen3-30b-a3b-decode-t1-top8"),
        pytest.param((16, 8), 128, id="qwen3-30b-a3b-decode-t16-top8"),
        pytest.param((256, 8), 128, id="qwen3-30b-a3b-prefill-t256-top8"),
    ],
)
# Compare signed inputs and positive MoE routing weights while preserving FP32 output.
def test_l1_norm(shape, router_experts, dtype):
    from sgl_kernel_npu.operators.norm import l1_norm

    x = generate_test_data(shape, router_experts, dtype)
    executor = check_accuracy(
        l1_norm,
        args=(x,),
        # Select by input dtype; the comparison key describes the FP32 output.
        standard={"torch.float32": INPUT_STANDARDS[dtype]},
    )
    if executor.accuracy_checked:
        result = executor()
        assert result.shape == x.shape and result.dtype == torch.float32
    if shape[0] > 0:
        enable_perf = (
            dtype == torch.float32
            and router_experts is not None
            and shape in perf_shape
        )
        check_performance(executor, enable_perf=enable_perf)


def generate_zero_sum_data(width, dtype):
    x = torch.zeros((2, width), dtype=dtype)
    x[1, 0] = 1.0
    x[1, 1] = -1.0
    return x


def _zero_sum_classification(output):
    # Compare NaN and Inf positions and the sign of each infinity.
    inf = torch.isinf(output)
    return torch.isnan(output), inf, inf & torch.signbit(output)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize("width", [4, pytest.param(8, marks=pytest.mark.extra_checks)])
def test_l1_norm_zero_sum_classification(dtype, width):
    from sgl_kernel_npu.operators.norm import l1_norm

    x = generate_zero_sum_data(width, dtype)
    executor = check_accuracy(
        l1_norm, args=(x,), result_transform=_zero_sum_classification
    )
    check_performance(executor, enable_perf=False)
