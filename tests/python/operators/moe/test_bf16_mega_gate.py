import pytest
import torch

# MegaGate runs on one NPU. Restore the shared CLI and CSV fixture overridden
# by the distributed MoE tests in this directory.
from tests.python.conftest import configure_public_interface_test  # noqa: F401
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.deep_gemm import require_arch35, require_deep_gemm
from tests.python.utils.performance import check_performance

perf_shape = [(288, 5120, 384)]


def _by_expert(result):
    ids, weights = result
    ids, order = ids.sort(dim=-1)
    return ids, weights.gather(1, order)


def generate_data(shape, use_bias):
    tokens, hidden, experts = shape
    torch.npu.manual_seed(42)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    weight = torch.randn(experts, hidden, dtype=torch.bfloat16) / hidden**0.5
    bias = torch.randn(experts) if use_bias else None
    return x, weight, bias


@pytest.mark.parametrize("shape", [(1, 128, 32), *perf_shape])
@pytest.mark.parametrize("use_bias", [False, True])
def test_bf16_mega_gate(require_deep_gemm, shape, use_bias):
    from sgl_kernel_npu.operators.moe import bf16_mega_gate

    x, weight, bias = generate_data(shape, use_bias)
    executor = check_accuracy(
        bf16_mega_gate, args=(x, weight, 6, bias, 1.5), result_transform=_by_expert
    )
    check_performance(executor, enable_perf=shape in perf_shape and use_bias)


def test_gate_bias_only_affects_ranking(require_arch35):
    from sgl_kernel_npu.operators.moe import bf16_mega_gate

    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    w = torch.zeros(4, 128, dtype=torch.bfloat16)
    bias = torch.tensor([0.0, 3.0, 1.0, 2.0])
    ids, weights = bf16_mega_gate(x, w, 2, bias, 1.5, impl="torch_native")
    assert ids.sort().values.tolist() == [[1, 3]]
    torch.testing.assert_close(weights, torch.full_like(weights, 0.75))
