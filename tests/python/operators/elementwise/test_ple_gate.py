import pytest
import torch
from sgl_kernel_npu.operators.elementwise.ple_gate import ple_gate
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

pytestmark = pytest.mark.skipif(
    get_hardware().generation is not Generation.ARCH22, reason="requires ARCH22"
)


@pytest.mark.parametrize("rows", [0, 1, 127, 128, 512])
def test_ple_gate(rows):
    torch.manual_seed(71)
    h = 2560

    def tensor(*shape):
        return (torch.randn(*shape) * 0.2).bfloat16().npu()

    key = tensor(rows, 4 * h + 8)[:, : 4 * h]
    hidden = tensor(rows, 4 * h)
    value = tensor(rows, h + 8)[:, :h]
    weights = [tensor(4 * h) for _ in range(3)]
    actual = ple_gate(key, value, hidden, *weights, 1e-6)
    expected = ple_gate(key, value, hidden, *weights, 1e-6, impl="torch_native")
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, atol=0.02, rtol=0.016)
