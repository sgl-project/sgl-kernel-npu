"""Unit tests for Ascend 950 CCE 64-AIV SwiGLU and fused_gate_sigmoid_mul_add."""

import pytest
import torch

import sgl_kernel_npu  # noqa: F401
from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add, swiglu

pytestmark = pytest.mark.skipif(
    not (hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "swiglu_bf16")),
    reason="CCE MoE epilogue kernels not built on this host",
)


@pytest.mark.parametrize("shape", [(1, 2048), (4, 2048), (32, 2048), (64, 1024), (128, 4096)])
def test_cce_swiglu_matches_reference(shape):
    torch.manual_seed(11)
    x = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    out_cce = swiglu(x, impl="cce")
    out_ref = swiglu(x, impl="torch_native")
    torch.testing.assert_close(out_cce.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("rows", [1, 4, 8, 65])
@pytest.mark.parametrize("hidden_dim", [256, 2048, 4096])
def test_cce_fused_gate_sigmoid_mul_add_matches_reference(rows, hidden_dim):
    torch.manual_seed(22)
    h = torch.randn(rows, hidden_dim, dtype=torch.bfloat16, device="npu") * 0.2
    w = torch.randn(hidden_dim, dtype=torch.bfloat16, device="npu") * 0.2
    s = torch.randn(rows, hidden_dim, dtype=torch.bfloat16, device="npu")
    r_cce = torch.randn(rows, hidden_dim, dtype=torch.bfloat16, device="npu")
    r_ref = r_cce.clone()

    fused_gate_sigmoid_mul_add(h, w, s, r_cce, impl="cce")
    fused_gate_sigmoid_mul_add(h, w, s, r_ref, impl="torch_native")
    torch.testing.assert_close(r_cce.float(), r_ref.float(), atol=2e-2, rtol=2e-2)
