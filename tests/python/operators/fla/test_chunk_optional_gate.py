"""g=None must mean the same as a zero gate for the FLA chunk ports.

``chunk_fwd_o_npu`` and ``chunk_gated_delta_rule_fwd_h_npu`` accept ``g`` as
optional in their signatures, and both kernels compile with ``USE_G=False``
when it is absent. ``g=None`` therefore means "no decay", which is exactly
what an all-zero cumulative log decay produces — the ``g=None`` path can be
validated against the ``g=zeros`` path that already worked.

This is the g=None-versus-zero-gate comparison from PR #979's description,
turned into a regression test: if a gate load moves outside the ``USE_G``
block again, the separate Triton compilation failure in ``chunk_delta_h``
is caught here.
"""

import pytest

torch = pytest.importorskip("torch")

from sgl_kernel_npu.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h_npu
from sgl_kernel_npu.fla.chunk_o import chunk_fwd_o_npu

B, T, HG, H, K, V = 1, 64, 2, 2, 128, 128


def _inputs():
    torch.npu.manual_seed(42)
    q = torch.randn(B, T, HG, K, dtype=torch.bfloat16, device="npu") * 0.1
    k = torch.randn(B, T, HG, K, dtype=torch.bfloat16, device="npu") * 0.1
    v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device="npu") * 0.1
    # w: (B,T,H,K); u: (B,T,H,V) — the kernel consumes them via tl.dot;
    # finite random values are enough for the g=None vs g=zeros comparison.
    w = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="npu") * 0.1
    u = torch.randn(B, T, H, V, dtype=torch.bfloat16, device="npu") * 0.1
    return q, k, v, w, u


def _zero_gate_cumsum():
    return torch.zeros(B, T, H, dtype=torch.float32, device="npu").cumsum(-1)


def test_chunk_fwd_o_none_gate_equals_zero_gate():
    q, k, v, _, _ = _inputs()
    h = torch.zeros(B, 1, H, K, V, dtype=torch.bfloat16, device="npu")

    out_none = chunk_fwd_o_npu(q=q, k=k, v=v, h=h, g=None, cu_seqlens=None)
    out_zero = chunk_fwd_o_npu(q=q, k=k, v=v, h=h, g=_zero_gate_cumsum(), cu_seqlens=None)

    torch.testing.assert_close(out_none, out_zero)


def test_fwd_h_none_gate_equals_zero_gate():
    _, k, _, w, u = _inputs()
    g_zero = _zero_gate_cumsum()
    h0 = torch.zeros(B, H, K, V, dtype=torch.float32, device="npu")

    h_none, _, ht_none = chunk_gated_delta_rule_fwd_h_npu(
        k=k, w=w, u=u, g=None, initial_state=h0,
        output_final_state=True, cu_seqlens=None,
    )
    h_zero, _, ht_zero = chunk_gated_delta_rule_fwd_h_npu(
        k=k, w=w, u=u, g=g_zero, initial_state=h0,
        output_final_state=True, cu_seqlens=None,
    )

    torch.testing.assert_close(h_none, h_zero)
    torch.testing.assert_close(ht_none, ht_zero)


def test_none_gate_outputs_are_finite():
    q, k, v, w, u = _inputs()
    h = torch.zeros(B, 1, H, K, V, dtype=torch.bfloat16, device="npu")
    h0 = torch.zeros(B, H, K, V, dtype=torch.float32, device="npu")

    out = chunk_fwd_o_npu(q=q, k=k, v=v, h=h, g=None, cu_seqlens=None)
    assert torch.isfinite(out.float()).all()

    h_out, _, ht_out = chunk_gated_delta_rule_fwd_h_npu(
        k=k, w=w, u=u, g=None, initial_state=h0,
        output_final_state=True, cu_seqlens=None,
    )
    assert torch.isfinite(h_out.float()).all()
    assert torch.isfinite(ht_out.float()).all()
