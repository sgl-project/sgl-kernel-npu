"""Tests for 5-in-1 fused GDN decode + gated RMSNorm CCE superkernel."""

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention.gdn import (
    can_run_fused_gdn_decode_rmsnorm,
    fused_gdn_decode_rmsnorm,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

_IS_ARCH35 = get_hardware().generation == Generation.ARCH35
_HAS_CCE = hasattr(torch.ops, "cce") and hasattr(
    torch.ops.cce, "fused_gdn_decode_rmsnorm"
)


@pytest.mark.skipif(
    not (_IS_ARCH35 and _HAS_CCE), reason="Requires Ascend 950 (arch35) CCE build"
)
@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("ssm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("nw_mode", ["shared_fp32", "shared_bf16", "per_head", "none"])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_gdn_decode_rmsnorm_accuracy(batch, ssm_dtype, nw_mode, activation, with_bias):
    torch.manual_seed(123)
    nk, nv, d = 16, 32, 128
    qkv_dim = (2 * nk + nv) * d
    qkvz_dim = qkv_dim + nv * d
    num_slots = batch + 4

    qkvz = torch.randn(batch, qkvz_dim, device="npu", dtype=torch.bfloat16) * 0.5
    ba = torch.randn(batch, 2 * nv, device="npu", dtype=torch.bfloat16) * 0.5
    cw_t = torch.randn(4, qkv_dim, device="npu", dtype=torch.bfloat16) * 0.25
    cs = torch.randn(num_slots, 3, qkv_dim, device="npu", dtype=torch.bfloat16) * 0.5
    ssm = torch.randn(num_slots, nv, d, d, device="npu", dtype=ssm_dtype) * 0.2
    idx = torch.arange(batch, device="npu", dtype=torch.int32)
    if batch >= 4:
        idx[-1] = -1  # exercise pad-slot skip
    a_log = torch.randn(nv, device="npu", dtype=torch.float32) * 0.3
    dt_bias = torch.randn(nv, device="npu", dtype=torch.bfloat16) * 0.3

    if nw_mode == "shared_fp32":
        nw = torch.randn(d, device="npu", dtype=torch.float32) * 0.5 + 1.0
    elif nw_mode == "shared_bf16":
        nw = torch.randn(d, device="npu", dtype=torch.bfloat16) * 0.5 + 1.0
    elif nw_mode == "per_head":
        nw = torch.randn(nv * d, device="npu", dtype=torch.bfloat16) * 0.5 + 1.0
    else:
        nw = None
    cb = (
        torch.randn(qkv_dim, device="npu", dtype=torch.bfloat16) * 0.1
        if with_bias
        else None
    )

    assert can_run_fused_gdn_decode_rmsnorm(
        qkvz, ba, cw_t, cs, ssm, idx, a_log, dt_bias, nw, nk, nv,
        activation=activation, conv_bias=cb,
    )
    cs_ref, ssm_ref = cs.clone(), ssm.clone()
    cs_cce, ssm_cce = cs.clone(), ssm.clone()

    out_ref = fused_gdn_decode_rmsnorm(
        qkvz, ba, cw_t, cs_ref, ssm_ref, idx, a_log, dt_bias, nw, nk, nv,
        activation=activation, conv_bias=cb, impl="torch_native",
    )
    out_cce = fused_gdn_decode_rmsnorm(
        qkvz, ba, cw_t, cs_cce, ssm_cce, idx, a_log, dt_bias, nw, nk, nv,
        activation=activation, conv_bias=cb, impl="cce",
    )

    assert torch.equal(cs_cce, cs_ref)
    torch.testing.assert_close(out_cce.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ssm_cce.float(), ssm_ref.float(), atol=2e-2, rtol=2e-2)
