"""Unit tests for TileLang fused 3-in-1 GDN Decode + RMSNorm*gate(z) operator."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.attention.gdn import (
    can_run_fused_gdn_decode_rmsnorm,
    fused_gdn_decode_rmsnorm,
)
from sgl_kernel_npu.operators.utils.tilelang_utils import (
    tilelang_available_for_generation,
)

requires_tilelang = pytest.mark.skipif(
    not tilelang_available_for_generation(),
    reason="Requires generation-matching TileLang toolchain",
)


def _make_inputs(
    bs: int,
    nk: int,
    nv: int,
    d: int = 128,
    num_slots: int = 40,
    dt_bias_dtype=torch.bfloat16,
    norm_w_dtype=torch.bfloat16,
    cache_indices=None,
    seed: int = 42,
):
    torch.manual_seed(seed)
    qkv_dim = (2 * nk + nv) * d
    qkvz_dim = qkv_dim + nv * d
    qkvz = torch.randn((bs, qkvz_dim), dtype=torch.bfloat16, device="npu") * 0.5
    ba = torch.randn((bs, 2 * nv), dtype=torch.bfloat16, device="npu") * 0.5
    conv_w = torch.randn((4, qkv_dim), dtype=torch.bfloat16, device="npu") * 0.2
    conv_s = (
        torch.randn((num_slots, 3, qkv_dim), dtype=torch.bfloat16, device="npu") * 0.5
    )
    ssm_s = torch.randn((num_slots, nv, d, d), dtype=torch.bfloat16, device="npu") * 0.1
    a_log = torch.randn((nv,), dtype=torch.float32, device="npu") * 0.5
    dt_bias = torch.randn((nv,), dtype=dt_bias_dtype, device="npu") * 0.5
    norm_w = torch.randn((d,), dtype=norm_w_dtype, device="npu")
    if cache_indices is None:
        cache_indices = torch.arange(bs, dtype=torch.int32, device="npu")
    return qkvz, ba, conv_w, conv_s, ssm_s, cache_indices, a_log, dt_bias, norm_w


def _assert_close_outputs(
    y_tl,
    y_ref,
    cs_tl,
    cs_ref,
    ss_tl,
    ss_ref,
    rtol_out=1.6e-2,
    atol_out=2e-2,
    atol_ssm=2e-2,
):
    assert y_tl.shape == y_ref.shape and y_tl.dtype == y_ref.dtype
    assert torch.isfinite(y_tl).all(), "Non-finite values in output"
    assert torch.isfinite(ss_tl).all(), "Non-finite values in ssm_state"
    # ConvState shift is exact bitwise copy!
    assert torch.equal(
        cs_tl, cs_ref
    ), f"ConvState mismatch: max_abs={(cs_tl.float() - cs_ref.float()).abs().max().item()}"
    if y_tl.numel() > 0:
        cos_out = torch.nn.functional.cosine_similarity(
            y_tl.float().flatten(), y_ref.float().flatten(), dim=0
        ).item()
        assert cos_out > 0.9999, f"Output cosine too low: {cos_out}"
        torch.testing.assert_close(
            y_tl.float(), y_ref.float(), rtol=rtol_out, atol=atol_out
        )

        cos_ssm = torch.nn.functional.cosine_similarity(
            ss_tl.float().flatten(), ss_ref.float().flatten(), dim=0
        ).item()
        max_abs_ssm = (ss_tl.float() - ss_ref.float()).abs().max().item()
        assert cos_ssm > 0.9999, f"SSMState cosine too low: {cos_ssm}"
        assert max_abs_ssm <= atol_ssm, f"SSMState max_abs {max_abs_ssm} > {atol_ssm}"


@requires_tilelang
@pytest.mark.parametrize(
    "bs",
    [
        0,
        1,
        pytest.param(2, marks=pytest.mark.extra_checks),
        pytest.param(3, marks=pytest.mark.extra_checks),
        4,
        pytest.param(7, marks=pytest.mark.extra_checks),
        8,
        pytest.param(16, marks=pytest.mark.extra_checks),
        32,
    ],
)
def test_accuracy_vs_torch_native(bs):
    nk, nv, d = 16, 48, 128
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=max(40, bs + 4), seed=100 + bs
    )
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="torch_native",
    )

    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()
    y_tl = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_tl,
        ss_tl,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="tilelang",
    )
    _assert_close_outputs(y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref)


@pytest.mark.parametrize(
    "nk,nv",
    [
        (16, 48),
        pytest.param(8, 24, marks=pytest.mark.extra_checks),
        pytest.param(4, 12, marks=pytest.mark.extra_checks),
        pytest.param(2, 6, marks=pytest.mark.extra_checks),
        (16, 32),
        (8, 8),
    ],
)
def test_tp_head_configurations(nk, nv):
    bs, d = 5, 128
    cidx = torch.tensor([11, 2, 19, 0, 7], dtype=torch.int32, device="npu")
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=24, cache_indices=cidx, seed=200 + nk * 10 + nv
    )
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="torch_native",
    )
    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()
    y_tl = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_tl,
        ss_tl,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="auto",
    )
    _assert_close_outputs(y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref)


@requires_tilelang
@pytest.mark.parametrize(
    "dt_bias_dtype,norm_w_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        pytest.param(torch.float32, torch.bfloat16, marks=pytest.mark.extra_checks),
        pytest.param(torch.bfloat16, torch.float32, marks=pytest.mark.extra_checks),
        (torch.float32, torch.float32),
    ],
)
def test_weight_dtypes(dt_bias_dtype, norm_w_dtype):
    nk, nv, d, bs = 16, 48, 128, 4
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, dt_bias_dtype=dt_bias_dtype, norm_w_dtype=norm_w_dtype, seed=303
    )
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="torch_native",
    )
    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()
    y_tl = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_tl,
        ss_tl,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="tilelang",
    )
    _assert_close_outputs(y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref)


@requires_tilelang
def test_padding_slots_and_non_active_isolation():
    nk, nv, d, bs = 16, 48, 128, 6
    # Mix valid slots, -1 padding slots, and untouched sentinel slots.
    cidx = torch.tensor([3, -1, 12, -1, 0, -1], dtype=torch.int32, device="npu")
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=16, cache_indices=cidx, seed=404
    )
    # Inject NaN into padding rows of qkvz/ba to prove padding rows never leak NaN!
    qkvz[1].fill_(float("nan"))
    qkvz[3].fill_(float("inf"))
    ba[5].fill_(float("nan"))

    cs_orig, ss_orig = conv_s.clone(), ssm_s.clone()
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="torch_native",
    )
    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()
    y_tl = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_tl,
        ss_tl,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="tilelang",
    )
    _assert_close_outputs(y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref)
    # Padded rows must be exact 0.0
    for pad_r in (1, 3, 5):
        assert torch.all(y_tl[pad_r] == 0), f"Padding row {pad_r} not zeroed"
    # Untouched slots must be bitwise identical to initial state
    active = {0, 3, 12}
    for s in range(16):
        if s not in active:
            assert torch.equal(cs_tl[s], cs_orig[s])
            assert torch.equal(ss_tl[s], ss_orig[s])


@requires_tilelang
def test_multistep_recurrence_parity():
    nk, nv, d, bs = 16, 48, 128, 4
    cidx = torch.tensor([5, 1, 9, 2], dtype=torch.int32, device="npu")
    _, _, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=12, cache_indices=cidx, seed=505
    )
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()

    qkv_dim = (2 * nk + nv) * d
    qkvz_dim = qkv_dim + nv * d
    for step in range(8):
        torch.manual_seed(600 + step)
        qkvz = torch.randn((bs, qkvz_dim), dtype=torch.bfloat16, device="npu") * 0.4
        ba = torch.randn((bs, 2 * nv), dtype=torch.bfloat16, device="npu") * 0.4
        y_ref = fused_gdn_decode_rmsnorm(
            qkvz,
            ba,
            conv_w,
            cs_ref,
            ss_ref,
            cidx,
            a_log,
            dt_b,
            norm_w,
            nk,
            nv,
            impl="torch_native",
        )
        y_tl = fused_gdn_decode_rmsnorm(
            qkvz,
            ba,
            conv_w,
            cs_tl,
            ss_tl,
            cidx,
            a_log,
            dt_b,
            norm_w,
            nk,
            nv,
            impl="tilelang",
        )
        _assert_close_outputs(
            y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref, atol_out=5e-2, atol_ssm=3e-2
        )


@requires_tilelang
@pytest.mark.parametrize(
    "activation",
    [
        "silu",
        pytest.param("swish", marks=pytest.mark.extra_checks),
        "sigmoid",
    ],
)
def test_output_gate_activations(activation):
    nk, nv, d, bs = 16, 48, 128, 8
    cidx = torch.tensor([0, 3, -1, 6, 2, -1, 7, 1], dtype=torch.int32, device="npu")
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=16, cache_indices=cidx, seed=909
    )
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        activation=activation,
        impl="torch_native",
    )
    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()
    y_tl = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_tl,
        ss_tl,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        activation=activation,
        impl="tilelang",
    )
    _assert_close_outputs(y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref)


@requires_tilelang
def test_npugraph_capture_and_replay():
    nk, nv, d, bs = 16, 48, 128, 8
    cidx = torch.tensor([0, 3, -1, 6, 2, -1, 7, 1], dtype=torch.int32, device="npu")
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=16, cache_indices=cidx, seed=707
    )

    # Warmup compile before graph capture
    cs_w, ss_w = conv_s.clone(), ssm_s.clone()
    _ = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_w,
        ss_w,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="tilelang",
    )
    torch.npu.synchronize()

    # Static buffers for NPUGraph capture
    s_qkvz = qkvz.clone()
    s_ba = ba.clone()
    s_cidx = cidx.clone()
    s_cs = conv_s.clone()
    s_ss = ssm_s.clone()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        s_out = fused_gdn_decode_rmsnorm(
            s_qkvz,
            s_ba,
            conv_w,
            s_cs,
            s_ss,
            s_cidx,
            a_log,
            dt_b,
            norm_w,
            nk,
            nv,
            impl="tilelang",
        )
    torch.npu.synchronize()

    # Reset state & replay twice with mutated inputs and mutated cache_indices!
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    s_cs.copy_(conv_s)
    s_ss.copy_(ssm_s)
    for step, new_slots in enumerate(
        [
            [4, 1, -1, 9, 0, -1, 11, 2],
            [4, 1, 13, 9, -1, 8, 11, 2],
        ]
    ):
        torch.manual_seed(800 + step)
        s_qkvz.normal_(0, 0.4)
        s_ba.normal_(0, 0.4)
        s_cidx.copy_(torch.tensor(new_slots, dtype=torch.int32, device="npu"))

        y_ref = fused_gdn_decode_rmsnorm(
            s_qkvz,
            s_ba,
            conv_w,
            cs_ref,
            ss_ref,
            s_cidx,
            a_log,
            dt_b,
            norm_w,
            nk,
            nv,
            impl="torch_native",
        )
        g.replay()
        torch.npu.synchronize()
        _assert_close_outputs(
            s_out, y_ref, s_cs, cs_ref, s_ss, ss_ref, atol_out=4e-2, atol_ssm=3e-2
        )


def test_can_run_metadata_guard():
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        4, 16, 48, 128, seed=999
    )
    assert can_run_fused_gdn_decode_rmsnorm(
        qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w, 16, 48
    )
    assert not can_run_fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        conv_s,
        ssm_s,
        cidx,
        a_log,
        dt_b,
        norm_w,
        16,
        48,
        activation="gelu",
    )
    assert not can_run_fused_gdn_decode_rmsnorm(
        qkvz.float(), ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w, 16, 48
    )


@requires_tilelang
@pytest.mark.parametrize(
    "ssm_dtype,win_len,use_bias,apply_norm",
    [
        (torch.float32, 3, False, True),
        (torch.bfloat16, 5, True, True),
        (torch.float32, 4, True, False),
    ],
)
def test_decode_extended_scenarios(ssm_dtype, win_len, use_bias, apply_norm):
    nk, nv, d, bs = 16, 32, 128, 4
    qkv_dim = (2 * nk + nv) * d
    qkvz, ba, conv_w, _, _, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=16, seed=777 + win_len
    )
    conv_s = (
        torch.randn((16, win_len, qkv_dim), dtype=torch.bfloat16, device="npu") * 0.5
    )
    ssm_s = torch.randn((16, nv, d, d), dtype=ssm_dtype, device="npu") * 0.1
    conv_bias = (
        torch.randn((qkv_dim,), dtype=torch.bfloat16, device="npu") * 0.2
        if use_bias
        else None
    )
    nw = norm_w if apply_norm else None
    qkv_in = qkvz if apply_norm else qkvz[:, :qkv_dim].contiguous()

    assert can_run_fused_gdn_decode_rmsnorm(
        qkv_in,
        ba,
        conv_w,
        conv_s,
        ssm_s,
        cidx,
        a_log,
        dt_b,
        nw,
        nk,
        nv,
        conv_bias=conv_bias,
    )
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkv_in,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        nw,
        nk,
        nv,
        conv_bias=conv_bias,
        impl="torch_native",
    )
    cs_tl, ss_tl = conv_s.clone(), ssm_s.clone()
    y_tl = fused_gdn_decode_rmsnorm(
        qkv_in,
        ba,
        conv_w,
        cs_tl,
        ss_tl,
        cidx,
        a_log,
        dt_b,
        nw,
        nk,
        nv,
        conv_bias=conv_bias,
        impl="tilelang",
    )
    _assert_close_outputs(y_tl, y_ref, cs_tl, cs_ref, ss_tl, ss_ref)


def test_torch_native_reference_invariants(monkeypatch):
    """Verify torch_native reference and auto fallback run cleanly without TileLang."""
    nk, nv, d, bs = 4, 8, 128, 4
    qkv_dim = (2 * nk + nv) * d
    cidx = torch.tensor([1, -1, 4, -1], dtype=torch.int32, device="npu")
    qkvz, ba, conv_w, conv_s, ssm_s, cidx, a_log, dt_b, norm_w = _make_inputs(
        bs, nk, nv, d, num_slots=8, cache_indices=cidx, seed=1234
    )
    qkvz[1].fill_(float("nan"))
    ba[3].fill_(float("inf"))

    cs_orig, ss_orig = conv_s.clone(), ssm_s.clone()
    cs_ref, ss_ref = conv_s.clone(), ssm_s.clone()
    y_ref = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_ref,
        ss_ref,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="torch_native",
    )
    assert y_ref.shape == (bs, nv * d) and y_ref.dtype == torch.bfloat16
    assert torch.isfinite(y_ref).all()
    assert torch.all(y_ref[1] == 0) and torch.all(y_ref[3] == 0)
    for slot in (0, 2, 3, 5, 6, 7):
        assert torch.equal(cs_ref[slot], cs_orig[slot])
        assert torch.equal(ss_ref[slot], ss_orig[slot])

    # Kill switch SGL_NPU_DISABLE_FUSED_GDN_DECODE=1 must fall back to torch_native.
    monkeypatch.setenv("SGL_NPU_DISABLE_FUSED_GDN_DECODE", "1")
    cs_auto, ss_auto = conv_s.clone(), ssm_s.clone()
    y_auto = fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_w,
        cs_auto,
        ss_auto,
        cidx,
        a_log,
        dt_b,
        norm_w,
        nk,
        nv,
        impl="auto",
    )
    assert torch.equal(y_auto, y_ref)
    assert torch.equal(cs_auto, cs_ref)
    assert torch.equal(ss_auto, ss_ref)

    # norm_weight=None accepts packed [Q | K | V] without Z and optional conv_bias.
    conv_bias = torch.randn((qkv_dim,), dtype=torch.bfloat16, device="npu") * 0.1
    cs_nb, ss_nb = conv_s.clone(), ssm_s.float().clone()
    y_raw = fused_gdn_decode_rmsnorm(
        qkvz[:, :qkv_dim].contiguous(),
        ba,
        conv_w,
        cs_nb,
        ss_nb,
        cidx,
        a_log,
        dt_b,
        None,
        nk,
        nv,
        conv_bias=conv_bias,
        impl="torch_native",
    )
    assert y_raw.shape == (bs, nv * d) and torch.isfinite(y_raw).all()
    assert torch.all(y_raw[1] == 0) and torch.all(y_raw[3] == 0)
