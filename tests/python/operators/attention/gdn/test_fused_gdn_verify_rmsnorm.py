"""Unit tests for TileLang fused 3-in-1 GDN Verify+RMSNorm and all-layer Commit operators."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.attention.gdn import (
    can_run_fused_gdn_verify_rmsnorm,
    create_gdn_verify_workspace,
    fused_gdn_commit,
    fused_gdn_decode_rmsnorm,
    fused_gdn_verify_rmsnorm,
)
from sgl_kernel_npu.operators.utils.tilelang_utils import (
    tilelang_available_for_generation,
)

requires_tilelang = pytest.mark.skipif(
    not tilelang_available_for_generation(),
    reason="Requires generation-matching TileLang toolchain",
)


def _make_verify_inputs(
    B: int,
    k_ver: int,
    nk: int,
    nv: int,
    d: int = 128,
    num_slots: int = 40,
    alog_dtype=torch.float32,
    dt_bias_dtype=torch.bfloat16,
    norm_w_dtype=torch.bfloat16,
    seed: int = 42,
):
    torch.manual_seed(seed)
    qkv_dim = (2 * nk + nv) * d
    qkvz_dim = qkv_dim + nv * d
    win_len = k_ver + 2
    dev = "npu"
    qkvz = torch.randn((B * k_ver, qkvz_dim), dtype=torch.bfloat16, device=dev) * 0.35
    ba = torch.randn((B * k_ver, 2 * nv), dtype=torch.bfloat16, device=dev) * 0.35
    conv_w = torch.randn((4, qkv_dim), dtype=torch.bfloat16, device=dev) * 0.25
    conv_s = (
        torch.randn((num_slots, win_len, qkv_dim), dtype=torch.bfloat16, device=dev)
        * 0.4
    )
    ssm_s = torch.randn((num_slots, nv, d, d), dtype=torch.bfloat16, device=dev) * 0.1
    a_log = (torch.randn((nv,), dtype=torch.float32, device=dev) * 0.5 - 1.5).to(
        alog_dtype
    )
    dt_bias = (torch.randn((nv,), dtype=torch.float32, device=dev) * 0.4).to(
        dt_bias_dtype
    )
    norm_w = (torch.randn((d,), dtype=torch.float32, device=dev) * 0.5 + 1.0).to(
        norm_w_dtype
    )
    cidx = torch.arange(B, dtype=torch.int32, device=dev)
    qsl = torch.arange(0, (B + 1) * k_ver, k_ver, dtype=torch.int32, device=dev)
    return qkvz, ba, conv_w, conv_s, ssm_s, a_log, dt_bias, norm_w, cidx, qsl


def _assert_close(
    a: torch.Tensor, b: torch.Tensor, cos_min: float = 0.9999, max_abs: float = 0.05
):
    af, bf = a.float().flatten(), b.float().flatten()
    if af.numel() == 0:
        assert bf.numel() == 0
        return
    if bf.abs().max().item() > 1e-4:
        cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
        assert cos >= cos_min, f"cosine similarity {cos:.6f} < {cos_min}"
    diff = (af - bf).abs().max().item()
    assert diff <= max_abs, f"max_abs {diff:.6f} > {max_abs}"


@requires_tilelang
@pytest.mark.parametrize(
    "B",
    [
        0,
        1,
        pytest.param(2, marks=pytest.mark.extra_checks),
        4,
        pytest.param(8, marks=pytest.mark.extra_checks),
        pytest.param(16, marks=pytest.mark.extra_checks),
        32,
    ],
)
def test_verify_rmsnorm_batch_sizes(B):
    nk, nv, d, k_ver = 16, 48, 128, 4
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d
    )
    ws_tl = create_gdn_verify_workspace()
    ws_ref = create_gdn_verify_workspace()
    if B > 0:
        ws_tl.ensure_allocated(
            num_layers=2,
            min_bs=max(B, 4),
            k_ver=k_ver,
            nk=nk,
            nv=nv,
            head_dim=d,
            device=qkvz.device,
        )
        ws_ref.ensure_allocated(
            num_layers=2,
            min_bs=max(B, 4),
            k_ver=k_ver,
            nk=nk,
            nv=nv,
            head_dim=d,
            device=qkvz.device,
        )

    cs_tl = cs.clone()
    cs_ref = cs.clone()
    out_tl, rk_tl, rv_tl, rg_tl = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_tl,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=ws_tl if B > 0 else None,
        linear_layer_idx=1,
        impl="tilelang",
    )
    out_ref, rk_ref, rv_ref, rg_ref = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=ws_ref if B > 0 else None,
        linear_layer_idx=1,
        impl="torch_native",
    )
    assert out_tl.shape == (B * k_ver, nv * d)
    assert torch.equal(cs_tl, cs_ref)
    _assert_close(out_tl, out_ref, cos_min=0.9999, max_abs=0.04)
    _assert_close(rk_tl, rk_ref, cos_min=0.99995, max_abs=0.01)
    _assert_close(rv_tl, rv_ref, cos_min=0.9999, max_abs=0.02)
    _assert_close(rg_tl, rg_ref, cos_min=0.99999, max_abs=1e-4)


@requires_tilelang
@pytest.mark.parametrize(
    "k_ver",
    [
        pytest.param(2, marks=pytest.mark.extra_checks),
        pytest.param(3, marks=pytest.mark.extra_checks),
        4,
    ],
)
@pytest.mark.parametrize(
    "nk,nv",
    [
        (16, 48),
        pytest.param(8, 24, marks=pytest.mark.extra_checks),
        pytest.param(4, 16, marks=pytest.mark.extra_checks),
        (8, 8),
    ],
)
def test_verify_rmsnorm_shapes_and_kver(k_ver, nk, nv):
    B, d = 4, 128
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d, seed=100 + k_ver + nv
    )
    cs_tl, cs_ref = cs.clone(), cs.clone()
    out_tl, rk_tl, rv_tl, rg_tl = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_tl,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=None,
        workspace=None,
        impl="tilelang",
    )
    out_ref, rk_ref, rv_ref, rg_ref = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=None,
        workspace=None,
        impl="torch_native",
    )
    assert torch.equal(cs_tl, cs_ref)
    _assert_close(out_tl, out_ref, cos_min=0.9998, max_abs=0.06)
    _assert_close(rk_tl, rk_ref, cos_min=0.99995, max_abs=0.01)
    _assert_close(rv_tl, rv_ref, cos_min=0.9998, max_abs=0.03)
    _assert_close(rg_tl, rg_ref, cos_min=0.99999, max_abs=1e-4)


def test_verify_rmsnorm_kver8_auto_fallback():
    B, nk, nv, d, k_ver = 4, 16, 48, 128, 8
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d, seed=888
    )
    cs_auto, cs_ref = cs.clone(), cs.clone()
    out_auto, rk_auto, rv_auto, rg_auto = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_auto,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=None,
        impl="auto",
    )
    out_ref, rk_ref, rv_ref, rg_ref = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=None,
        impl="torch_native",
    )
    assert torch.equal(cs_auto, cs_ref)
    _assert_close(out_auto, out_ref, cos_min=0.9998, max_abs=0.06)
    _assert_close(rk_auto, rk_ref, cos_min=0.99995, max_abs=0.01)
    _assert_close(rv_auto, rv_ref, cos_min=0.9998, max_abs=0.03)
    _assert_close(rg_auto, rg_ref, cos_min=0.99999, max_abs=1e-4)


@pytest.mark.parametrize(
    "activation",
    [
        "silu",
        pytest.param("swish", marks=pytest.mark.extra_checks),
        "sigmoid",
    ],
)
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_verify_rmsnorm_activations_and_dtypes(activation, w_dtype):
    B, nk, nv, d, k_ver = 4, 8, 24, 128, 4
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B,
        k_ver,
        nk,
        nv,
        d,
        alog_dtype=w_dtype,
        dt_bias_dtype=w_dtype,
        norm_w_dtype=w_dtype,
    )
    cs_tl, cs_ref = cs.clone(), cs.clone()
    out_tl, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_tl,
        a_log,
        dtb,
        ssm,
        cidx.to(torch.int64),
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        activation=activation,
        query_start_loc=qsl.to(torch.int64),
        impl="auto",
    )
    out_ref, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        activation=activation,
        query_start_loc=qsl,
        impl="torch_native",
    )
    assert torch.equal(cs_tl, cs_ref)
    _assert_close(out_tl, out_ref, cos_min=0.9999, max_abs=0.04)


@requires_tilelang
def test_verify_rmsnorm_padding_nan_isolation_and_empty_qsl():
    B, nk, nv, d, k_ver = 6, 16, 48, 128, 4
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d
    )
    cidx = torch.tensor([0, -1, 3, 5, -1, 7], dtype=torch.int32, device="npu")
    # Also mark batch 3 empty via QSL[4] == QSL[3]!
    qsl = torch.tensor([0, 4, 8, 12, 12, 20, 24], dtype=torch.int32, device="npu")
    # Poison padded/empty rows with NaN and Inf!
    for bad_b in (1, 3, 4):
        qkvz[bad_b * k_ver : (bad_b + 1) * k_ver] = float("nan")
        ba[bad_b * k_ver : (bad_b + 1) * k_ver] = float("inf")

    cs_tl, cs_ref = cs.clone(), cs.clone()
    out_tl, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_tl,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        impl="tilelang",
    )
    out_ref, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        impl="torch_native",
    )
    assert not torch.isnan(out_tl).any() and not torch.isinf(out_tl).any()
    for bad_b in (1, 3, 4):
        assert (out_tl[bad_b * k_ver : (bad_b + 1) * k_ver] == 0).all()
    # Slot 5 (batch 3, empty QSL) must be untouched!
    assert torch.equal(cs_tl[5], cs[5])
    assert torch.equal(cs_tl, cs_ref)
    _assert_close(out_tl, out_ref, cos_min=0.9999, max_abs=0.04)


@requires_tilelang
@pytest.mark.parametrize(
    "k_ver",
    [
        pytest.param(1, marks=pytest.mark.extra_checks),
        pytest.param(2, marks=pytest.mark.extra_checks),
        4,
        pytest.param(8, marks=pytest.mark.extra_checks),
        12,
        pytest.param(16, marks=pytest.mark.extra_checks),
    ],
)
@pytest.mark.parametrize("has_track", [False, True])
def test_commit_tilelang_vs_ref(k_ver, has_track):
    NL, B, nk, nv, d = 4, 6, 8, 24, 128
    torch.manual_seed(77 + k_ver + int(has_track))
    ssm0 = torch.randn((NL, 20, nv, d, d), dtype=torch.bfloat16, device="npu") * 0.2
    rk = (
        torch.randn((NL, B + 2, k_ver, nk, d), dtype=torch.bfloat16, device="npu") * 0.2
    )
    rv = (
        torch.randn((NL, B + 2, k_ver, nv, d), dtype=torch.bfloat16, device="npu") * 0.2
    )
    rg = (
        -torch.rand((NL, B + 2, k_ver, nv), dtype=torch.float32, device="npu").cumsum(
            dim=2
        )
        * 0.25
    )
    dst = torch.tensor([0, 2, -1, 5, 7, 9], dtype=torch.int64, device="npu")
    lst = torch.tensor(
        [0, min(2, k_ver - 1), k_ver - 1, k_ver - 1, -1, min(1, k_ver - 1)],
        dtype=torch.int64,
        device="npu",
    )
    tsl = (
        torch.tensor([10, -1, 11, 12, 13, 14], dtype=torch.int64, device="npu")
        if has_track
        else None
    )
    tst = (
        torch.tensor(
            [0, 0, 0, min(1, k_ver - 1), 0, 0], dtype=torch.int64, device="npu"
        )
        if has_track
        else None
    )

    s_ref = ssm0.clone()
    fused_gdn_commit(
        s_ref,
        rk,
        rv,
        rg,
        dst,
        lst,
        track_slots=tsl,
        track_steps=tst,
        impl="torch_native",
    )
    s_tl = ssm0.clone()
    fused_gdn_commit(
        s_tl, rk, rv, rg, dst, lst, track_slots=tsl, track_steps=tst, impl="tilelang"
    )

    err_tl = (s_tl.float() - s_ref.float()).abs().max().item()
    assert err_tl <= 0.01, f"TileLang commit max_abs {err_tl} > 0.01"
    # Untouched slot (slot 1 and slot 7 where last_step=-1) must remain bitwise unchanged!
    assert torch.equal(s_tl[:, 1], ssm0[:, 1])
    assert torch.equal(s_tl[:, 7], ssm0[:, 7])


@requires_tilelang
def test_end_to_end_verify_plus_commit_matches_sequential_decode():
    """Core mathematical invariant: Verify(k_ver=4) + Commit(last_step=m) == (m+1) steps of GDN Decode!"""
    B, nk, nv, d, k_ver = 4, 16, 48, 128, 4
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d, seed=2026
    )

    # Path A: TileLang Verify + TileLang Commit with varied accepted steps [0, 1, 2, 3] + Radix track!
    ws = create_gdn_verify_workspace()
    ws.ensure_allocated(
        num_layers=1, min_bs=B, k_ver=k_ver, nk=nk, nv=nv, head_dim=d, device="npu"
    )
    cs_ver = cs.clone()
    ssm_ver = ssm.unsqueeze(0).clone()  # [1, NS, NV, D, D]
    out_ver, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ver,
        a_log,
        dtb,
        ssm_ver[0],
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=ws,
        linear_layer_idx=0,
        impl="tilelang",
    )
    last_steps = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="npu")
    track_slots = torch.tensor([10, 11, 12, 13], dtype=torch.int32, device="npu")
    track_steps = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device="npu")
    fused_gdn_commit(
        ssm_ver,
        ws.rec_k_all,
        ws.rec_v_all,
        ws.rec_g_all,
        cidx,
        last_steps,
        track_slots=track_slots,
        track_steps=track_steps,
        impl="tilelang",
    )

    # Path B: Step-by-step single-token GDN Decode for t = 0..k_ver-1!
    cs_dec = cs[:, -3:, :].clone()
    ssm_dec = ssm.clone()
    dec_outs = []
    ssm_hist = []
    for t in range(k_ver):
        # Gather step t for each batch item b: token index b*k_ver + t
        idx_t = torch.arange(B, device="npu") * k_ver + t
        y_t = fused_gdn_decode_rmsnorm(
            qkvz[idx_t].contiguous(),
            ba[idx_t].contiguous(),
            cw,
            cs_dec,
            ssm_dec,
            cidx,
            a_log,
            dtb,
            nw,
            num_k_heads=nk,
            num_v_heads=nv,
            impl="tilelang",
        )
        dec_outs.append(y_t)
        ssm_hist.append(ssm_dec.clone())

    out_dec = torch.stack(dec_outs, dim=1).reshape(B * k_ver, nv * d)
    _assert_close(out_ver, out_dec, cos_min=0.9999, max_abs=0.04)
    for b in range(B):
        m = int(last_steps[b].item())
        _assert_close(ssm_ver[0, b], ssm_hist[m][b], cos_min=0.9999, max_abs=0.02)
        tm = int(track_steps[b].item())
        ts = int(track_slots[b].item())
        _assert_close(ssm_ver[0, ts], ssm_hist[tm][b], cos_min=0.9999, max_abs=0.02)


@requires_tilelang
def test_verify_rmsnorm_npugraph_capture_and_replay():
    B, nk, nv, d, k_ver = 4, 16, 48, 128, 4
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d, seed=314
    )
    ws = create_gdn_verify_workspace()
    ws.ensure_allocated(
        num_layers=1, min_bs=B, k_ver=k_ver, nk=nk, nv=nv, head_dim=d, device="npu"
    )

    # Warmup compile outside graph
    cs_w = cs.clone()
    fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_w,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=ws,
        linear_layer_idx=0,
        impl="tilelang",
    )
    torch.npu.synchronize()

    # Capture graph on static tensors
    g_qkvz = qkvz.clone()
    g_ba = ba.clone()
    g_cs = cs.clone()
    g_ssm = ssm.clone()
    g_cidx = cidx.clone()
    g_qsl = qsl.clone()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_out, g_rk, g_rv, g_rg = fused_gdn_verify_rmsnorm(
            g_qkvz,
            g_ba,
            cw,
            g_cs,
            a_log,
            dtb,
            g_ssm,
            g_cidx,
            nw,
            batch_size=B,
            k_ver=k_ver,
            num_k_heads=nk,
            num_v_heads=nv,
            head_dim=d,
            query_start_loc=g_qsl,
            workspace=ws,
            linear_layer_idx=0,
            impl="tilelang",
        )
    torch.npu.synchronize()

    # Replay twice with fresh inputs and compare against eager!
    for step in range(2):
        q2, b2, _, cs2, ssm2, _, _, _, _, _ = _make_verify_inputs(
            B, k_ver, nk, nv, d, seed=500 + step
        )
        cidx2 = torch.tensor([3, 1, -1, 0], dtype=torch.int32, device="npu")
        g_qkvz.copy_(q2)
        g_ba.copy_(b2)
        g_cs.copy_(cs2)
        g_ssm.copy_(ssm2)
        g_cidx.copy_(cidx2)
        graph.replay()
        torch.npu.synchronize()

        cs_eag = cs2.clone()
        e_out, e_rk, e_rv, e_rg = fused_gdn_verify_rmsnorm(
            q2,
            b2,
            cw,
            cs_eag,
            a_log,
            dtb,
            ssm2,
            cidx2,
            nw,
            batch_size=B,
            k_ver=k_ver,
            num_k_heads=nk,
            num_v_heads=nv,
            head_dim=d,
            query_start_loc=qsl,
            workspace=None,
            impl="tilelang",
        )
        assert torch.equal(g_out, e_out)
        assert torch.equal(g_cs, cs_eag)
        valid = cidx2 >= 0
        assert torch.equal(g_rk[valid], e_rk[valid])
        assert torch.equal(g_rv[valid], e_rv[valid])
        assert torch.equal(g_rg[valid], e_rg[valid])


@requires_tilelang
def test_commit_auto_kill_switch(monkeypatch):
    NL, B, nk, nv, d, k_ver = 2, 2, 8, 24, 128, 4
    ssm0 = torch.randn((NL, 4, nv, d, d), dtype=torch.bfloat16, device="npu") * 0.2
    rk = torch.randn((NL, B, k_ver, nk, d), dtype=torch.bfloat16, device="npu") * 0.2
    rv = torch.randn((NL, B, k_ver, nv, d), dtype=torch.bfloat16, device="npu") * 0.2
    rg = (
        -torch.rand((NL, B, k_ver, nv), dtype=torch.float32, device="npu").cumsum(dim=2)
        * 0.2
    )
    dst = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    lst = torch.tensor([3, 2], dtype=torch.int32, device="npu")

    s_ref = ssm0.clone()
    fused_gdn_commit(s_ref, rk, rv, rg, dst, lst, impl="torch_native")

    monkeypatch.setenv("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "1")
    s_off = ssm0.clone()
    fused_gdn_commit(s_off, rk, rv, rg, dst, lst, impl="auto")
    assert torch.equal(s_off, s_ref)

    monkeypatch.setenv("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0")
    monkeypatch.setenv("SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG", "1")
    s_commit_off = ssm0.clone()
    fused_gdn_commit(s_commit_off, rk, rv, rg, dst, lst, impl="auto")
    assert torch.equal(s_commit_off, s_ref)

    monkeypatch.setenv("SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG", "0")
    s_on = ssm0.clone()
    fused_gdn_commit(s_on, rk, rv, rg, dst, lst, impl="auto")
    s_tl = ssm0.clone()
    fused_gdn_commit(s_tl, rk, rv, rg, dst, lst, impl="tilelang")
    assert torch.equal(s_on, s_tl)


@requires_tilelang
@pytest.mark.parametrize(
    "nk,nv,k_ver,ssm_dtype,use_bias,apply_norm",
    [
        (16, 32, 8, torch.bfloat16, False, True),
        (16, 32, 16, torch.bfloat16, False, True),
        (16, 32, 4, torch.float32, True, True),
        (4, 32, 8, torch.float32, True, False),
    ],
)
def test_verify_and_commit_extended_scenarios(
    nk, nv, k_ver, ssm_dtype, use_bias, apply_norm
):
    B, d = 4, 128
    qkv_dim = (2 * nk + nv) * d
    qkvz, ba, cw, cs, _, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d, seed=888 + k_ver + nv
    )
    ssm = torch.randn((40, nv, d, d), dtype=ssm_dtype, device="npu") * 0.1
    cb = (
        torch.randn((qkv_dim,), dtype=torch.bfloat16, device="npu") * 0.2
        if use_bias
        else None
    )
    qkv_in = qkvz if apply_norm else qkvz[:, :qkv_dim].contiguous()
    nw_in = nw if apply_norm else None

    cs_tl, cs_ref = cs.clone(), cs.clone()
    out_tl, rk_tl, rv_tl, rg_tl = fused_gdn_verify_rmsnorm(
        qkv_in,
        ba,
        cw,
        cs_tl,
        a_log,
        dtb,
        ssm,
        cidx,
        nw_in,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        conv_bias=cb,
        impl="tilelang",
    )
    out_ref, rk_ref, rv_ref, rg_ref = fused_gdn_verify_rmsnorm(
        qkv_in,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw_in,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        conv_bias=cb,
        impl="torch_native",
    )
    assert torch.equal(cs_tl, cs_ref)
    _assert_close(out_tl, out_ref, cos_min=0.9998, max_abs=0.05)
    _assert_close(rk_tl, rk_ref, cos_min=0.9999, max_abs=0.02)
    _assert_close(rv_tl, rv_ref, cos_min=0.9998, max_abs=0.03)
    _assert_close(rg_tl, rg_ref, cos_min=0.99999, max_abs=1e-4)

    # Also verify FP32/BF16 commit with matching k_ver & G!
    ssm_all0 = ssm.unsqueeze(0).clone()
    dst = cidx.to(torch.int64)
    lst = torch.full((B,), k_ver - 1, dtype=torch.int64, device="npu")
    s_tl = ssm_all0.clone()
    s_ref = ssm_all0.clone()
    fused_gdn_commit(
        s_tl,
        rk_tl.unsqueeze(0),
        rv_tl.unsqueeze(0),
        rg_tl.unsqueeze(0),
        dst,
        lst,
        impl="tilelang",
    )
    fused_gdn_commit(
        s_ref,
        rk_tl.unsqueeze(0),
        rv_tl.unsqueeze(0),
        rg_tl.unsqueeze(0),
        dst,
        lst,
        impl="torch_native",
    )
    _assert_close(s_tl, s_ref, cos_min=0.9999, max_abs=0.02)


def test_fused_gdn_verify_fp32_k16_falls_back_cleanly():
    """FP32 SSM with k_ver > 8 exceeds UB; guard must reject it and auto must fall back."""
    B, k_ver, nk, nv, d = 2, 16, 4, 8, 128
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, cidx, qsl = _make_verify_inputs(
        B, k_ver, nk, nv, d=d, seed=99
    )
    ssm = ssm.to(torch.float32)
    assert not can_run_fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
    )
    cs_auto, cs_ref = cs.clone(), cs.clone()
    out_auto, rk_auto, rv_auto, rg_auto = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_auto,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=None,
        impl="auto",
    )
    out_ref, rk_ref, rv_ref, rg_ref = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ref,
        a_log,
        dtb,
        ssm,
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=None,
        impl="torch_native",
    )
    assert torch.equal(cs_auto, cs_ref)
    assert torch.equal(out_auto, out_ref)
    assert torch.equal(rk_auto, rk_ref)
    assert torch.equal(rv_auto, rv_ref)
    assert torch.equal(rg_auto, rg_ref)


def test_torch_native_verify_and_commit_invariants():
    """Verify torch_native Verify + workspace + Commit works without TileLang installed."""
    B, nk, nv, d, k_ver = 3, 4, 8, 128, 4
    qkvz, ba, cw, cs, ssm, a_log, dtb, nw, _, _ = _make_verify_inputs(
        B, k_ver, nk, nv, d, num_slots=12, seed=4242
    )
    cidx = torch.tensor([0, -1, 2], dtype=torch.int32, device="npu")
    qsl = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device="npu")
    qkvz[k_ver : 2 * k_ver] = float("nan")
    ba[k_ver : 2 * k_ver] = float("inf")

    ws = create_gdn_verify_workspace()
    assert ws.ensure_allocated(
        num_layers=1,
        min_bs=B,
        k_ver=k_ver,
        nk=nk,
        nv=nv,
        head_dim=d,
        device=qkvz.device,
    )
    cs_ver = cs.clone()
    ssm_ver = ssm.unsqueeze(0).clone()
    out_ver, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        cw,
        cs_ver,
        a_log,
        dtb,
        ssm_ver[0],
        cidx,
        nw,
        batch_size=B,
        k_ver=k_ver,
        num_k_heads=nk,
        num_v_heads=nv,
        head_dim=d,
        query_start_loc=qsl,
        workspace=ws,
        linear_layer_idx=0,
        impl="torch_native",
    )
    assert torch.isfinite(out_ver).all()
    assert (out_ver[k_ver : 2 * k_ver] == 0).all()

    last_steps = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
    track_slots = torch.tensor([6, 7, 12], dtype=torch.int32, device="npu")
    track_steps = torch.tensor([0, 0, 1], dtype=torch.int32, device="npu")
    fused_gdn_commit(
        ssm_ver,
        ws.rec_k_all,
        ws.rec_v_all,
        ws.rec_g_all,
        cidx,
        last_steps,
        track_slots=track_slots,
        track_steps=track_steps,
        impl="torch_native",
    )
    # Slot 7 was paired with cidx[1] == -1, and slot 12 is OOB; slot 7 must stay untouched.
    assert torch.equal(ssm_ver[0, 7], ssm[7])

    # Sequential torch_native decode must match Verify + Commit on valid requests 0 and 2.
    cs_dec = cs[:, -3:, :].clone()
    ssm_dec = ssm.clone()
    dec_outs = []
    ssm_hist = []
    for t in range(k_ver):
        idx_t = torch.arange(B, device="npu") * k_ver + t
        y_t = fused_gdn_decode_rmsnorm(
            qkvz[idx_t].contiguous(),
            ba[idx_t].contiguous(),
            cw,
            cs_dec,
            ssm_dec,
            cidx,
            a_log,
            dtb,
            nw,
            num_k_heads=nk,
            num_v_heads=nv,
            impl="torch_native",
        )
        dec_outs.append(y_t)
        ssm_hist.append(ssm_dec.clone())

    out_dec = torch.stack(dec_outs, dim=1).reshape(B * k_ver, nv * d)
    _assert_close(out_ver, out_dec, cos_min=0.9999, max_abs=0.03)
    _assert_close(ssm_ver[0, 0], ssm_hist[1][0], cos_min=0.9999, max_abs=0.02)
    _assert_close(ssm_ver[0, 6], ssm_hist[0][0], cos_min=0.9999, max_abs=0.02)
    _assert_close(ssm_ver[0, 2], ssm_hist[3][2], cos_min=0.9999, max_abs=0.02)
