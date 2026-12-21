# SPDX-License-Identifier: Apache-2.0
"""Operator-level tests for Ascend 950 (arch35) Muse Glimmer & DFlash TileLang ops.

Covers:
- BF16 logit scale rounding parity (including exact ``[21.125, 21.25]`` tie
  with Muse Glimmer's default ``logit_scale=0.19611613513818404`` and ``softcap=30.0``)
- Softcap-saturated BF16 argmax tie-breaking parity
- Sentinel-free, NaN-safe BF16 topk16 invariants
- Arch35 / UB ceiling / commit_lens guard contracts
- True cancellation-heavy BF16 residual-norm MXFP8 parity
- End-to-end TileLang vs torch_native parity across all 12 registered operators
"""

from __future__ import annotations

from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.common import skip_unless_tilelang_available


def _unfused_scale_softcap_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: float | None,
    softcap: float | None,
) -> torch.Tensor:
    """Reference matching SGLang's unfused apply_logit_scale (in-place BF16) + softcap."""
    scaled = logits[:, :valid_vocab].clone()
    if logit_scale is not None and logit_scale != 1.0:
        scaled.mul_(logit_scale)
    out = scaled.float()
    if softcap is not None and softcap > 0:
        out = float(softcap) * torch.tanh(out / float(softcap))
    return out


# ---------------------------------------------------------------------------
# CPU-runnable torch_native reference tests (zero NPU dependency)
# ---------------------------------------------------------------------------


def test_torch_native_bf16_logit_scale_rounding_parity():
    """Verify torch_native preserves BF16 scale rounding before softcap and argmax."""
    from sgl_kernel_npu.implementation.torch_native.speculative import (
        muse_glimmer as native,
    )

    scale = 0.19611613513818404
    softcap = 30.0
    x = torch.tensor([[21.125, 21.25] + [0.0] * 62], dtype=torch.bfloat16)

    ref_mat = _unfused_scale_softcap_fp32(x, 64, scale, softcap)
    got_mat = native.fused_scale_softcap_to_fp32(x, 64, scale, softcap)
    torch.testing.assert_close(got_mat, ref_mat, rtol=0, atol=0)
    assert got_mat.argmax(dim=-1).item() == 0

    got_arg_cap = native.fused_bf16_argmax(x, 64, logit_scale=scale, softcap=softcap)
    assert got_arg_cap.item() == 0

    got_arg_nocap = native.fused_bf16_argmax(x, 64, logit_scale=scale, softcap=None)
    assert got_arg_nocap.item() == 0

    torch.manual_seed(7)
    rand_x = torch.randn((8, 192), dtype=torch.bfloat16) * 20.0
    for sc in (scale, 0.5, 1.0, 1.37):
        ref = _unfused_scale_softcap_fp32(rand_x, 128, sc, softcap)
        got = native.fused_scale_softcap_to_fp32(rand_x, 128, sc, softcap)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        torch.testing.assert_close(
            native.fused_bf16_argmax(rand_x, 128, logit_scale=sc, softcap=softcap),
            ref.argmax(dim=-1),
            rtol=0,
            atol=0,
        )
        ref_nocap = _unfused_scale_softcap_fp32(rand_x, 128, sc, None)
        torch.testing.assert_close(
            native.fused_bf16_argmax(rand_x, 128, logit_scale=sc, softcap=None),
            ref_nocap.argmax(dim=-1),
            rtol=0,
            atol=0,
        )


def test_torch_native_all_ops_cpu_smoke():
    """Smoke-test all 12 torch_native reference implementations on CPU."""
    from sgl_kernel_npu.implementation.torch_native.speculative import (
        muse_glimmer as native,
    )

    torch.manual_seed(0)
    rows, hq, hkv, d = 4, 4, 2, 128
    qkv = torch.randn((rows, (hq + 2 * hkv) * d + 64), dtype=torch.bfloat16)
    pos = torch.arange(rows, dtype=torch.int64)
    cs = torch.randn((16, d), dtype=torch.bfloat16)
    loc = torch.tensor([1, 2, -1, 3], dtype=torch.int64)
    kc = torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16)
    vc = torch.full_like(kc, -5.0)

    q1, k1, v1 = native.fused_split_qkv_qknorm_rope(qkv, hq, hkv, d, 1e-6, pos, cs)
    q2 = native.fused_split_qkv_qknorm_rope_kvcache(
        qkv, hq, hkv, d, 1e-6, kc, vc, loc, pos, cs
    )
    torch.testing.assert_close(q2, q1, rtol=0, atol=0)
    torch.testing.assert_close(kc[1].reshape(-1), k1[0], rtol=0, atol=0)
    torch.testing.assert_close(vc[3].reshape(-1), v1[3], rtol=0, atol=0)
    assert torch.all(kc[0] == -5.0).item()

    wq = torch.randn((d,), dtype=torch.bfloat16)
    wk = torch.randn((d,), dtype=torch.bfloat16)
    dq1, dk1, dv1 = native.fused_draft_split_qkv_qknorm_rope(
        qkv, pos, cs, wq, wk, hq, hkv, d, 1e-6
    )
    kc2 = torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16)
    vc2 = torch.full_like(kc2, -5.0)
    dq2 = native.fused_draft_split_qkv_qknorm_rope_kvcache(
        qkv, pos, cs, wq, wk, kc2, vc2, loc, hq, hkv, d, 1e-6
    )
    torch.testing.assert_close(dq2, dq1, rtol=0, atol=0)
    torch.testing.assert_close(kc2[2].reshape(-1), dk1[1], rtol=0, atol=0)
    torch.testing.assert_close(vc2[2].reshape(-1), dv1[1], rtol=0, atol=0)

    # MXFP8 references
    x_h = torch.randn((rows, 256), dtype=torch.bfloat16)
    g_src = torch.randn((rows, 320), dtype=torch.bfloat16)
    qx, xs = native.fused_sigmoid_mul_mx_quant(x_h, g_src, gate_offset=64)
    assert qx.shape == (rows, 256) and qx.dtype == torch.float8_e4m3fn
    assert xs.shape == (rows, 4, 2) and xs.dtype == torch.uint8

    w_post = torch.ones((256,), dtype=torch.bfloat16)
    w_pre = torch.ones((256,), dtype=torch.bfloat16)
    (qx2, xs2), res_out = native.fused_postnorm_add_prenorm_mxquant(
        x_h, x_h, w_post, w_pre, 1e-6, 1e-6
    )
    assert qx2.shape == (rows, 256) and xs2.shape == (rows, 4, 2)
    assert res_out.shape == (rows, 256) and res_out.dtype == torch.bfloat16

    # DFlash grouped conv + conv finish add rmsnorm
    coef = torch.randn((rows, 4, 16), dtype=torch.bfloat16)
    base = torch.randn((2, 256), dtype=torch.bfloat16)
    conv_out = native.tilelang_dflash_grouped_conv(x_h, coef, base, 0, 2, 16, 2)
    assert conv_out.shape == (rows, 256)
    norm_out, conv_res = native.fused_dflash_conv_finish_add_rmsnorm(
        x_h, coef, base, x_h, w_pre, 1e-6, 2, 16, 2
    )
    assert norm_out.shape == (rows, 256) and conv_res.shape == (rows, 256)

    # TopK16 NaN-safe behavior
    logits = torch.full((2, 64), float("-inf"), dtype=torch.bfloat16)
    logits[0, [5, 10, 20]] = torch.tensor([3.0, 5.0, 5.0], dtype=torch.bfloat16)
    logits[1, :] = float("nan")
    vals, ids = native.fused_bf16_topk16(logits, 16, 64)
    assert ids[0, :3].tolist() == [10, 20, 5]
    assert not torch.isnan(vals).any().item()
    assert torch.all(torch.isneginf(vals[1])).item()
    assert len(set(ids[1].tolist())) == 16

    # Draft KV store commit guard (block_size=0 must return False and leave cache untouched)
    kv_all = torch.ones((2, 2 * hkv * d), dtype=torch.bfloat16)
    kc3 = torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16)
    vc3 = torch.full_like(kc3, -5.0)
    ok_bad = native.fused_draft_kv_knorm_rope_store(
        kv_all,
        0,
        pos[:2],
        cs,
        wk,
        kc3,
        vc3,
        torch.tensor([1, 2], dtype=torch.int64),
        hkv,
        d,
        1e-6,
        commit_lens=torch.tensor([0], dtype=torch.int32),
        block_size=0,
    )
    assert not ok_bad
    assert torch.all(kc3 == -5.0).item()
    ok_good = native.fused_draft_kv_knorm_rope_store(
        kv_all,
        0,
        pos[:2],
        cs,
        wk,
        kc3,
        vc3,
        torch.tensor([1, 2], dtype=torch.int64),
        hkv,
        d,
        1e-6,
        commit_lens=torch.tensor([1], dtype=torch.int32),
        block_size=2,
    )
    assert ok_good
    assert not torch.all(kc3[1] == -5.0).item()
    assert torch.all(kc3[2] == -5.0).item()

    # 5-layer draft KV store reference
    kv_all5 = torch.ones((2, 5 * 2 * hkv * d), dtype=torch.bfloat16)
    wk5 = torch.ones((5, d), dtype=torch.bfloat16)
    k5 = [torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16) for _ in range(5)]
    v5 = [torch.full_like(k5[0], -5.0) for _ in range(5)]
    assert native.fused_draft_kv_knorm_rope_store_all_layers(
        kv_all5,
        pos[:2],
        cs,
        wk5,
        k5,
        v5,
        torch.tensor([1, 2], dtype=torch.int64),
        hkv,
        d,
        1e-6,
        commit_lens=torch.tensor([1], dtype=torch.int32),
        block_size=2,
    )
    for l in range(5):
        assert not torch.all(k5[l][1] == -5.0).item()
        assert torch.all(k5[l][2] == -5.0).item()

    # Selector walk + softcap LSE + sparse chain accept CPU smoke
    bs_s, g_act, g_max, k_sel, v_s, r_s = 2, 3, 5, 4, 64, 16
    pred_cb = torch.randn((v_s, r_s), dtype=torch.bfloat16)
    succ_cb = torch.randn((v_s, r_s), dtype=torch.bfloat16)
    h_proj = torch.randn((bs_s, g_act, r_s), dtype=torch.bfloat16)
    cids = torch.arange(k_sel, dtype=torch.int64).view(1, 1, k_sel).expand(bs_s, g_act, k_sel).contiguous()
    unary = torch.randn((bs_s, g_act, k_sel), dtype=torch.float32)
    tok_o = torch.empty((bs_s, g_act), dtype=torch.int64)
    cand_o = torch.full((bs_s, g_max, k_sel), -1, dtype=torch.int64)
    q_o = torch.full((bs_s, g_max, k_sel), -1.0, dtype=torch.float32)
    feat_o = torch.full((bs_s, g_max), -1.0, dtype=torch.float32)
    conf_o = torch.full((bs_s, g_max), -1.0, dtype=torch.float32)
    assert native.fused_dflash_selector_walk_and_confidence(
        predecessor_codebook=pred_cb,
        successor_codebook=succ_cb,
        hidden_proj=h_proj,
        candidate_ids=cids,
        unary_logits=unary,
        anchor_token_ids=torch.tensor([1, 2], dtype=torch.int64),
        uniforms=torch.full((bs_s, g_max), 0.3, dtype=torch.float32),
        temperatures=torch.tensor([1.0, 0.8], dtype=torch.float32),
        greedy_mask=torch.tensor([True, False], dtype=torch.bool),
        tokens_out=tok_o,
        candidate_out=cand_o,
        q_out=q_o,
        slope=torch.tensor([0.5], dtype=torch.float32),
        intercepts=torch.zeros((g_max,), dtype=torch.float32),
        features_out=feat_o,
        confidence_out=conf_o,
    )
    assert (cand_o[:, g_act:] == 0).all().item()
    assert (q_o[:, g_act:] == 0).all().item()

    raw_lse = torch.randn((4, 64), dtype=torch.bfloat16)
    temps_lse = torch.ones((4,), dtype=torch.float32)
    lse_out = native.fused_bf16_softcap_lse(raw_lse, temps_lse, 64, softcap=30.0)
    assert lse_out.shape == (4,)

    tk_v, tk_i = torch.topk(raw_lse, 8, dim=-1)
    nc, bo, ct = native.fused_dflash_sparse_chain_accept(
        topk_vals=tk_v,
        topk_ids=tk_i,
        full_lse=lse_out,
        candidates=torch.zeros((1, 4), dtype=torch.int64),
        candidate_ids=torch.zeros((1, 3, 2), dtype=torch.int64),
        q_rows=torch.full((1, 3, 2), 0.5, dtype=torch.float32),
        temperatures=torch.ones((1,), dtype=torch.float32),
        top_ks=torch.tensor([8], dtype=torch.int32),
        top_ps=torch.tensor([0.95], dtype=torch.float32),
        min_ps=torch.tensor([0.0], dtype=torch.float32),
        coins=torch.full((1, 3), 0.5, dtype=torch.float32),
        coins_final=torch.tensor([0.5], dtype=torch.float32),
        starts=torch.tensor([0], dtype=torch.int32),
        vlens=torch.tensor([4], dtype=torch.int32),
        compact_mode=True,
        need_top_p=True,
        need_min_p=False,
        softcap=30.0,
    )
    assert nc.shape == (1,) and bo.shape == (1,) and ct.shape == (1,)


# ---------------------------------------------------------------------------
# Ascend 950 (arch35) TileLang-Ascend operator tests
# ---------------------------------------------------------------------------


@skip_unless_tilelang_available()
def test_muse_glimmer_operator_registry():
    """Verify all 16 operators are registered with auto, tilelang, and torch_native."""
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg
    from sgl_kernel_npu.operators.utils.registry import list_impls

    assert mg.is_muse_glimmer_tilelang_available()
    ops = [
        mg.fused_split_qkv_qknorm_rope_kvcache,
        mg.fused_split_qkv_qknorm_rope,
        mg.fused_sigmoid_mul_mx_quant,
        mg.fused_postnorm_add_prenorm_mxquant,
        mg.tilelang_dflash_grouped_conv,
        mg.fused_scale_softcap_to_fp32,
        mg.fused_bf16_argmax,
        mg.fused_bf16_topk16,
        mg.fused_bf16_softcap_lse,
        mg.fused_dflash_sparse_chain_accept,
        mg.fused_draft_split_qkv_qknorm_rope,
        mg.fused_draft_split_qkv_qknorm_rope_kvcache,
        mg.fused_dflash_conv_finish_add_rmsnorm,
        mg.fused_draft_kv_knorm_rope_store,
        mg.fused_draft_kv_knorm_rope_store_all_layers,
        mg.fused_dflash_selector_walk_and_confidence,
    ]
    for op in ops:
        assert list_impls(op) == ["auto", "tilelang", "torch_native"]


@skip_unless_tilelang_available()
def test_bf16_logit_scale_rounding_parity():
    """Dedicated P1 test: BF16 logit scale rounding before softcap & argmax."""
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

    scale = 0.19611613513818404
    softcap = 30.0
    dev = torch.device("npu")

    # Exact Codex/review counterexample: 21.125 and 21.25 both round to 4.15625 in BF16.
    x = torch.tensor([[21.125, 21.25] + [0.0] * 62], dtype=torch.bfloat16, device=dev)
    ref_fp32 = _unfused_scale_softcap_fp32(x, 64, scale, softcap)
    assert ref_fp32.argmax(dim=-1).item() == 0

    got_fp32 = mg.fused_scale_softcap_to_fp32(x, 64, scale, softcap, impl="tilelang")
    torch.testing.assert_close(got_fp32.cpu(), ref_fp32.cpu(), rtol=1e-5, atol=1e-5)
    assert got_fp32.argmax(dim=-1).item() == 0

    # Near-saturation counterexample: [264, 300] at scale=1, softcap=30 must not
    # prematurely round 264 to 30.0 (token 1 must strictly win over token 0).
    x_sat = torch.tensor(
        [[264.0, 300.0] + [0.0] * 62], dtype=torch.bfloat16, device=dev
    )
    ref_sat = _unfused_scale_softcap_fp32(x_sat, 64, 1.0, softcap)
    assert ref_sat.argmax(dim=-1).item() == 1
    got_sat = mg.fused_scale_softcap_to_fp32(x_sat, 64, 1.0, softcap, impl="tilelang")
    assert got_sat.argmax(dim=-1).item() == 1
    got_sat_arg = mg.fused_bf16_argmax(x_sat, 64, 1.0, softcap, impl="tilelang")
    assert got_sat_arg.item() == 1

    got_arg_cap = mg.fused_bf16_argmax(
        x, 64, logit_scale=scale, softcap=softcap, impl="tilelang"
    )
    assert got_arg_cap.item() == 0

    got_arg_nocap = mg.fused_bf16_argmax(
        x, 64, logit_scale=scale, softcap=None, impl="tilelang"
    )
    assert got_arg_nocap.item() == 0

    # Cross-tile tie after BF16 scale rounding (tile size 8192 for argmax, 4096 for softcap).
    v_pad, v_valid = 16448, 16384
    xt = torch.full((2, v_pad), -10.0, dtype=torch.bfloat16, device=dev)
    xt[0, 0] = 21.125
    xt[0, 9000] = 21.25
    xt[1, 100] = 21.125
    xt[1, 101] = 21.25
    xt[1, v_valid + 3] = 500.0

    ref_xt = _unfused_scale_softcap_fp32(xt, v_valid, scale, softcap)
    got_xt = mg.fused_scale_softcap_to_fp32(
        xt, v_valid, scale, softcap, impl="tilelang"
    )
    torch.testing.assert_close(got_xt.cpu(), ref_xt.cpu(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        got_xt.argmax(dim=-1).cpu(), ref_xt.argmax(dim=-1).cpu(), rtol=0, atol=0
    )
    assert got_xt.argmax(dim=-1).cpu().tolist() == [0, 100]

    got_xt_arg = mg.fused_bf16_argmax(
        xt, v_valid, logit_scale=scale, softcap=softcap, impl="tilelang"
    )
    assert got_xt_arg.cpu().tolist() == [0, 100]
    got_xt_arg_nocap = mg.fused_bf16_argmax(
        xt, v_valid, logit_scale=scale, softcap=None, impl="tilelang"
    )
    assert got_xt_arg_nocap.cpu().tolist() == [0, 100]

    # Random BF16 tensors across non-unit and unit scales vs unfused & torch_native.
    torch.manual_seed(123)
    xr = (torch.randn((8, v_pad), device=dev) * 15.0).to(torch.bfloat16)
    for sc in (scale, 0.5, 1.0, 1.37):
        ref_mat = _unfused_scale_softcap_fp32(xr, v_valid, sc, softcap)
        nat_mat = mg.fused_scale_softcap_to_fp32(
            xr, v_valid, sc, softcap, impl="torch_native"
        )
        tl_mat = mg.fused_scale_softcap_to_fp32(
            xr, v_valid, sc, softcap, impl="tilelang"
        )
        torch.testing.assert_close(nat_mat.cpu(), ref_mat.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(tl_mat.cpu(), ref_mat.cpu(), rtol=1e-5, atol=1e-5)

        tl_arg_cap = mg.fused_bf16_argmax(
            xr, v_valid, logit_scale=sc, softcap=softcap, impl="tilelang"
        )
        torch.testing.assert_close(
            tl_arg_cap.cpu(), tl_mat.argmax(dim=-1).cpu(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            tl_arg_cap.cpu(), ref_mat.argmax(dim=-1).cpu(), rtol=0, atol=0
        )

        ref_nocap = _unfused_scale_softcap_fp32(xr, v_valid, sc, None)
        tl_arg_nocap = mg.fused_bf16_argmax(
            xr, v_valid, logit_scale=sc, softcap=None, impl="tilelang"
        )
        torch.testing.assert_close(
            tl_arg_nocap.cpu(), ref_nocap.argmax(dim=-1).cpu(), rtol=0, atol=0
        )


@skip_unless_tilelang_available()
def test_softcap_saturated_argmax_parity():
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

    v_pad = 16448
    v_valid = 16384
    softcap = 50.0
    scale = 1.0
    x = torch.full((6, v_pad), -10.0, dtype=torch.bfloat16, device="npu")
    x[0, 0] = 512.0
    x[0, 1] = 516.0
    x[1, 42] = 512.0
    x[1, 9000] = 520.0
    x[2, 12345] = 12.5
    x[2, 100] = 12.25
    x[3, 777] = 8.0
    x[3, 10000] = 8.0
    x[4, :] = float("-inf")
    x[5, 300] = 2.0
    x[5, v_valid + 5] = 1000.0

    mat = mg.fused_scale_softcap_to_fp32(x, v_valid, scale, softcap, impl="tilelang")
    ref = torch.argmax(mat, dim=-1).cpu()
    got = mg.fused_bf16_argmax(
        x, v_valid, logit_scale=scale, softcap=softcap, impl="tilelang"
    ).cpu()
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    assert got[0].item() == 0
    assert got[1].item() == 42
    assert got[4].item() == 0
    assert got[5].item() == 300

    pt_ref = (
        (softcap * torch.tanh(x[:, :v_valid].float() * scale / softcap))
        .argmax(dim=-1)
        .cpu()
    )
    torch.testing.assert_close(got, pt_ref, rtol=0, atol=0)


@skip_unless_tilelang_available()
def test_topk16_nonfinite_rows_no_sentinels_or_nans():
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

    rows, v_valid = 24, 4096
    x = torch.randn((rows, v_valid), dtype=torch.bfloat16, device="npu")
    x[0, :] = float("-inf")
    x[1, :] = float("-inf")
    x[1, [100, 500, 1000, 2000, 3000]] = torch.tensor(
        [1.0, 5.0, 3.0, 5.0, 2.0], dtype=torch.bfloat16, device="npu"
    )
    x[2, :] = float("-inf")
    x[2, [0, 2, 4]] = torch.tensor(
        [10.0, 20.0, 15.0], dtype=torch.bfloat16, device="npu"
    )
    x[3, :] = -1.0
    x[3, 10:20] = float("nan")
    x[3, 200:220] = torch.arange(20, dtype=torch.bfloat16, device="npu") + 5.0
    x[4, :] = float("nan")
    x[5, :] = float("-inf")
    x[5, 0:10] = float("nan")
    x[5, [100, 200, 300, 400, 500]] = torch.tensor(
        [2.0, 8.0, 4.0, 6.0, 1.0], dtype=torch.bfloat16, device="npu"
    )

    vals, ids = mg.fused_bf16_topk16(x, 16, v_valid, impl="tilelang")
    torch.npu.synchronize()
    ids_cpu = ids.cpu()
    vals_cpu = vals.cpu()
    assert torch.all((ids_cpu >= 0) & (ids_cpu < v_valid)).item()
    assert not torch.isnan(vals_cpu).any().item()
    for r in range(rows):
        assert len(set(ids_cpu[r].tolist())) == 16, f"duplicate ids in row {r}"
    assert ids_cpu[1, :5].tolist() == [500, 2000, 1000, 3000, 100]
    assert torch.all(torch.isneginf(vals_cpu[1, 5:])).item()
    assert ids_cpu[2, :3].tolist() == [2, 4, 0]
    assert ids_cpu[3].tolist() == list(range(219, 203, -1))
    assert torch.all(torch.isneginf(vals_cpu[4])).item()
    assert ids_cpu[5, :5].tolist() == [200, 400, 300, 100, 500]
    assert torch.all(torch.isneginf(vals_cpu[5, 5:])).item()
    ref_v, _ = mg.fused_bf16_topk16(x[6:], 16, v_valid, impl="torch_native")
    torch.testing.assert_close(
        vals_cpu[6:].float(), ref_v.cpu().float(), rtol=0, atol=0
    )


@skip_unless_tilelang_available()
def test_tilelang_arch35_ub_and_commit_guards():
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg
    from sgl_kernel_npu.operators.utils.generation import Generation, Hardware

    with mock.patch(
        "sgl_kernel_npu.operators.speculative.muse_glimmer.get_hardware",
        return_value=Hardware(2201, Generation.ARCH22),
    ):
        assert not mg.is_muse_glimmer_tilelang_available()

    big = torch.zeros((1, 16384), dtype=torch.bfloat16, device="npu")
    w_big = torch.ones((16384,), dtype=torch.bfloat16, device="npu")
    coef_big = torch.zeros((1, 4, 1024), dtype=torch.bfloat16, device="npu")
    base_big = torch.zeros((2, 16384), dtype=torch.bfloat16, device="npu")
    assert (
        mg.fused_postnorm_add_prenorm_mxquant(
            big, big, w_big, w_big, 1e-6, 1e-6, impl="tilelang"
        )
        is None
    )
    assert (
        mg.tilelang_dflash_grouped_conv(
            big, coef_big, base_big, 0, 16, 16, 2, impl="tilelang"
        )
        is None
    )

    kv_all = torch.ones((2, 256), dtype=torch.bfloat16, device="npu")
    pos = torch.tensor([0, 1], dtype=torch.int64, device="npu")
    cs = torch.ones((4, 128), dtype=torch.bfloat16, device="npu")
    kw = torch.ones((128,), dtype=torch.bfloat16, device="npu")
    kc = torch.full((4, 1, 1, 128), -5.0, dtype=torch.bfloat16, device="npu")
    vc = torch.full_like(kc, -5.0)
    loc = torch.tensor([1, 2], dtype=torch.int64, device="npu")
    zero_commit = torch.tensor([0], dtype=torch.int32, device="npu")
    for impl in ("tilelang", "auto", "torch_native"):
        ok = mg.fused_draft_kv_knorm_rope_store(
            kv_all,
            0,
            pos,
            cs,
            kw,
            kc,
            vc,
            loc,
            1,
            128,
            1e-6,
            commit_lens=zero_commit,
            block_size=0,
            impl=impl,
        )
        assert not ok
        assert torch.all(kc == -5.0).item()
        assert torch.all(vc == -5.0).item()


@skip_unless_tilelang_available()
def test_fused_residual_norm_true_cancellation_bf16_parity():
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

    rows, hidden = 4, 256
    torch.manual_seed(0)
    residual = torch.ones((rows, hidden), dtype=torch.bfloat16, device="npu")
    delta = (
        -torch.ones((rows, hidden), device="npu")
        + torch.randn((rows, hidden), device="npu") * 0.02
    ).to(torch.bfloat16)
    w_post = torch.ones((hidden,), dtype=torch.bfloat16, device="npu")
    w_pre = torch.ones((hidden,), dtype=torch.bfloat16, device="npu")
    eps = 1e-6

    (qx, xs), res_out = mg.fused_postnorm_add_prenorm_mxquant(
        delta, residual, w_post, w_pre, eps, eps, impl="tilelang"
    )
    (qx_ref, xs_ref), res_ref = mg.fused_postnorm_add_prenorm_mxquant(
        delta, residual, w_post, w_pre, eps, eps, impl="torch_native"
    )
    torch.npu.synchronize()

    torch.testing.assert_close(res_out.cpu(), res_ref.cpu(), rtol=0, atol=0)

    r_f = res_ref.float()
    pre_ref = (
        r_f * torch.rsqrt(r_f.pow(2).mean(dim=-1, keepdim=True) + eps) * w_pre.float()
    )
    xs_u8 = xs.view(rows, hidden // 32).cpu().to(torch.int32)
    scales = torch.pow(2.0, (xs_u8 - 127).float()).repeat_interleave(32, dim=-1)
    deq = qx.cpu().float() * scales
    max_rel = (
        ((deq - pre_ref.cpu()).abs() / (pre_ref.cpu().abs().clamp_min(1e-2)))
        .max()
        .item()
    )
    assert max_rel < 0.15
    assert xs.shape == xs_ref.shape and qx.shape == qx_ref.shape


@skip_unless_tilelang_available()
def test_remaining_muse_glimmer_ops_tilelang_vs_torch_native():
    """Verify TileLang vs torch_native numerical parity for QKV, sigmoid-MXFP8, conv, and draft ops."""
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

    torch.manual_seed(42)
    dev = torch.device("npu")
    rows, hq, hkv, d = 4, 8, 2, 128

    qkv = torch.randn((rows, (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=dev)
    pos = torch.arange(rows, dtype=torch.int64, device=dev)
    cs = torch.randn((16, d), dtype=torch.bfloat16, device=dev)
    loc = torch.tensor([1, 2, -1, 3], dtype=torch.int64, device=dev)

    # 1 & 2. Target QKV split + weightless QK-RMSNorm + RoPE (+ KV cache)
    q_tl, k_tl, v_tl = mg.fused_split_qkv_qknorm_rope(
        qkv, hq, hkv, d, 1e-6, pos, cs, impl="tilelang"
    )
    q_ref, k_ref, v_ref = mg.fused_split_qkv_qknorm_rope(
        qkv, hq, hkv, d, 1e-6, pos, cs, impl="torch_native"
    )
    torch.testing.assert_close(q_tl.cpu(), q_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_tl.cpu(), k_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v_tl.cpu(), v_ref.cpu(), rtol=0, atol=0)

    kc_tl = torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16, device=dev)
    vc_tl = torch.full_like(kc_tl, -5.0)
    kc_ref = kc_tl.clone()
    vc_ref = vc_tl.clone()
    qc_tl = mg.fused_split_qkv_qknorm_rope_kvcache(
        qkv, hq, hkv, d, 1e-6, kc_tl, vc_tl, loc, pos, cs, impl="tilelang"
    )
    qc_ref = mg.fused_split_qkv_qknorm_rope_kvcache(
        qkv, hq, hkv, d, 1e-6, kc_ref, vc_ref, loc, pos, cs, impl="torch_native"
    )
    torch.testing.assert_close(qc_tl.cpu(), qc_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(kc_tl.cpu(), kc_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(vc_tl.cpu(), vc_ref.cpu(), rtol=0, atol=0)

    # 3. Fused sigmoid_mul_mx_quant
    x_h = torch.randn((rows, 256), dtype=torch.bfloat16, device=dev)
    g_src = torch.randn((rows, 320), dtype=torch.bfloat16, device=dev)
    qx_tl, xs_tl = mg.fused_sigmoid_mul_mx_quant(
        x_h, g_src, gate_offset=64, impl="tilelang"
    )
    qx_ref, xs_ref = mg.fused_sigmoid_mul_mx_quant(
        x_h, g_src, gate_offset=64, impl="torch_native"
    )
    deq_tl = qx_tl.cpu().float() * torch.pow(
        2.0, (xs_tl.view(rows, 8).cpu().to(torch.int32) - 127).float()
    ).repeat_interleave(32, dim=-1)
    deq_ref = qx_ref.cpu().float() * torch.pow(
        2.0, (xs_ref.view(rows, 8).cpu().to(torch.int32) - 127).float()
    ).repeat_interleave(32, dim=-1)
    torch.testing.assert_close(deq_tl, deq_ref, rtol=0.15, atol=0.1)

    # 4 & 5. DFlash grouped conv + conv finish add rmsnorm
    coef = torch.randn((rows, 4, 16), dtype=torch.bfloat16, device=dev)
    base = torch.randn((2, 256), dtype=torch.bfloat16, device=dev)
    w_norm = torch.ones((256,), dtype=torch.bfloat16, device=dev)
    c_tl = mg.tilelang_dflash_grouped_conv(
        x_h, coef, base, 0, 2, 16, 2, impl="tilelang"
    )
    c_ref = mg.tilelang_dflash_grouped_conv(
        x_h, coef, base, 0, 2, 16, 2, impl="torch_native"
    )
    torch.testing.assert_close(c_tl.cpu(), c_ref.cpu(), rtol=2e-2, atol=2e-2)

    n_tl, r_tl = mg.fused_dflash_conv_finish_add_rmsnorm(
        x_h, coef, base, x_h, w_norm, 1e-6, 2, 16, 2, impl="tilelang"
    )
    n_ref, r_ref = mg.fused_dflash_conv_finish_add_rmsnorm(
        x_h, coef, base, x_h, w_norm, 1e-6, 2, 16, 2, impl="torch_native"
    )
    torch.testing.assert_close(r_tl.cpu(), r_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(n_tl.cpu(), n_ref.cpu(), rtol=2e-2, atol=2e-2)

    # 6, 7 & 8. Draft QKV split (+ KV cache) and Draft KV store with commit_lens
    wq = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    wk = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    dq_tl, dk_tl, dv_tl = mg.fused_draft_split_qkv_qknorm_rope(
        qkv, pos, cs, wq, wk, hq, hkv, d, 1e-6, impl="tilelang"
    )
    dq_ref, dk_ref, dv_ref = mg.fused_draft_split_qkv_qknorm_rope(
        qkv, pos, cs, wq, wk, hq, hkv, d, 1e-6, impl="torch_native"
    )
    torch.testing.assert_close(dq_tl.cpu(), dq_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dk_tl.cpu(), dk_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dv_tl.cpu(), dv_ref.cpu(), rtol=0, atol=0)

    dkc_tl = torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16, device=dev)
    dvc_tl = torch.full_like(dkc_tl, -5.0)
    dkc_ref = dkc_tl.clone()
    dvc_ref = dvc_tl.clone()
    dqc_tl = mg.fused_draft_split_qkv_qknorm_rope_kvcache(
        qkv, pos, cs, wq, wk, dkc_tl, dvc_tl, loc, hq, hkv, d, 1e-6, impl="tilelang"
    )
    dqc_ref = mg.fused_draft_split_qkv_qknorm_rope_kvcache(
        qkv,
        pos,
        cs,
        wq,
        wk,
        dkc_ref,
        dvc_ref,
        loc,
        hq,
        hkv,
        d,
        1e-6,
        impl="torch_native",
    )
    torch.testing.assert_close(dqc_tl.cpu(), dqc_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dkc_tl.cpu(), dkc_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dvc_tl.cpu(), dvc_ref.cpu(), rtol=0, atol=0)

    kv_all = torch.randn((rows, 2 * hkv * d), dtype=torch.bfloat16, device=dev)
    skc_tl = torch.full((8, hkv, d), -5.0, dtype=torch.bfloat16, device=dev)
    svc_tl = torch.full_like(skc_tl, -5.0)
    skc_ref = skc_tl.clone()
    svc_ref = svc_tl.clone()
    clens = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    sloc = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=dev)
    assert mg.fused_draft_kv_knorm_rope_store(
        kv_all,
        0,
        pos,
        cs,
        wk,
        skc_tl,
        svc_tl,
        sloc,
        hkv,
        d,
        1e-6,
        commit_lens=clens,
        block_size=2,
        impl="tilelang",
    )
    assert mg.fused_draft_kv_knorm_rope_store(
        kv_all,
        0,
        pos,
        cs,
        wk,
        skc_ref,
        svc_ref,
        sloc,
        hkv,
        d,
        1e-6,
        commit_lens=clens,
        block_size=2,
        impl="torch_native",
    )
    torch.testing.assert_close(skc_tl.cpu(), skc_ref.cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(svc_tl.cpu(), svc_ref.cpu(), rtol=0, atol=0)


@skip_unless_tilelang_available()
def test_wave3_wave4a_ops_tilelang_vs_torch_native():
    """Verify TileLang vs torch_native parity for 5-layer draft KV store,
    selector walk + confidence, BF16 softcap LSE, sparse chain accept, and
    H=6656 MXFP8/conv kernels."""
    from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

    torch.manual_seed(101)
    dev = torch.device("npu")

    # 1. H=6656 (NS%64 != 0) post_add_pre_mx & conv_add_norm parity
    R_h, H = 8, 6656
    d_in = torch.randn((R_h, H), dtype=torch.bfloat16, device=dev) * 2.0
    r_in = torch.randn((R_h, H), dtype=torch.bfloat16, device=dev) * 1.5
    wp = torch.randn((H,), dtype=torch.bfloat16, device=dev)
    wn = torch.randn((H,), dtype=torch.bfloat16, device=dev)
    (qx_tl, xs_tl), ro_tl = mg.fused_postnorm_add_prenorm_mxquant(
        d_in, r_in, wp, wn, 1e-6, 1e-6, impl="tilelang"
    )
    (qx_ref, xs_ref), ro_ref = mg.fused_postnorm_add_prenorm_mxquant(
        d_in, r_in, wp, wn, 1e-6, 1e-6, impl="torch_native"
    )
    torch.testing.assert_close(ro_tl.cpu(), ro_ref.cpu(), rtol=1e-2, atol=1e-2)
    assert xs_tl.shape == xs_ref.shape and qx_tl.shape == qx_ref.shape
    assert (xs_tl.int() - xs_ref.int()).abs().max().item() <= 1

    # 2. 5-layer fused draft KV store parity (with and without commit_lens)
    R_kv = 32
    kv_all = torch.randn((R_kv, 5 * 2 * 1024), dtype=torch.bfloat16, device=dev)
    pos = torch.arange(R_kv, dtype=torch.int64, device=dev)
    cs = torch.randn((256, 128), dtype=torch.bfloat16, device=dev)
    wk_all = torch.randn((5, 128), dtype=torch.bfloat16, device=dev)
    loc = torch.arange(1, R_kv + 1, dtype=torch.int64, device=dev)
    cl = torch.tensor([5, 11], dtype=torch.int32, device=dev)
    for use_cl in (True, False):
        k_tl = [torch.zeros((128, 1024), dtype=torch.bfloat16, device=dev) for _ in range(5)]
        v_tl = [torch.zeros((128, 1024), dtype=torch.bfloat16, device=dev) for _ in range(5)]
        k_ref = [torch.zeros_like(k_tl[0]) for _ in range(5)]
        v_ref = [torch.zeros_like(v_tl[0]) for _ in range(5)]
        assert mg.fused_draft_kv_knorm_rope_store_all_layers(
            kv_all, pos, cs, wk_all, k_tl, v_tl, loc, 8, 128, 1e-5,
            commit_lens=(cl if use_cl else None), block_size=(16 if use_cl else 0),
            impl="tilelang",
        )
        assert mg.fused_draft_kv_knorm_rope_store_all_layers(
            kv_all, pos, cs, wk_all, k_ref, v_ref, loc, 8, 128, 1e-5,
            commit_lens=(cl if use_cl else None), block_size=(16 if use_cl else 0),
            impl="torch_native",
        )
        torch.npu.synchronize()
        for l in range(5):
            torch.testing.assert_close(k_tl[l].cpu(), k_ref[l].cpu(), rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(v_tl[l].cpu(), v_ref[l].cpu(), rtol=0, atol=0)

    # 3. Fused selector walk & confidence parity
    V_s, rank, top_k, gamma_max = 4096, 256, 16, 15
    pred_cb = torch.randn((V_s, rank), dtype=torch.bfloat16, device=dev) * 0.25
    succ_cb = torch.randn((V_s, rank), dtype=torch.bfloat16, device=dev) * 0.25
    slope = torch.tensor([0.6], dtype=torch.float32, device=dev)
    intercepts = torch.linspace(-0.2, -1.4, gamma_max, dtype=torch.float32, device=dev)
    bs_s, active_g = 4, 9
    h_proj = torch.randn((bs_s, active_g, rank), dtype=torch.bfloat16, device=dev) * 0.2
    cand_ids = torch.empty((bs_s, active_g, top_k), dtype=torch.int64, device=dev)
    for b in range(bs_s):
        for g in range(active_g):
            cand_ids[b, g] = (torch.arange(top_k, device=dev) * 97 + b * 23 + g * 7) % V_s
    unary = torch.randn((bs_s, active_g, top_k), dtype=torch.float32, device=dev) * 2.0
    anchors = torch.randint(0, V_s, (bs_s,), dtype=torch.int64, device=dev)
    unifs = torch.rand((bs_s, gamma_max), dtype=torch.float32, device=dev)
    temps = torch.tensor([0.8, 1.0, 0.5, 0.7], dtype=torch.float32, device=dev)
    greedy = torch.tensor([True, False, True, False], dtype=torch.bool, device=dev)

    tok_tl = torch.empty((bs_s, active_g), dtype=torch.int64, device=dev)
    cand_tl = torch.full((bs_s, gamma_max, top_k), -1, dtype=torch.int64, device=dev)
    q_tl = torch.full((bs_s, gamma_max, top_k), -1.0, dtype=torch.float32, device=dev)
    feat_tl = torch.full((bs_s, gamma_max), -1.0, dtype=torch.float32, device=dev)
    conf_tl = torch.full((bs_s, gamma_max), -1.0, dtype=torch.float32, device=dev)

    tok_ref = torch.empty_like(tok_tl)
    cand_ref = torch.full_like(cand_tl, -1)
    q_ref = torch.full_like(q_tl, -1.0)
    feat_ref = torch.full_like(feat_tl, -1.0)
    conf_ref = torch.full_like(conf_tl, -1.0)

    assert mg.fused_dflash_selector_walk_and_confidence(
        predecessor_codebook=pred_cb, successor_codebook=succ_cb,
        hidden_proj=h_proj, candidate_ids=cand_ids, unary_logits=unary,
        anchor_token_ids=anchors, uniforms=unifs, temperatures=temps,
        greedy_mask=greedy, tokens_out=tok_tl, candidate_out=cand_tl, q_out=q_tl,
        slope=slope, intercepts=intercepts, features_out=feat_tl, confidence_out=conf_tl,
        impl="tilelang",
    )
    assert mg.fused_dflash_selector_walk_and_confidence(
        predecessor_codebook=pred_cb, successor_codebook=succ_cb,
        hidden_proj=h_proj, candidate_ids=cand_ids, unary_logits=unary,
        anchor_token_ids=anchors, uniforms=unifs, temperatures=temps,
        greedy_mask=greedy, tokens_out=tok_ref, candidate_out=cand_ref, q_out=q_ref,
        slope=slope, intercepts=intercepts, features_out=feat_ref, confidence_out=conf_ref,
        impl="torch_native",
    )
    torch.npu.synchronize()
    torch.testing.assert_close(tok_tl.cpu(), tok_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cand_tl.cpu(), cand_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(q_tl.cpu(), q_ref.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(feat_tl.cpu(), feat_ref.cpu(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(conf_tl.cpu(), conf_ref.cpu(), rtol=2e-3, atol=2e-3)

    # 4. BF16 softcap LSE & sparse chain accept parity
    R_lse, V_lse = 16, 16384
    x_lse = torch.randn((R_lse, V_lse), dtype=torch.bfloat16, device=dev) * 6.0
    t_lse = torch.linspace(0.6, 1.4, R_lse, dtype=torch.float32, device=dev)
    for cap, sc in ((50.0, None), (30.0, 0.85), (None, 1.0)):
        lse_tl = mg.fused_bf16_softcap_lse(
            x_lse, t_lse, V_lse, logit_scale=sc, softcap=cap, impl="tilelang"
        )
        lse_ref = mg.fused_bf16_softcap_lse(
            x_lse, t_lse, V_lse, logit_scale=sc, softcap=cap, impl="torch_native"
        )
        torch.testing.assert_close(lse_tl.cpu(), lse_ref.cpu(), rtol=2e-3, atol=5e-3)

    bs_c, blk = 2, 8
    raw_c = torch.randn((bs_c * blk, 2048), dtype=torch.bfloat16, device=dev) * 4.0
    tk_vals, tk_ids = torch.topk(raw_c, 64, dim=-1, largest=True, sorted=True)
    t_row = torch.tensor([1.0, 0.8], dtype=torch.float32, device=dev).repeat_interleave(blk)
    f_lse = mg.fused_bf16_softcap_lse(raw_c, t_row, 2048, softcap=50.0, impl="tilelang")
    cands = torch.zeros((bs_c, blk), dtype=torch.int64, device=dev)
    cands[:, 1:] = tk_ids.view(bs_c, blk, 64)[:, :-1, 0]
    cids_c = tk_ids.view(bs_c, blk, 64)[:, :-1, :16].contiguous()
    q_c = torch.softmax(tk_vals.view(bs_c, blk, 64)[:, :-1, :16].float(), dim=-1).contiguous()
    coins = torch.rand((bs_c, blk - 1), dtype=torch.float32, device=dev)
    coins_f = torch.rand((bs_c,), dtype=torch.float32, device=dev)
    kwargs_sc = dict(
        topk_vals=tk_vals.contiguous(),
        topk_ids=tk_ids.contiguous(),
        full_lse=f_lse,
        candidates=cands,
        candidate_ids=cids_c,
        q_rows=q_c,
        temperatures=torch.tensor([1.0, 0.8], dtype=torch.float32, device=dev),
        top_ks=torch.tensor([1, 64], dtype=torch.int32, device=dev),
        top_ps=torch.tensor([1.0, 0.95], dtype=torch.float32, device=dev),
        min_ps=torch.tensor([0.0, 0.02], dtype=torch.float32, device=dev),
        coins=coins,
        coins_final=coins_f,
        starts=torch.tensor([0, blk], dtype=torch.int32, device=dev),
        vlens=torch.tensor([blk, 6], dtype=torch.int32, device=dev),
        compact_mode=True,
        need_top_p=True,
        need_min_p=True,
        softcap=50.0,
    )
    nc_tl, bo_tl, ct_tl = mg.fused_dflash_sparse_chain_accept(**kwargs_sc, impl="tilelang")
    nc_ref, bo_ref, ct_ref = mg.fused_dflash_sparse_chain_accept(**kwargs_sc, impl="torch_native")
    torch.testing.assert_close(nc_tl.cpu(), nc_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(ct_tl.cpu(), ct_ref.cpu(), rtol=0, atol=0)
    assert int(bo_tl[0].item()) == int(bo_ref[0].item())
    assert ((bo_tl >= 0) & (bo_tl < 2048)).all().item()
