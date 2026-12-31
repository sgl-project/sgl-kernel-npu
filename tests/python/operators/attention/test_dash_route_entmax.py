"""DASH router tail: 1.5-entmax selection with centered log-prior bias.

Production shape uses Unlimited-OCR-2's decode router width and 16 output
slots; the edge case keeps the minimum Triton-compatible row width. The two
output buffers are mutable keyword arguments, so ``check_accuracy`` compares
independent copies for the tested and reference implementations. The separate
inference-semantics case pins the official HF/vLLM router order: select the
top-M candidates first, then run 1.5-entmax over those M values, then keep the
hard top-k budget. Window/relative and boundary score modes use an independent
bisection-based reference or cross-backend comparison.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(64, 128, 16, 12, True)]


def generate_data(rows, width, out_slots, budget, with_img):
    scores = torch.randn(rows, width, dtype=torch.float32)
    img = None
    if with_img:
        img = (torch.rand(rows, width) < 0.3).to(torch.int8)
        img[0] = 0  # exercise the per-row fallback when the image mask is empty
    base = torch.zeros(rows, dtype=torch.int32)
    out_idx = torch.full((rows, out_slots), -7, dtype=torch.int32)
    out_bias = torch.full((rows, out_slots), 9.0, dtype=torch.float32)
    return (
        rows,
        scores,
        img,
        with_img,
        base,
        out_idx,
        out_bias,
        width,
        out_slots,
        budget,
    )


@pytest.mark.parametrize(
    "rows,width,out_slots,budget,with_img",
    [
        pytest.param(
            64,
            128,
            16,
            12,
            True,
            id="unlimited-ocr2-route-prefill-rows64-w128-m16",
        ),
        pytest.param(1, 16, 16, 4, True, id="edge-minimal-row-w16-m16-with-img"),
        pytest.param(1, 16, 16, 4, False, id="edge-minimal-row-w16-m16-no-img"),
    ],
)
def test_dash_route_entmax(rows, width, out_slots, budget, with_img):
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    (
        _rows,
        scores,
        img,
        has_img,
        base,
        out_idx,
        out_bias,
        W,
        M,
        budget,
    ) = generate_data(rows, width, out_slots, budget, with_img)
    case = (rows, width, out_slots, budget, with_img)
    executor = check_accuracy(
        dash_route_entmax,
        kwargs={
            "rows": rows,
            "scores": scores,
            "img": img,
            "has_img": has_img,
            "base": base,
            "out_idx": out_idx,
            "out_bias": out_bias,
            "W": W,
            "idx_scale": 0.5,
            "prior_floor": 1e-4,
            "sigma": 1.0,
            "budget": budget,
            "M": M,
            "block_w": width,
            "has_win": False,
            "rel": False,
        },
        mutable_kwargs=("out_idx", "out_bias"),
        standard={
            "torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4),
        },
    )
    check_performance(executor, enable_perf=case in perf_shape)


def _entmax15_threshold(z):
    """Exact 1.5-entmax threshold for a descending-score vector (sort-based)."""
    zs, _ = z.sort(descending=True)
    rho = torch.arange(1, z.numel() + 1, dtype=z.dtype, device=z.device)
    mean = zs.cumsum(0) / rho
    mean_sq = (zs * zs).cumsum(0) / rho
    ss = rho * (mean_sq - mean * mean)
    delta = ((1 - ss) / rho).clamp(min=0)
    tau = mean - delta.sqrt()
    support = int((tau <= zs).sum().clamp(min=1))
    return tau[support - 1]


def _reference_inference_route(
    *, scores, idx_scale, prior_floor, sigma, budget, out_slots
):
    """Official inference semantics (HF ``_infer_route_select`` / vLLM).

    Select the top-M candidates before entmax, compute 1.5-entmax over those M
    values, then keep the first ``budget`` candidates and center their log-prior.
    """
    rows = scores.shape[0]
    out_idx = torch.full((rows, out_slots), -1, dtype=torch.int32, device=scores.device)
    out_bias = torch.zeros(rows, out_slots, dtype=torch.float32, device=scores.device)
    for r in range(rows):
        cand = scores[r] > (-1.0e9 * 0.5)
        x = torch.where(
            cand,
            scores[r] * idx_scale,
            torch.full_like(scores[r], -1.0e4),
        )
        n_cand = int(cand.sum())
        m_eff = min(out_slots, n_cand)
        if m_eff == 0:
            continue
        xv, xi = x.topk(m_eff)
        y = (xv - xv.max()) * 0.5
        tau = _entmax15_threshold(y)
        prior = (y - tau).clamp(min=0) ** 2
        k = min(budget, m_eff)
        logp = prior[:k].clamp(min=prior_floor).log()
        out_idx[r, :k] = xi[:k].to(torch.int32)
        out_bias[r, :k] = ((logp - logp.mean()) / sigma).float()
    return out_idx, out_bias


@pytest.mark.parametrize(
    "rows,width,out_slots,budget",
    [
        pytest.param(1, 32, 16, 12, id="inference-topm-truncates-entmax"),
        pytest.param(1, 32, 32, 12, id="inference-topm-covers-all"),
    ],
)
def test_dash_route_entmax_inference_semantics(rows, width, out_slots, budget):
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    impl, _ = get_test_impls()
    require_test_impl(dash_route_entmax, impl)
    if bool(get_skip_acc_check()):
        return

    idx_scale = 128 / (128**0.5)
    # Strictly decreasing scores keep the top-M choice deterministic while
    # making the threshold differ from a full-candidate 1.5-entmax solve.
    scores = (
        torch.linspace(0.2, 0, width, dtype=torch.float32, device="cpu") / idx_scale
    )
    scores = scores.unsqueeze(0).repeat(rows, 1)
    prior_floor = 1.0e-4
    sigma = 1.0
    out_idx = torch.full((rows, out_slots), -7, dtype=torch.int32, device="npu")
    out_bias = torch.full((rows, out_slots), 9.0, dtype=torch.float32, device="npu")

    dash_route_entmax(
        rows=rows,
        scores=scores.to("npu"),
        img=None,
        has_img=False,
        base=torch.zeros(rows, dtype=torch.int32, device="npu"),
        out_idx=out_idx,
        out_bias=out_bias,
        W=width,
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=budget,
        M=out_slots,
        block_w=width,
        has_win=False,
        rel=False,
        impl=impl,
    )
    ref_idx, ref_bias = _reference_inference_route(
        scores=scores,
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=budget,
        out_slots=out_slots,
    )
    assert_accuracy(out_idx.cpu(), ref_idx)
    assert_accuracy(
        out_bias.cpu(),
        ref_bias,
        standard={"torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4)},
    )


def _bisect_entmax15_priors(xs):
    """1.5-entmax priors by bisection on the threshold (independent closed form).

    Uses p_i = max((x_i - t) / 2, 0) ** 2 with sum_i p_i = 1, equivalent to
    y = (x - max(x)) / 2, prior = max(y - tau, 0) ** 2.
    """
    x = [float(v) for v in xs]
    lo = min(x) - 10.0
    hi = max(x)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ssum = sum(max((v - mid) * 0.5, 0.0) ** 2 for v in x)
        if ssum > 1.0:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    return [max((v - tau) * 0.5, 0.0) ** 2 for v in x]


def _reference_general_route(
    scores,
    img,
    has_img,
    base,
    W,
    idx_scale,
    prior_floor,
    sigma,
    budget,
    M,
    out_width,
    block_w,
    has_win,
    rel,
):
    """Independent Python reference for windowed/relative/full route modes."""
    rows_n = int(scores.shape[0])
    ref_idx = torch.full((rows_n, out_width), -1, dtype=torch.int32)
    ref_bias = torch.zeros((rows_n, out_width), dtype=torch.float32)
    sc = scores.detach().cpu().double()
    im = img.detach().cpu() if img is not None else None
    n = min(int(block_w), int(sc.shape[1]))
    m_eff = max(1, min(M, n)) if n >= 1 else 0
    if m_eff == 0:
        return ref_idx, ref_bias
    for r in range(rows_n):
        b0 = int(base[r].item()) if has_win else 0
        all_cands, img_cands = [], []
        for j in range(n):
            off_w = (b0 + j) if has_win else j
            sc_col = j if rel else off_w
            if off_w >= W or sc_col < 0 or sc_col >= sc.shape[1]:
                continue
            s = float(sc[r, sc_col].item())
            if math.isnan(s) or math.isinf(s) or s <= -1.0e9 * 0.5:
                continue
            is_img = True
            if has_img and im is not None and 0 <= off_w < im.shape[1]:
                is_img = bool(im[r, off_w].item())
            all_cands.append((s, off_w))
            if is_img:
                img_cands.append((s, off_w))
        chosen = img_cands if (has_img and im is not None and img_cands) else all_cands
        # Distinct scores in the mode tests make this ordering unambiguous.
        chosen.sort(key=lambda item: (-item[0], item[1]))
        top = chosen[:m_eff]
        if not top:
            continue
        xs = [s * idx_scale for s, _ in top]
        priors = _bisect_entmax15_priors(xs)
        k = min(max(1, budget), len(top))
        logp = [math.log(max(p, prior_floor)) for p in priors[:k]]
        mu = sum(logp) / len(logp)
        for i in range(k):
            ref_idx[r, i] = top[i][1]
            ref_bias[r, i] = (logp[i] - mu) / sigma
    return ref_idx, ref_bias


@pytest.mark.parametrize(
    "mode",
    [
        # Window scores s < -884 scaled by idx_scale~=11.31 fall below -1e4;
        # previously the general path ranked them behind the -1e4 sentinel.
        pytest.param("window-strong-neg", id="window-base-offset-strong-neg"),
        # Window whose tail runs past W (off >= W) and a row with no candidates.
        pytest.param("window-edge-empty", id="window-partial-out-of-w-empty-row"),
        # Window-relative narrow scores buffer with base offsets into img.
        pytest.param("relative-win", id="relative-narrow-scores-base-offset"),
        # has_win=False but n = min(block_w, scores.width) > W selects the
        # general path too.
        pytest.param("wide-n-general", id="general-path-n-larger-than-w"),
    ],
)
def test_dash_route_entmax_window_relative_modes(mode):
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    torch.manual_seed(2026)
    idx_scale = 128 / (128**0.5)
    budget, M, out_w = 12, 16, 24
    has_img = mode == "relative-win"
    if mode == "window-strong-neg":
        rows, W, scores_w, block_w = 4, 128, 128, 64
        has_win, rel = True, False
        bases = [8, 40, 96, 100]
        base = torch.tensor(bases, dtype=torch.int32, device="npu")
        scores = torch.full((rows, scores_w), -1.0e9, device="npu")
        for r, b in enumerate(bases):
            # 20 distinct strongly negative candidate scores (< -884 raw).
            scores[r, b : b + 20] = (
                -1500.0 - torch.arange(20, device="npu").float() * 1.5 - r
            )
    elif mode == "window-edge-empty":
        rows, W, scores_w, block_w = 4, 128, 128, 64
        has_win, rel = True, False
        base = torch.tensor([0, 100, 60, 32], dtype=torch.int32, device="npu")
        scores = torch.randn(rows, scores_w, device="npu") * 3.0
        scores[2] = -1.0e9  # row 2 has zero candidates everywhere
    elif mode == "relative-win":
        rows, W, scores_w, block_w = 4, 128, 32, 32
        has_win, rel = True, True
        base = torch.tensor([8, 32, 120, 0], dtype=torch.int32, device="npu")
        scores = torch.randn(rows, scores_w, device="npu") * 2.0
        img = torch.zeros(rows, W, device="npu", dtype=torch.int8)
        img[:, 8:64] = 1
        img[3] = 0  # row 3 image mask empty -> falls back to all candidates
    else:
        rows, W, scores_w, block_w = 3, 128, 160, 160
        has_win, rel = False, False
        base = torch.zeros(rows, dtype=torch.int32, device="npu")
        scores = torch.full((rows, scores_w), -1.0e9, device="npu")
        for r in range(rows):
            scores[r, :10] = -1600.0 - torch.arange(10, device="npu").float() * 2.0 - r

    if mode != "relative-win":
        img = None
    kwargs = dict(
        rows=rows,
        scores=scores,
        img=img,
        has_img=has_img and img is not None,
        base=base,
        W=W,
        idx_scale=idx_scale,
        prior_floor=1e-4,
        sigma=1.2,
        budget=budget,
        M=M,
        block_w=block_w,
        has_win=has_win,
        rel=rel,
    )
    skip_accuracy = bool(get_skip_acc_check())
    accuracy_checked = False
    if not skip_accuracy:
        actual_idx = torch.full((rows, out_w), -7, dtype=torch.int32, device="npu")
        actual_bias = torch.full((rows, out_w), 9.0, dtype=torch.float32, device="npu")
        dash_route_entmax(
            out_idx=actual_idx, out_bias=actual_bias, impl="torch_native", **kwargs
        )
        ref_idx, ref_bias = _reference_general_route(
            scores,
            img,
            kwargs["has_img"],
            base,
            W,
            idx_scale,
            1e-4,
            1.2,
            budget,
            M,
            out_w,
            block_w,
            has_win,
            rel,
        )
        assert_accuracy(actual_idx, ref_idx.to(actual_idx.device))
        assert_accuracy(
            actual_bias,
            ref_bias.to(actual_bias.device),
            standard={"torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4)},
        )
        accuracy_checked = True

    perf_kwargs = dict(
        kwargs,
        out_idx=torch.full((rows, out_w), -1, dtype=torch.int32, device="npu"),
        out_bias=torch.zeros((rows, out_w), dtype=torch.float32, device="npu"),
    )
    executor = make_executor(
        dash_route_entmax,
        kwargs=perf_kwargs,
        impl="torch_native",
        impl_ref="independent_bisect_reference",
        accuracy_checked=accuracy_checked,
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("wide-output-buffer", id="triton-out-wider-than-m-pads-tail"),
        pytest.param("below-sentinel-candidates", id="triton-candidates-below-1e4"),
        pytest.param("neg-clamp-tie-scores", id="triton-neg-clamp-tie-scores"),
    ],
)
def test_dash_route_entmax_triton_boundaries(case):
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    torch.manual_seed(314)
    rows, width, W, M, budget = 4, 128, 128, 16, 12
    base = torch.zeros(rows, dtype=torch.int32, device="npu")

    if case in ("wide-output-buffer", "below-sentinel-candidates"):
        out_w = 32 if case == "wide-output-buffer" else M
        if case == "wide-output-buffer":
            # out_w > M: both triton and torch_native must pad columns [M, out_w).
            scores = torch.randn(rows, width, dtype=torch.float32, device="npu")
        else:
            # Valid candidates (s > -5e8) below -1e4 must beat -1e4 non-candidates.
            scores = torch.full(
                (rows, width), -1.0e9, dtype=torch.float32, device="npu"
            )
            scores[:, 30:50] = -20000.0 - torch.arange(20, device="npu").float() * 3.0
        out_idx = torch.full((rows, out_w), -7, dtype=torch.int32, device="npu")
        out_bias = torch.full((rows, out_w), 9.0, dtype=torch.float32, device="npu")
        executor = check_accuracy(
            dash_route_entmax,
            kwargs=dict(
                rows=rows,
                scores=scores,
                img=None,
                has_img=False,
                base=base,
                out_idx=out_idx,
                out_bias=out_bias,
                W=W,
                idx_scale=11.3137 if case == "wide-output-buffer" else 1.0,
                prior_floor=1e-4,
                sigma=1.0,
                budget=budget,
                M=M,
                block_w=width,
                has_win=False,
                rel=False,
            ),
            mutable_kwargs=("out_idx", "out_bias"),
            impl="triton",
            impl_ref="torch_native",
            standard={"torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4)},
        )
        check_performance(executor, enable_perf=False)
        return

    out_w = M
    # Legal scores at the -ACT_CLAMP = -1e4 boundary create exact ties at
    # the entmax sentinel value; every candidate must still be packable.
    scores = torch.full((rows, width), -1.0e4, dtype=torch.float32, device="npu")
    scores[:, 20] = -9999.0

    # Exact ties have unspecified top-M permutation between backends, so
    # compare sorted packed outputs plus exact set/count of selected indices.
    skip_accuracy = bool(get_skip_acc_check())
    accuracy_checked = False
    tri_common = dict(
        rows=rows,
        scores=scores,
        img=None,
        has_img=False,
        base=base,
        W=W,
        idx_scale=1.0,
        prior_floor=1e-4,
        sigma=1.0,
        budget=budget,
        M=M,
        block_w=width,
        has_win=False,
        rel=False,
    )
    if not skip_accuracy:
        oi_t = torch.full((rows, out_w), -7, dtype=torch.int32, device="npu")
        ob_t = torch.full((rows, out_w), 9.0, dtype=torch.float32, device="npu")
        oi_n = oi_t.clone()
        ob_n = ob_t.clone()
        dash_route_entmax(out_idx=oi_t, out_bias=ob_t, impl="triton", **tri_common)
        dash_route_entmax(
            out_idx=oi_n, out_bias=ob_n, impl="torch_native", **tri_common
        )
        assert_accuracy(
            oi_t.sort(dim=-1, descending=True).values,
            oi_n.sort(dim=-1, descending=True).values,
        )
        assert_accuracy(
            ob_t.sort(dim=-1, descending=True).values,
            ob_n.sort(dim=-1, descending=True).values,
            standard={"torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4)},
        )
        # The row has 64 candidate slots >= -1e4; budget=12 must all be packed.
        assert (oi_t[:, :12] >= 0).all()
        accuracy_checked = True

    perf_common = dict(
        tri_common,
        out_idx=torch.full((rows, out_w), -1, dtype=torch.int32, device="npu"),
        out_bias=torch.zeros((rows, out_w), dtype=torch.float32, device="npu"),
    )
    executor = make_executor(
        dash_route_entmax,
        kwargs=perf_common,
        impl="triton",
        impl_ref="torch_native",
        accuracy_checked=accuracy_checked,
    )
    check_performance(executor, enable_perf=False)


def test_dash_route_entmax_sentinel_candidate_at_clamp():
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    impl, _ = get_test_impls()
    require_test_impl(dash_route_entmax, impl)
    if bool(get_skip_acc_check()):
        return

    rows, width, out_slots, budget, M = 1, 8, 4, 4, 4
    scores = torch.full((rows, width), -1.0e9, dtype=torch.float32, device="npu")
    scores[0, 5] = -1.0e4
    scores[0, 6] = 0.0
    scores[0, 7] = 0.1
    idx_scale = 0.5
    prior_floor = 1.0e-4
    sigma = 1.0
    out_idx = torch.full((rows, out_slots), -7, dtype=torch.int32, device="npu")
    out_bias = torch.full((rows, out_slots), 9.0, dtype=torch.float32, device="npu")
    dash_route_entmax(
        rows=rows,
        scores=scores,
        img=None,
        has_img=False,
        base=torch.zeros(rows, dtype=torch.int32, device="npu"),
        out_idx=out_idx,
        out_bias=out_bias,
        W=width,
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=budget,
        M=M,
        block_w=width,
        has_win=False,
        rel=False,
        impl=impl,
    )
    ref_idx, ref_bias = _reference_inference_route(
        scores=scores.cpu(),
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=budget,
        out_slots=out_slots,
    )
    assert_accuracy(out_idx.cpu(), ref_idx)
    assert_accuracy(
        out_bias.cpu(),
        ref_bias,
        standard={"torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4)},
    )


def test_dash_route_entmax_triton_effective_width():
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    rows, width, W, block_w, out_slots, budget, M = 2, 10, 16, 16, 4, 4, 4
    scores = torch.randn(rows, width, dtype=torch.float32)
    out_idx = torch.full((rows, out_slots), -7, dtype=torch.int32)
    out_bias = torch.full((rows, out_slots), 9.0, dtype=torch.float32)
    executor = check_accuracy(
        dash_route_entmax,
        kwargs={
            "rows": rows,
            "scores": scores,
            "img": None,
            "has_img": False,
            "base": torch.zeros(rows, dtype=torch.int32),
            "out_idx": out_idx,
            "out_bias": out_bias,
            "W": W,
            "idx_scale": 0.5,
            "prior_floor": 1e-4,
            "sigma": 1.0,
            "budget": budget,
            "M": M,
            "block_w": block_w,
            "has_win": False,
            "rel": False,
        },
        mutable_kwargs=("out_idx", "out_bias"),
        standard={
            "torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4),
        },
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "width,M",
    [
        pytest.param(32, 12, id="triton-rejects-non-power-of-two-m12"),
        pytest.param(256, 128, id="triton-rejects-m-above-64"),
    ],
)
@pytest.mark.extra_checks
def test_dash_route_entmax_unsupported_triton_m(width, M):
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    rows, out_slots = 1, M
    scores = torch.randn(rows, width, dtype=torch.float32, device="npu")
    base = torch.zeros(rows, dtype=torch.int32, device="npu")
    common = dict(
        rows=rows,
        scores=scores,
        img=None,
        has_img=False,
        base=base,
        W=width,
        idx_scale=0.5,
        prior_floor=1e-4,
        sigma=1.0,
        budget=8,
        M=M,
        block_w=width,
        has_win=False,
        rel=False,
    )
    out_idx = torch.full((rows, out_slots), -7, dtype=torch.int32, device="npu")
    out_bias = torch.full((rows, out_slots), 9.0, dtype=torch.float32, device="npu")
    with pytest.raises(ValueError):
        dash_route_entmax(out_idx=out_idx, out_bias=out_bias, impl="triton", **common)

    if not bool(get_skip_acc_check()):
        # auto must fall back to torch_native instead of failing in Triton.
        oi_auto = torch.full((rows, out_slots), -7, dtype=torch.int32, device="npu")
        ob_auto = torch.full((rows, out_slots), 9.0, dtype=torch.float32, device="npu")
        oi_ref = torch.full((rows, out_slots), -7, dtype=torch.int32, device="npu")
        ob_ref = torch.full((rows, out_slots), 9.0, dtype=torch.float32, device="npu")
        dash_route_entmax(out_idx=oi_auto, out_bias=ob_auto, impl="auto", **common)
        dash_route_entmax(
            out_idx=oi_ref, out_bias=ob_ref, impl="torch_native", **common
        )
        assert_accuracy(oi_auto, oi_ref)
        assert_accuracy(
            ob_auto,
            ob_ref,
            standard={"torch.float32": AccuracyStandard(atol=2e-4, rtol=1e-4)},
        )


@pytest.mark.extra_checks
def test_dash_route_entmax_rejects_triton_block_width_above_limit():
    from sgl_kernel_npu.operators.attention import dash_route_entmax

    rows, width, out_slots = 4, 8192, 16
    scores = torch.randn(rows, width, dtype=torch.float32, device="npu")
    out_idx = torch.full((rows, out_slots), -7, dtype=torch.int32, device="npu")
    out_bias = torch.full((rows, out_slots), 9.0, dtype=torch.float32, device="npu")
    with pytest.raises(ValueError):
        dash_route_entmax(
            rows=rows,
            scores=scores,
            img=None,
            has_img=False,
            base=torch.zeros(rows, dtype=torch.int32, device="npu"),
            out_idx=out_idx,
            out_bias=out_bias,
            W=width,
            idx_scale=0.5,
            prior_floor=1e-4,
            sigma=1.0,
            budget=12,
            M=out_slots,
            block_w=width,
            has_win=False,
            rel=False,
            impl="triton",
        )
