"""DASH router tail: 1.5-entmax selection with centered log-prior bias.

Production shape uses Unlimited-OCR-2's decode router width and 16 output
slots; the edge case keeps the minimum Triton-compatible row width. The two
output buffers are mutable keyword arguments, so ``check_accuracy`` compares
independent copies for the tested and reference implementations. The separate
inference-semantics case pins the official HF/vLLM router order: select the
top-M candidates first, then run 1.5-entmax over those M values, then keep the
hard top-k budget.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(64, 128, 16, 12, False)]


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
            False,
            id="unlimited-ocr2-route-prefill-rows64-w128-m16",
        ),
        pytest.param(1, 16, 16, 4, True, id="edge-minimal-row-w16-m16-with-img"),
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
