"""DASH router tail: 1.5-entmax selection with centered log-prior bias.

Production shape uses Unlimited-OCR-2's decode router width and 16 output
slots; the edge case keeps the minimum Triton-compatible row width. The two
output buffers are mutable keyword arguments, so ``check_accuracy`` compares
independent copies for the tested and reference implementations.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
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
