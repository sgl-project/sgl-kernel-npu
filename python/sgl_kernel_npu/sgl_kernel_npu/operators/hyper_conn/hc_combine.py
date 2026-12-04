"""Public operators for the QSA/PLE/HC model contracts."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available

_hc_combine_tilelang_mod = None
_hc_combine_triton_fn = None
_hc_combine_torch_fn = None
SUPPORTS_GENERAL_SHAPES = True


def _get_tilelang_mod():
    global _hc_combine_tilelang_mod
    if _hc_combine_tilelang_mod is None:
        from ...implementation.tilelang.hyper_conn import hc as mod

        _hc_combine_tilelang_mod = mod
    return _hc_combine_tilelang_mod


@register_impl(
    "hyper_conn.hc_combine",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _hc_combine_auto_arch35(
    block, residual, normed, weight, hc, hs, norm_weight=None, norm_eps=1e-6
):
    if tilelang_available():
        mod = _get_tilelang_mod()
        if mod.can_run_combine(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        ):
            return mod.combine(
                block,
                residual,
                normed,
                weight,
                hc,
                hs,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
            )
    return _hc_combine_triton(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


@register_impl(
    "hyper_conn.hc_combine",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _hc_combine_tilelang(
    block, residual, normed, weight, hc, hs, norm_weight=None, norm_eps=1e-6
):
    return _get_tilelang_mod().combine(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


@register_impl(
    "hyper_conn.hc_combine",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "hyper_conn.hc_combine",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_combine_triton(
    block, residual, normed, weight, hc, hs, norm_weight=None, norm_eps=1e-6
):
    global _hc_combine_triton_fn
    if _hc_combine_triton_fn is None:
        from ...implementation.triton.hyper_conn.hc import combine

        _hc_combine_triton_fn = combine
    return _hc_combine_triton_fn(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


@register_impl(
    "hyper_conn.hc_combine",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_combine_torch(
    block, residual, normed, weight, hc, hs, norm_weight=None, norm_eps=1e-6
):
    global _hc_combine_torch_fn
    if _hc_combine_torch_fn is None:
        from ...implementation.torch_native.hyper_conn.hc import combine

        _hc_combine_torch_fn = combine
    return _hc_combine_torch_fn(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


@register_operator("hyper_conn.hc_combine")
def hc_combine(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    *,
    norm_weight=None,
    norm_eps=1e-6,
    impl="auto",
):
    """Add a gated block output to hc residual groups.

    block is contiguous BF16 [R, hs]; residual and normed are BF16 [R, hc*hs];
    weight is BF16 [hc, hc*hs] on the same NPU for positive integers (hc, hs).
    Let gate = 2*sigmoid(normed@weight.T / hc). Each residual group receives
    the same block with its own gate:
        out[r, h*hs+d] = residual[r, h*hs+d] + gate[r, h]*block[r, d]
    Return a new BF16 [R, hc*hs] tensor. When optional norm_weight (BF16
    [hc*hs]) is provided, also fuse the next-layer hc x hs Grouped Gemma
    RMSNorm on the BF16 combined residual and return (out, out_normed).
    impl defaults to auto, preferring TileLang on arch35 when alignment/UB
    constraints are satisfied and falling back to Triton.

    torch_native is an independent accuracy reference for use outside graph
    capture; it is never selected automatically after a failure.
    """
    return get_impl_by_name("hyper_conn.hc_combine", impl)(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


hc_combine.SUPPORTS_GENERAL_SHAPES = True
