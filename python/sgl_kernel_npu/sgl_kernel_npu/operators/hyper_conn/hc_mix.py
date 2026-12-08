"""Public operators for the QSA/PLE/HC model contracts."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available

_hc_mix_tilelang_mod = None
_hc_mix_triton_fn = None
_hc_mix_torch_fn = None
SUPPORTS_GENERAL_SHAPES = True


def _get_tilelang_mod():
    global _hc_mix_tilelang_mod
    if _hc_mix_tilelang_mod is None:
        from ...implementation.tilelang.hyper_conn import hc as mod

        _hc_mix_tilelang_mod = mod
    return _hc_mix_tilelang_mod


@register_impl(
    "hyper_conn.hc_mix",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _hc_mix_auto_arch35(x, down, up, hc, hs, return_extra_rows=0):
    if return_extra_rows == 0 and tilelang_available():
        mod = _get_tilelang_mod()
        if mod.can_run_mix(x, down, up, hc, hs):
            return mod.mix(x, down, up, hc, hs)
    return _hc_mix_triton(x, down, up, hc, hs, return_extra_rows=return_extra_rows)


@register_impl(
    "hyper_conn.hc_mix",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _hc_mix_tilelang(x, down, up, hc, hs, return_extra_rows=0):
    if return_extra_rows != 0:
        raise ValueError("TileLang hc_mix does not support return_extra_rows > 0")
    return _get_tilelang_mod().mix(x, down, up, hc, hs)


@register_impl(
    "hyper_conn.hc_mix",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "hyper_conn.hc_mix",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_mix_triton(x, down, up, hc, hs, return_extra_rows=0):
    global _hc_mix_triton_fn
    if _hc_mix_triton_fn is None:
        from ...implementation.triton.hyper_conn.hc import mix

        _hc_mix_triton_fn = mix
    return _hc_mix_triton_fn(x, down, up, hc, hs, return_extra_rows=return_extra_rows)


@register_impl(
    "hyper_conn.hc_mix",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_mix_torch(x, down, up, hc, hs, return_extra_rows=0):
    global _hc_mix_torch_fn
    if _hc_mix_torch_fn is None:
        from ...implementation.torch_native.hyper_conn.hc import mix

        _hc_mix_torch_fn = mix
    return _hc_mix_torch_fn(x, down, up, hc, hs, return_extra_rows=return_extra_rows)


@register_operator("hyper_conn.hc_mix")
def hc_mix(x, down, up, hc, hs, *, return_extra_rows=0, impl="auto"):
    """Mix hc hyper-connection streams using learned sigmoid gates.

    x is contiguous BF16 [R, hc*hs], down is BF16 [L, hc*hs] (or [>=L+extra, hc*hs]
    when return_extra_rows > 0), and up is BF16 [hc*hs, L] on the same NPU for
    positive integers (hc, hs, L).
    Compute h = SiLU(x @ down[:L].T / hc), then average x * sigmoid(h @ up.T)
    across the hc groups in FP32. Return a new contiguous BF16 [R, hs] tensor
    without modifying inputs (or (out, extra) when return_extra_rows > 0). impl
    defaults to auto, preferring TileLang on arch35 when alignment/UB constraints
    are satisfied and falling back to Triton.

    torch_native is an independent accuracy reference for use outside graph
    capture; it is never selected automatically after a failure.
    """
    return get_impl_by_name("hyper_conn.hc_mix", impl)(
        x, down, up, hc, hs, return_extra_rows=return_extra_rows
    )


hc_mix.SUPPORTS_GENERAL_SHAPES = True
