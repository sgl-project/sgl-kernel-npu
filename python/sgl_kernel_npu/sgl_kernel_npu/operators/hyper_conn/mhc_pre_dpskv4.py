"""Public mhc_pre operator with registered implementations."""

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_cann_930_fn = None
_cann_920_fn = None
_cann_920_v2_fn = None
_cann_920_sinkhorn_v2_fn = None
_cann_910_fn = None
_torch_native_fn = None


@register_impl("hyper_conn.mhc_pre_dpskv4", "auto")
def _auto_mhc_pre(x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps):
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        return _cann_9_1_mhc_pre(
            x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
        )
    if cann_version.startswith("9.2."):
        return _cann_mhc_pre(
            x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
        )
    if cann_version.startswith("9.3."):
        return _cann_9_3_mhc_pre_sinkhorn(
            x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
        )
    raise RuntimeError(
        f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
    )


@register_impl("hyper_conn.mhc_pre_dpskv4", "cann_ops_transformers_cann920")
def _cann_mhc_pre(x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps):
    global _cann_920_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.2."):
        raise RuntimeError(
            f"This implementation requires CANN 9.2.x, got {cann_version}"
        )
    if _cann_920_fn is None:
        from ..._third_party.sgl_ops_transformer_dsv4 import ops

        _cann_920_fn = ops.mhc_pre_sinkhorn

    return _call_mhc_pre_sinkhorn(
        _cann_920_fn, x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
    )


@register_impl("hyper_conn.mhc_pre_dpskv4", "cann_ops_transformers_cann930")
def _cann_9_3_mhc_pre_sinkhorn(
    x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
):
    global _cann_930_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.3."):
        raise RuntimeError(
            f"This implementation requires CANN 9.3.x, got {cann_version}"
        )
    if _cann_930_fn is None:
        from cann_ops_transformer.ops import mhc_pre_sinkhorn

        _cann_930_fn = mhc_pre_sinkhorn

    return _call_mhc_pre_sinkhorn(
        _cann_930_fn, x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
    )


def _call_mhc_pre_sinkhorn(
    op, x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
):
    shape = x.shape
    h_in, h_post, h_res = op(
        x.reshape(-1, 1, hc_mult, shape[-1]),
        fn,
        scale,
        base,
        hc_mult,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    )
    return (
        h_in.reshape(-1, shape[-1]).to(x.dtype),
        h_post.reshape(-1, hc_mult),
        h_res.reshape(-1, hc_mult, hc_mult),
    )


@register_impl("hyper_conn.mhc_pre_dpskv4", "cann_recipes_infer_cann910")
def _cann_9_1_mhc_pre(
    x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps
):
    global _cann_910_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.1."):
        raise RuntimeError(
            f"This implementation requires CANN 9.1.x, got {cann_version}"
        )
    if _cann_910_fn is None:
        from ..._third_party.sgl_cann_recipes_infer import npu_hc_pre

        _cann_910_fn = npu_hc_pre

    y, post, comb = _cann_910_fn(
        x,
        fn,
        scale,
        base,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=sinkhorn_iters,
        norm_eps=rms_norm_eps,
        hc_eps=hc_eps,
    )
    return y.to(x.dtype), post, comb


@register_impl(
    "hyper_conn.mhc_pre_dpskv4",
    "cann_recipes_infer_cann920",
    supported_generations={Generation.ARCH35},
)
def _cann_9_2_mhc_pre_v2(
    x,
    fn,
    scale,
    base,
    hc_mult,
    sinkhorn_iters,
    hc_eps,
    rms_norm_eps,
    *,
    pre_mix=None,
    return_pre=False,
):
    global _cann_920_v2_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith(("9.2.", "9.3.")):
        raise RuntimeError(
            f"This implementation requires CANN 9.2.x or 9.3.x, got {cann_version}"
        )
    if _cann_920_v2_fn is None:
        from ..._third_party.sgl_cann_recipes_infer import npu_hc_pre_v2

        _cann_920_v2_fn = npu_hc_pre_v2
    y, post, comb, pre = _cann_920_v2_fn(
        x,
        fn,
        scale,
        base,
        pre_mix,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=sinkhorn_iters,
        norm_eps=rms_norm_eps,
        hc_eps=hc_eps,
    )
    y = y.to(x.dtype)
    return (y, post, comb, pre) if return_pre else (y, post, comb)


@register_impl("hyper_conn.mhc_pre_dpskv4", "cann_ops_transformers_cann920_v2")
def _cann_mhc_pre_sinkhorn_v2(
    x,
    fn,
    scale,
    base,
    hc_mult,
    sinkhorn_iters,
    hc_eps,
    rms_norm_eps,
    *,
    pre_mix=None,
    return_pre=False,
):
    global _cann_920_sinkhorn_v2_fn
    if _cann_920_sinkhorn_v2_fn is None:
        from ..._third_party.sgl_ops_transformer_experimental.ops.mhc.mhc_pre_sinkhorn_v2.mhc_pre_sinkhorn_v2 import (
            mhc_pre_sinkhorn_v2_op_builder,
        )

        _cann_920_sinkhorn_v2_fn = (
            mhc_pre_sinkhorn_v2_op_builder.load().mhc_pre_sinkhorn_v2
        )
    y, post, comb, pre, *_ = _cann_920_sinkhorn_v2_fn(
        x,
        fn,
        scale,
        base,
        hc_mult,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        # Supplying pre_mix already requests hPre, without the backward outputs.
        outFlag=return_pre and pre_mix is None,
        preMix=pre_mix,
        enableHf32=True,
    )
    output = y, post, comb.view(x.shape[0], hc_mult, hc_mult)
    return (*output, pre) if return_pre else output


@register_impl("hyper_conn.mhc_pre_dpskv4", "torch_native")
def _torch_mhc_pre(
    x,
    fn,
    scale,
    base,
    hc_mult,
    sinkhorn_iters,
    hc_eps,
    rms_norm_eps,
    *,
    pre_mix=None,
    return_pre=False,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_pre_dpskv4 import (
            mhc_pre_dpskv4,
        )

        _torch_native_fn = mhc_pre_dpskv4

    outputs = _torch_native_fn(
        x,
        fn,
        scale,
        base,
        hc_mult,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        pre_mix=pre_mix,
    )
    return outputs if return_pre else outputs[:3]


@register_operator("hyper_conn.mhc_pre_dpskv4")
def mhc_pre_dpskv4(
    x,
    fn,
    scale,
    base,
    hc_mult,
    sinkhorn_iters,
    hc_eps,
    rms_norm_eps,
    *,
    pre_mix=None,
    return_pre=False,
    impl="auto",
):
    """Return mixed activation, post weights and residual mixing matrix; input layernorm remains separate.

    pre_mix optionally supplies the [T,n] FP32 weights used to accumulate y, and
    return_pre appends the computed pre weights as a fourth output. Auto selects
    CANN Sinkhorn V2 on both architectures when either option is requested.
    Calls without these options use the SDK-selected DSV4 backend.
    torch_native is an eager correctness reference, not a graph fallback.

    impl: auto (SDK-selected), cann_ops_transformers_cann920,
    cann_ops_transformers_cann930, cann_ops_transformers_cann920_v2,
    cann_recipes_infer_cann910,
    cann_recipes_infer_cann920 (ARCH35 Recipes backend), or torch_native.
    """
    if not isinstance(return_pre, bool):
        raise TypeError("return_pre must be bool")
    needs_pre = pre_mix is not None or return_pre
    if needs_pre and impl == "auto":
        impl = "cann_ops_transformers_cann920_v2"
    if needs_pre and impl not in (
        "cann_ops_transformers_cann920_v2",
        "cann_recipes_infer_cann920",
        "torch_native",
    ):
        raise ValueError(
            "pre_mix and return_pre require impl 'cann_ops_transformers_cann920_v2', "
            f"'cann_recipes_infer_cann920', or 'torch_native', got {impl!r}"
        )
    impl_fn = get_impl_by_name("hyper_conn.mhc_pre_dpskv4", impl)
    if needs_pre:
        return impl_fn(
            x,
            fn,
            scale,
            base,
            hc_mult,
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            pre_mix=pre_mix,
            return_pre=return_pre,
        )
    return impl_fn(x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps)
