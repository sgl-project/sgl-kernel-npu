"""Inference mHC projection and Sinkhorn normalization."""

from ..utils.cann import detect_cann_version
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_cann_930_fn = None
_cann_fn = None
_torch_native_fn = None


@register_impl("hyper_conn.mhc_pre_sinkhorn", "auto")
@register_impl("hyper_conn.mhc_pre_sinkhorn", "cann_ops_transformer")
def _cann_impl(x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps):
    global _cann_930_fn, _cann_fn
    if detect_cann_version().startswith("9.3."):
        if _cann_930_fn is None:
            from cann_ops_transformer.ops import (
                mhc_pre_sinkhorn as system_mhc_pre_sinkhorn,
            )

            _cann_930_fn = system_mhc_pre_sinkhorn
        op = _cann_930_fn
    else:
        if _cann_fn is None:
            from ..._third_party.sgl_ops_transformer.ops import mhc_pre_sinkhorn

            _cann_fn = mhc_pre_sinkhorn
        op = _cann_fn
    # The CANN wrapper takes BSND, even for packed tokens.
    y, post, comb = op(
        x.unsqueeze(1), phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps
    )
    return y.squeeze(1), post.squeeze(1), comb.squeeze(1)


@register_impl("hyper_conn.mhc_pre_sinkhorn", "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_pre_sinkhorn import (
            mhc_pre_sinkhorn,
        )

        _torch_native_fn = mhc_pre_sinkhorn
    return _torch_native_fn(*args)


@register_operator("hyper_conn.mhc_pre_sinkhorn")
def mhc_pre_sinkhorn(
    x,
    phi,
    alpha,
    bias,
    hc_mult=4,
    num_iters=20,
    hc_eps=1e-6,
    norm_eps=1e-6,
    *,
    impl="auto",
):
    """Project [T,N,D] streams; auto selects the CANN binding.

    phi has shape [(2+N)*N,N*D], alpha [3], and bias [(2+N)*N].
    Returns (hin [T,D], hpost [T,N], hres [T,N*N]), preserving vendor
    output dtypes. Input constraints are delegated to the selected backend.
    No output layer normalization is fused.
    """
    impl_fn = get_impl_by_name("hyper_conn.mhc_pre_sinkhorn", impl)
    return impl_fn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps)
