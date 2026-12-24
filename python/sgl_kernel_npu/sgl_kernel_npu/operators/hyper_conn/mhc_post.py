"""Inference mHC post mapping, with the CANN public argument order."""

from ..utils.cann import detect_cann_version
from ..utils.grad import detach_tensors
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_cann_930_fn = None
_cann_fn = None
_torch_native_fn = None


@register_impl("hyper_conn.mhc_post", "auto")
@register_impl("hyper_conn.mhc_post", "cann_ops_transformer")
def _cann_impl(x, h_res, h_out, h_post):
    global _cann_930_fn, _cann_fn
    if detect_cann_version().startswith("9.3."):
        if _cann_930_fn is None:
            from cann_ops_transformer.ops import mhc_post as system_mhc_post

            _cann_930_fn = system_mhc_post
        op = _cann_930_fn
    else:
        if _cann_fn is None:
            from ..._third_party.sgl_ops_transformer.ops import mhc_post

            _cann_fn = mhc_post
        op = _cann_fn
    return op(x, h_res, h_out, h_post)


@register_impl("hyper_conn.mhc_post", "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_post import mhc_post

        _torch_native_fn = mhc_post
    return _torch_native_fn(*args)


@register_operator("hyper_conn.mhc_post")
def mhc_post(x, h_res, h_out, h_post, *, impl="auto"):
    """Return [T,N,D] post-mapped streams; auto selects the CANN binding.

    x is [T,N,D], h_res [T,N,N], h_out [T,D], and h_post [T,N].
    Input constraints and output dtype are delegated to the selected backend.
    y[t,i,d] = h_post[t,i]*h_out[t,d] + sum_j h_res[t,j,i]*x[t,j,d].
    Inputs requiring gradients are detached before backend dispatch, even when
    gradients are enabled. This inference-only operator does not propagate gradients.
    """
    x, h_res, h_out, h_post = detach_tensors(x, h_res, h_out, h_post)
    impl_fn = get_impl_by_name("hyper_conn.mhc_post", impl)
    return impl_fn(x, h_res, h_out, h_post)
