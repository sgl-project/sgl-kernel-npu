"""Registered implementations for the fused Ascend 950 mHC boundary."""

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.grad import detach_tensors
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_torch_native_fn = None


def _validate_inputs(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
):
    tensors = (x, residual, pre, post, comb, fn, scale, base, weight)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("mhc_mega_boundary requires torch.Tensor inputs")
    device = x.device
    if device.type != "npu" or any(tensor.device != device for tensor in tensors):
        raise ValueError("all tensors must be on the same NPU")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all tensors must be contiguous")

    if x.ndim != 2:
        raise ValueError("x must have shape [T, C]")
    rows, hidden = x.shape
    if rows < 1 or hidden < 1:
        raise ValueError("x must have at least one token and one hidden element")
    if x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        raise TypeError("x and residual must be BF16")
    if weight.dtype != torch.bfloat16:
        raise TypeError("weight must be BF16")
    if residual.ndim != 3:
        raise ValueError("residual must have shape [T, n, C]")
    hc_mult = residual.shape[1]
    if residual.shape != (rows, hc_mult, hidden):
        raise ValueError("residual must have shape [T, n, C] matching x")
    if hc_mult < 1:
        raise ValueError("residual must have at least one stream")
    if pre.shape != (rows, hc_mult) or post.shape != (rows, hc_mult):
        raise ValueError("pre and post must have shape [T, n]")
    if comb.shape != (rows, hc_mult, hc_mult):
        raise ValueError("comb must have shape [T, n, n]")
    width = hc_mult * (hc_mult + 2)
    if fn.shape != (width, hc_mult * hidden):
        raise ValueError("fn must have shape [n * (n + 2), n * C]")
    if scale.shape != (3,) or base.shape != (width,):
        raise ValueError("scale must have shape [3] and base shape [n * (n + 2)]")
    if weight.shape != (hidden,):
        raise ValueError("weight must have shape [C]")
    if any(t.dtype != torch.float32 for t in (pre, post, comb, fn, scale, base)):
        raise TypeError("pre, post, comb, fn, scale and base must be FP32")
    if (
        isinstance(sinkhorn_iters, bool)
        or not isinstance(sinkhorn_iters, int)
        or sinkhorn_iters < 1
    ):
        raise ValueError("sinkhorn_iters must be a positive integer")
    if rms_eps <= 0 or hc_eps <= 0 or norm_eps <= 0:
        raise ValueError("rms_eps, hc_eps and norm_eps must be positive")


def _get_deep_gemm_kernel(device):
    try:
        if get_hardware().generation != Generation.ARCH35:
            return None
        import deep_gemm

        kernel = deep_gemm.mega_mhc
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    if not callable(kernel):
        return None
    try:
        with torch.get_device_module(device).device(device):
            if deep_gemm.get_num_sms() != 32:
                return None
    except (AttributeError, OSError, RuntimeError):
        return None
    return kernel


def mhc_mega_boundary_available(device):
    """Whether the auto DeepGEMM-Ascend backend can serve this NPU device."""
    return _get_deep_gemm_kernel(device) is not None


@register_impl(
    "hyper_conn.mhc_mega_boundary",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "hyper_conn.mhc_mega_boundary",
    "deep_gemm",
    supported_generations={Generation.ARCH35},
)
def _deep_gemm_mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
):
    kernel = _get_deep_gemm_kernel(x.device)
    if kernel is None:
        raise RuntimeError(
            "mhc_mega_boundary requires ARCH35, deep_gemm.mega_mhc and 32 AI cores"
        )

    rows = x.shape[0]
    hc_mult = residual.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_pre = torch.empty((rows, hc_mult, 1), device=x.device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty_like(comb)
    kernel(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=hc_mult,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
    )
    return updated, normalized, (next_pre.squeeze(-1), next_post.squeeze(-1), next_comb)


@register_impl("hyper_conn.mhc_mega_boundary", "torch_native")
def _torch_native_mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_mega_boundary import (
            mhc_mega_boundary,
        )

        _torch_native_fn = mhc_mega_boundary
    return _torch_native_fn(
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
    )


@register_operator("hyper_conn.mhc_mega_boundary")
def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    *,
    impl="auto",
):
    """Fuse the mHC residual update, next collapse/norm and next mix statistics.

    The collapse uses the carried ``pre`` weights, not the next statistics
    produced from the updated residual. Returns ``(updated, normalized,
    (next_pre, next_post, next_comb))``. ``auto`` selects ``deep_gemm`` on
    supported ARCH35 devices with 32 AI cores; ``torch_native`` is an eager
    correctness reference. Inference-only inputs are detached before dispatch.
    """
    tensors = (x, residual, pre, post, comb, fn, scale, base, weight)
    tensors = detach_tensors(*tensors)
    x, residual, pre, post, comb, fn, scale, base, weight = tensors
    _validate_inputs(
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
    )
    return get_impl_by_name("hyper_conn.mhc_mega_boundary", impl)(
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
    )
