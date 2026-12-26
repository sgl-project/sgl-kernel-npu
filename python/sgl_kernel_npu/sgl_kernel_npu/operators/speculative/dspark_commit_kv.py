"""Three-stage DSpark projection and V4 ring update."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "speculative.dspark_commit_kv"
_triton_fn = None
_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
def _triton(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.dspark_commit_kv import (
            dspark_commit_kv,
        )

        _triton_fn = dspark_commit_kv
    return _triton_fn(*args)


@register_impl(_OP, "torch_native")
def _native(*args):
    global _native_fn
    if _native_fn is None:
        from ...implementation.torch_native.speculative.dspark_commit_kv import (
            dspark_commit_kv,
        )

        _native_fn = dspark_commit_kv
    return _native_fn(*args)


@register_operator(_OP)
def dspark_commit_kv(
    x, weight, weight_scale, gamma, cos, sin, slots, *, caches, eps=1e-6, impl="auto"
):
    """Project and commit three DSpark stages. Auto selects CANN + Triton.

    x is BF16 [T,D]. Stack the three E4M3 WKV weights as [1536,D] and
    their uint8 UE8M0 scales as [1536,D/64,2] once at model load time.
    gamma is BF16 [3,512]. Both BF16 rotary tables have shape [T,64]
    when shared or [3,T,64] when stage-specific. Repeat each pair coefficient.
    eps (float) is the RMSNorm epsilon.
    slots is int32/int64 [T]. Live slots must be unique. Invalid slots use the last row.
    caches is a sequence of three distinct writable uint8 [N+1,608] rings.
    Returns the effective int32 slots [T]. impl may also be triton or torch_native.
    """
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 128:
        raise ValueError("x must be [T,D] with D a positive multiple of 128")
    rows, width = x.shape

    def check(name, tensor, shape, dtypes):
        if (
            tensor.shape != shape
            or tensor.dtype not in dtypes
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous {shape} with dtype in {dtypes} on {x.device}"
            )

    check("x", x, (rows, width), (torch.bfloat16,))
    check("weight", weight, (1536, width), (torch.float8_e4m3fn,))
    check(
        "weight_scale",
        weight_scale,
        (1536, width // 64, 2),
        (torch.uint8, getattr(torch, "float8_e8m0fnu", None)),
    )
    check("gamma", gamma, (3, 512), (torch.bfloat16,))
    rope_shape = (rows, 64) if cos.ndim == 2 else (3, rows, 64)
    check("cos", cos, rope_shape, (torch.bfloat16,))
    check("sin", sin, rope_shape, (torch.bfloat16,))
    check("slots", slots, (rows,), (torch.int32, torch.int64))
    if eps <= 0:
        raise ValueError("eps must be positive")
    if len(caches) != 3 or caches[0].ndim != 2 or not 2 <= caches[0].size(0) <= 2**31:
        raise ValueError("three rings with a reserved final sink row are required")
    for cache in caches:
        check("cache", cache, (caches[0].size(0), 608), (torch.uint8,))
        if cache.storage_offset() % 2:
            raise ValueError("cache must be aligned for BF16 stores")
    starts = sorted(cache.data_ptr() for cache in caches)
    if any(b - a < caches[0].numel() for a, b in zip(starts, starts[1:])):
        raise ValueError("caches must be distinct")
    return get_impl_by_name(_OP, impl)(
        x, weight, weight_scale, gamma, cos, sin, slots, caches, eps
    )


dspark_commit_kv.supports_shared_rope = True
