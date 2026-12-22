"""Public hyper-connection gated residual combine with TileLang (arch35), Triton, and Ascend C backends."""

from typing import Optional

import torch
import torch.nn.functional as F

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_hc_combine_tilelang_mod = None
_hc_combine_triton_fn = None
_hc_combine_torch_fn = None
SUPPORTS_GENERAL_SHAPES = True

# CCE arch35 direct-launch AIV constraints
CCE_MIN_HS = 64
CCE_MAX_HS = 8192
CCE_HS_ALIGNMENT = 64


def _cce_combine_available() -> bool:
    return hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "hc_combine")


def _can_run_cce_combine(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
) -> bool:
    if not _cce_combine_available():
        return False
    if hs < CCE_MIN_HS or hs > CCE_MAX_HS or (hs % CCE_HS_ALIGNMENT) != 0:
        return False
    width = hc * hs
    if norm_weight is not None:
        if (
            not isinstance(norm_weight, torch.Tensor)
            or norm_weight.dtype != torch.bfloat16
            or norm_weight.device != residual.device
            or norm_weight.ndim != 1
            or norm_weight.shape != (width,)
            or not norm_weight.is_contiguous()
        ):
            return False
        if (
            isinstance(norm_eps, bool)
            or not isinstance(norm_eps, (int, float))
            or not (norm_eps > 0.0 and norm_eps < float("inf"))
        ):
            return False
    if precomputed_gates is not None:
        if (
            not isinstance(precomputed_gates, torch.Tensor)
            or precomputed_gates.device != residual.device
            or precomputed_gates.dtype not in (torch.bfloat16, torch.float32)
            or precomputed_gates.ndim != 2
            or precomputed_gates.shape != (residual.shape[0], hc)
            or precomputed_gates.stride(1) != 1
        ):
            return False
    return True


def _validate_cce_optional_args(residual, hc, hs, norm_weight, norm_eps, precomputed_gates):
    width = hc * hs
    if norm_weight is not None:
        if (
            not isinstance(norm_weight, torch.Tensor)
            or norm_weight.dtype != torch.bfloat16
            or norm_weight.device != residual.device
            or norm_weight.ndim != 1
            or norm_weight.shape != (width,)
            or not norm_weight.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous BF16 norm_weight[{width}] on same NPU")
        if (
            isinstance(norm_eps, bool)
            or not isinstance(norm_eps, (int, float))
            or not (norm_eps > 0.0 and norm_eps < float("inf"))
        ):
            raise ValueError("Expected finite positive norm_eps")
    if precomputed_gates is not None:
        if (
            not isinstance(precomputed_gates, torch.Tensor)
            or precomputed_gates.device != residual.device
            or precomputed_gates.dtype not in (torch.bfloat16, torch.float32)
            or precomputed_gates.ndim != 2
            or precomputed_gates.shape != (residual.shape[0], hc)
            or precomputed_gates.stride(1) != 1
        ):
            raise ValueError(
                f"Expected precomputed_gates[{residual.shape[0]},{hc}] contiguous in dim 1 (bf16/fp32)"
            )

# Unified Buffer sizing caps the per-branch hidden size and the branch count
# for the explicit Ascend C backend.
MAX_HIDDEN_SIZE = 4096
MAX_HC_COUNT = 8
WIDTH_ALIGNMENT = 16


def _get_tilelang_mod():
    global _hc_combine_tilelang_mod
    if _hc_combine_tilelang_mod is None:
        from ...implementation.tilelang.hyper_conn import hc as mod

        _hc_combine_tilelang_mod = mod
    return _hc_combine_tilelang_mod


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False

    def _byte_bounds(t: torch.Tensor) -> tuple[int, int]:
        base = t.data_ptr()
        elem = t.element_size()
        if t.is_contiguous():
            return base, base + t.numel() * elem
        min_elem = 0
        max_elem = 0
        for size, stride in zip(t.shape, t.stride()):
            extent = (size - 1) * stride
            if extent >= 0:
                max_elem += extent
            else:
                min_elem += extent
        return base - (-min_elem) * elem, base + (max_elem + 1) * elem

    a_begin, a_end = _byte_bounds(a)
    b_begin, b_end = _byte_bounds(b)
    return a_begin < b_end and b_begin < a_end


def _check_inputs(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    *,
    norm_weight=None,
    precomputed_gates=None,
    is_ascendc: bool = False,
):
    """Reject inputs outside the operator contract before any kernel launch."""
    tensors = (block, residual, normed, weight)
    if any(not isinstance(t, torch.Tensor) for t in tensors):
        raise ValueError("hc_combine requires BF16 tensor inputs")
    if any(t.dtype != torch.bfloat16 for t in tensors):
        raise ValueError("hc_combine requires BF16 inputs")
    if residual.device.type != "npu" or any(
        t.device != residual.device for t in tensors
    ):
        raise ValueError("all inputs must be on the same NPU")
    if any(t.ndim != 2 for t in tensors):
        raise ValueError("block, residual, normed and weight must be 2-D")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("block, residual, normed and weight must be contiguous")
    if is_ascendc and (norm_weight is not None or precomputed_gates is not None):
        raise ValueError(
            "Ascend C hc_combine does not support norm_weight or precomputed_gates"
        )
    if isinstance(hc, bool) or not isinstance(hc, int) or hc <= 0:
        raise ValueError("hc must be a positive integer")
    if is_ascendc and (hc > MAX_HC_COUNT or hc & (hc - 1)):
        raise ValueError("hc must be a power of two in [1, 8]")
    if isinstance(hs, bool) or not isinstance(hs, int) or hs <= 0:
        raise ValueError("hs must be a positive integer")
    if is_ascendc and (hs > MAX_HIDDEN_SIZE or hs % WIDTH_ALIGNMENT):
        raise ValueError("hs must be a multiple of 16 up to 4096")
    rows = residual.shape[0]
    total_width = hc * hs
    if residual.shape[1] != total_width:
        raise ValueError("residual must have shape [rows, hc * hs]")
    if normed.shape != (rows, total_width):
        raise ValueError("normed must have shape [rows, hc * hs]")
    if block.shape != (rows, hs):
        raise ValueError("block must have shape [rows, hs]")
    if weight.shape != (hc, total_width):
        raise ValueError("weight must have shape [hc, hc * hs]")
    grad_tensors = tensors
    if norm_weight is not None and isinstance(norm_weight, torch.Tensor):
        grad_tensors = (*grad_tensors, norm_weight)
    if precomputed_gates is not None and isinstance(precomputed_gates, torch.Tensor):
        grad_tensors = (*grad_tensors, precomputed_gates)
    if torch.is_grad_enabled() and any(t.requires_grad for t in grad_tensors):
        raise ValueError("hc_combine is inference only")
    if out is not None:
        if norm_weight is not None:
            raise ValueError("out cannot be combined with norm_weight")
        if not isinstance(out, torch.Tensor):
            raise ValueError("out must be a torch.Tensor")
        if out.dtype != torch.bfloat16:
            raise ValueError("out must be BF16")
        if out.device != residual.device:
            raise ValueError("out must be on the same NPU as residual")
        if out.shape != residual.shape:
            raise ValueError("out must have the same shape as residual")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        if out.requires_grad:
            raise ValueError("hc_combine is inference only")
        if any(_tensors_overlap(out, t) for t in grad_tensors):
            raise ValueError("out must not alias or overlap any input tensor")


# Standalone hc_combine (norm_weight is None) re-reads Normed HC times per row
# in TileLang; above 512 rows Triton's single-read gate+combine is faster on
# Ascend 950 (e.g. 301 us vs 466 us at R=4096), whereas fused combine+norm stays
# faster in TileLang across all prefill row counts (565 us vs 631 us at R=4096).
_TILELANG_STANDALONE_COMBINE_MAX_ROWS = 512


@register_impl(
    "hyper_conn.hc_combine",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _hc_combine_auto_arch35(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    if (
        (precomputed_gates is not None or residual.shape[0] <= 512)
        and _can_run_cce_combine(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            precomputed_gates=precomputed_gates,
        )
    ):
        return _hc_combine_cce(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            out=out,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            precomputed_gates=precomputed_gates,
        )
    if (
        precomputed_gates is None
        and (
            norm_weight is not None
            or residual.shape[0] <= _TILELANG_STANDALONE_COMBINE_MAX_ROWS
        )
        and tilelang_arch35_api_ready()
    ):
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
            result = mod.combine(
                block,
                residual,
                normed,
                weight,
                hc,
                hs,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result
    return _hc_combine_triton(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        out=out,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        precomputed_gates=precomputed_gates,
    )


@register_impl(
    "hyper_conn.hc_combine",
    "cce",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_combine_cce(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    if not _cce_combine_available():
        raise RuntimeError("CCE hc_combine operator is not built in this installation")
    if hs < CCE_MIN_HS or hs > CCE_MAX_HS or (hs % CCE_HS_ALIGNMENT) != 0:
        raise ValueError("CCE hc_combine requires hs to be a multiple of 64 in [64, 8192]")
    _validate_cce_optional_args(
        residual, hc, hs, norm_weight, norm_eps, precomputed_gates
    )
    if residual.shape[0] == 0:
        if norm_weight is not None:
            return torch.empty_like(residual), torch.empty_like(residual)
        return out if out is not None else torch.empty_like(residual)
    y, y_normed = torch.ops.cce.hc_combine(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight,
        float(norm_eps),
        precomputed_gates,
    )
    if norm_weight is not None:
        return y, y_normed
    if out is not None:
        out.copy_(y)
        return out
    return y


@register_impl(
    "hyper_conn.hc_combine",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _hc_combine_tilelang(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    if precomputed_gates is not None:
        raise ValueError("TileLang hc_combine does not support precomputed_gates")
    result = _get_tilelang_mod().combine(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


@register_impl(
    "hyper_conn.hc_combine",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _hc_combine_auto_arch22(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    if (
        (precomputed_gates is not None or residual.shape[0] <= 512)
        and _can_run_cce_combine(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            precomputed_gates=precomputed_gates,
        )
    ):
        return _hc_combine_cce(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            out=out,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            precomputed_gates=precomputed_gates,
        )
    return _hc_combine_triton(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        out=out,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        precomputed_gates=precomputed_gates,
    )


@register_impl(
    "hyper_conn.hc_combine",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_combine_triton(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    global _hc_combine_triton_fn
    if _hc_combine_triton_fn is None:
        from ...implementation.triton.hyper_conn.hc import combine

        _hc_combine_triton_fn = combine
    if residual.shape[0] == 0 and out is not None:
        return out
    result = _hc_combine_triton_fn(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        precomputed_gates=precomputed_gates,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


# Native CANN/ACLNN AIV kernel declares SUPPORTED_ARCHS 2201, so impl="ascendc"
# is registered for arch22 only while auto remains on the Triton path.
@register_impl(
    "hyper_conn.hc_combine",
    "ascendc",
    supported_generations={Generation.ARCH22},
)
def _ascendc_impl(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    if norm_weight is not None or precomputed_gates is not None:
        raise ValueError(
            "Ascend C hc_combine does not support norm_weight or precomputed_gates"
        )
    if residual.shape[0] == 0:
        return out if out is not None else torch.empty_like(residual)
    gate_logits = F.linear(normed, weight)
    op = torch.ops.npu.hyper_conn_branch_combine
    if out is None:
        return op(block, residual, gate_logits, hc)
    return op.out(block, residual, gate_logits, hc, out=out)


@register_impl(
    "hyper_conn.hc_combine",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _hc_combine_torch(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    out=None,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    global _hc_combine_torch_fn
    if _hc_combine_torch_fn is None:
        from ...implementation.torch_native.hyper_conn.hc import combine

        _hc_combine_torch_fn = combine
    if residual.shape[0] == 0 and out is not None:
        return out
    result = _hc_combine_torch_fn(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        precomputed_gates=precomputed_gates,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


@register_operator("hyper_conn.hc_combine")
def hc_combine(
    block: torch.Tensor,
    residual: torch.Tensor,
    normed: torch.Tensor,
    weight: torch.Tensor,
    hc: int,
    hs: int,
    out: Optional[torch.Tensor] = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    precomputed_gates: Optional[torch.Tensor] = None,
    impl: str = "auto",
):
    """Project per-branch gates and inject ``block`` into ``residual``.

    ``impl="auto"`` prefers TileLang on ``arch35`` when alignment/UB constraints
    are satisfied (and ``precomputed_gates is None``) and otherwise selects the
    generalized Triton path on both ``arch22`` and ``arch35``. Explicit
    ``impl="ascendc"`` selects the arch22 CANN/ACLNN path using BF16
    ``F.linear`` projection and the FP32-internal Ascend C AIV combine kernel
    with optional zero-copy pre-allocated ``out`` buffers. When optional
    ``norm_weight`` is provided, fuses the next-layer ``hc x hs`` Grouped Gemma
    RMSNorm and returns ``(out, out_normed)``. When optional
    ``precomputed_gates`` is provided, skips ``normed @ weight.T``.
    ``torch_native`` is an independent CPU FP64 reference.

    Args:
        block: Contiguous BF16 NPU block output ``[rows, hs]``.
        residual: Contiguous BF16 residual branches ``[rows, hc * hs]`` on the
            same NPU as ``block``.
        normed: Contiguous BF16 normalized branches ``[rows, hc * hs]`` on the
            same NPU as ``block``.
        weight: Contiguous BF16 gate projection weight ``[hc, hc * hs]`` on the
            same NPU as ``block``.
        hc: Branch count, a positive integer (``impl="ascendc"`` requires a
            power of two in ``[1, 8]``).
        hs: Hidden width per branch, a positive integer (``impl="ascendc"``
            requires a multiple of 16 in ``[16, 4096]``; ``impl="tilelang"``
            requires a multiple of 64 in ``[64, 8192]``).
        out: Optional contiguous BF16 output ``[rows, hc * hs]`` on the same
            NPU as the inputs, with no storage overlap with them; cannot be
            combined with ``norm_weight``.
        norm_weight: Optional keyword-only contiguous BF16 ``[hc * hs]`` weight
            on the same NPU to fuse next-layer Grouped Gemma RMSNorm
            (``tilelang``, ``triton``, ``torch_native``).
        norm_eps: Keyword-only finite positive epsilon used when
            ``norm_weight`` is provided (default ``1e-6``).
        precomputed_gates: Optional keyword-only ``[rows, hc]`` BF16/FP32
            precomputed gate logits (``triton`` / ``torch_native`` only) to
            skip ``normed @ weight.T``.
        impl: Keyword-only backend name (``"auto"``, ``"tilelang"``,
            ``"triton"``, ``"ascendc"``, or ``"torch_native"``).

    Returns:
        Contiguous BF16 ``[rows, hc * hs]`` tensor (returning ``out`` when
        supplied), or ``(out, out_normed)`` when ``norm_weight`` is provided.
    """
    impl_fn = get_impl_by_name("hyper_conn.hc_combine", impl)
    _check_inputs(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        out,
        norm_weight=norm_weight,
        precomputed_gates=precomputed_gates,
        is_ascendc=(impl_fn is _ascendc_impl),
    )
    return impl_fn(
        block,
        residual,
        normed,
        weight,
        hc,
        hs,
        out,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        precomputed_gates=precomputed_gates,
    )


hc_combine.SUPPORTS_GENERAL_SHAPES = True
