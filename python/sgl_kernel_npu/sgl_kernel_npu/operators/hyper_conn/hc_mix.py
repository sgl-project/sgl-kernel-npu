"""Public hyper-connection gated branch mix with TileLang (arch35), Triton, and Ascend C backends."""

import torch
import torch.nn.functional as F
import torch_npu

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_hc_mix_tilelang_mod = None
_hc_mix_triton_fn = None
_hc_mix_torch_fn = None
SUPPORTS_GENERAL_SHAPES = True

ND_FORMAT = 2

# Unified Buffer sizing caps the per-branch hidden size, the low-rank width and
# the branch count for the explicit Ascend C backend.
MAX_HIDDEN_SIZE = 4096
MAX_LOW_RANK = 4096
MAX_HC_COUNT = 8
WIDTH_ALIGNMENT = 16


def _get_tilelang_mod():
    global _hc_mix_tilelang_mod
    if _hc_mix_tilelang_mod is None:
        from ...implementation.tilelang.hyper_conn import hc as mod

        _hc_mix_tilelang_mod = mod
    return _hc_mix_tilelang_mod


def _check_inputs(
    x, down, up, hc, hs, return_extra_rows: int = 0, *, is_ascendc: bool = False
):
    """Reject inputs outside the operator contract before any kernel launch."""
    if any(not isinstance(t, torch.Tensor) for t in (x, down, up)):
        raise ValueError("hc_mix requires BF16 tensor inputs")
    if any(t.dtype != torch.bfloat16 for t in (x, down, up)):
        raise ValueError("hc_mix requires BF16 inputs")
    if x.device.type != "npu" or any(t.device != x.device for t in (down, up)):
        raise ValueError("all inputs must be on the same NPU")
    if x.ndim != 2 or down.ndim != 2 or up.ndim != 2:
        raise ValueError("x, down and up must be 2-D")
    if any(not t.is_contiguous() for t in (x, down, up)):
        raise ValueError("x, down and up must be contiguous")
    if (
        isinstance(return_extra_rows, bool)
        or not isinstance(return_extra_rows, int)
        or return_extra_rows < 0
    ):
        raise ValueError("return_extra_rows must be a non-negative integer")
    if is_ascendc and return_extra_rows != 0:
        raise ValueError("Ascend C hc_mix does not support return_extra_rows > 0")
    if isinstance(hc, bool) or not isinstance(hc, int) or hc <= 0:
        raise ValueError("hc must be a positive integer")
    if is_ascendc and (hc > MAX_HC_COUNT or hc & (hc - 1)):
        raise ValueError("hc must be a power of two in [1, 8]")
    if isinstance(hs, bool) or not isinstance(hs, int) or hs <= 0:
        raise ValueError("hs must be a positive integer")
    if is_ascendc and (hs > MAX_HIDDEN_SIZE or hs % WIDTH_ALIGNMENT):
        raise ValueError("hs must be a multiple of 16 up to 4096")
    total_width = hc * hs
    if x.shape[1] != total_width:
        raise ValueError("x must have shape [rows, hc * hs]")
    if down.shape[1] != total_width:
        raise ValueError("down must have shape [low_rank, hc * hs]")
    if return_extra_rows == 0:
        low_rank = down.shape[0]
        if low_rank <= 0:
            raise ValueError("low_rank (down.shape[0]) must be positive")
        if is_ascendc and (low_rank > MAX_LOW_RANK or low_rank % WIDTH_ALIGNMENT):
            raise ValueError(
                "low_rank (down.shape[0]) must be a multiple of 16 up to 4096"
            )
        if up.shape != (total_width, low_rank):
            raise ValueError("up must have shape [hc * hs, low_rank]")
    else:
        low_rank = up.shape[1]
        if low_rank <= 0:
            raise ValueError("low_rank (up.shape[1]) must be positive")
        if up.shape != (total_width, low_rank):
            raise ValueError("up must have shape [hc * hs, low_rank]")
        if down.shape[0] < low_rank + return_extra_rows:
            raise ValueError(
                "down must have at least low_rank + return_extra_rows rows"
            )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, down, up)):
        raise ValueError("hc_mix is inference only")


@register_impl(
    "hyper_conn.hc_mix",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _hc_mix_auto_arch35(x, down, up, hc, hs, return_extra_rows=0):
    if return_extra_rows == 0 and tilelang_arch35_api_ready():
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


def can_use_hc_mix_cube(x, down, up, hc, hs):
    """Eligibility for the small-row A3 projection. No conversion or host copy."""
    if (
        (hc, hs) != (4, 2048)
        or x.ndim != 2
        or x.shape[0] not in (8, 16, 32, 64)
        or x.shape[1] != 8192
        or down.shape != (256, 8192)
        or up.shape != (8192, 256)
        or x.device.type != "npu"
    ):
        return False
    if any(
        t.device != x.device
        or t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or torch_npu.get_npu_format(t) not in (ND_FORMAT, "ND")
        for t in (x, down, up)
    ):
        return False
    try:
        import triton

        target = triton.runtime.driver.active.get_current_target()
        return target.arch == "Ascend910_9362"
    except (ImportError, AttributeError, RuntimeError):
        return False


@register_impl(
    "hyper_conn.hc_mix",
    "triton_cube",
    supported_generations={Generation.ARCH22},
)
def _hc_mix_cube(x, down, up, hc, hs, return_extra_rows=0):
    if return_extra_rows or not can_use_hc_mix_cube(x, down, up, hc, hs):
        raise ValueError(
            "triton_cube requires an eligible A3 BF16 HC mix without extra rows"
        )
    from ...implementation.triton.hyper_conn.hc_core import mix

    return mix(x, down, up, hc, hs, use_cube=True)


# Native CANN/ACLNN AIV kernels declare SUPPORTED_ARCHS 2201, so impl="ascendc"
# is registered for arch22 only while auto remains on the Triton path.
@register_impl(
    "hyper_conn.hc_mix",
    "ascendc",
    supported_generations={Generation.ARCH22},
)
def _ascendc_impl(x, down, up, hc, hs, return_extra_rows=0):
    if return_extra_rows != 0:
        raise ValueError("Ascend C hc_mix does not support return_extra_rows > 0")
    if x.shape[0] == 0:
        return x.new_empty((0, hs))
    low = F.linear(x, down)
    activated = torch.ops.npu.hyper_conn_scaled_silu(low, float(hc))
    gate_logits = F.linear(activated, up)
    return torch.ops.npu.hyper_conn_branch_mix(x, gate_logits, hc)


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
    """Compute the low-rank gated average of hyper-connection branches.

    ``impl="auto"`` prefers TileLang on ``arch35`` when alignment/UB constraints
    are satisfied (and ``return_extra_rows == 0``) and otherwise selects the
    generalized Triton path on both ``arch22`` and ``arch35``. Explicit
    ``impl="ascendc"`` selects the arch22 CANN/ACLNN path using BF16
    ``F.linear`` projections (including pre-converted ``FRACTAL_NZ`` ``up``
    weights) and FP32-internal Ascend C AIV kernels. ``torch_native`` is an
    independent CPU FP64 reference.

    Args:
        x: Contiguous BF16 NPU input ``[rows, hc * hs]``.
        down: Contiguous BF16 down-projection weight ``[low_rank, hc * hs]``
            (or ``[>= low_rank + return_extra_rows, hc * hs]`` when
            ``return_extra_rows > 0``) on the same NPU as ``x``. ``low_rank``
            is a positive integer (``impl="ascendc"`` requires a multiple of 16
            in ``[16, 4096]``).
        up: Contiguous BF16 up-projection weight ``[hc * hs, low_rank]`` on the
            same NPU as ``x``. Use ND except for the pre-converted
            ``FRACTAL_NZ`` Ascend C path.
        hc: Branch count, a positive integer (``impl="ascendc"`` requires a
            power of two in ``[1, 8]``).
        hs: Hidden width per branch, a positive integer (``impl="ascendc"``
            requires a multiple of 16 in ``[16, 4096]``; ``impl="tilelang"``
            requires a multiple of 64 in ``[64, 8192]``).
        return_extra_rows: Optional keyword-only non-negative integer
            (``triton`` / ``torch_native`` only). When positive, also returns
            ``extra = x @ down[low_rank : low_rank + return_extra_rows].T``.
        impl: Keyword-only backend name (``"auto"``, ``"tilelang"``,
            ``"triton"``, ``"triton_cube"``, ``"ascendc"``, or ``"torch_native"``).
            ``"triton_cube"`` requires ``can_use_hc_mix_cube`` and no extra rows.

    Returns:
        Contiguous BF16 ``[rows, hs]`` tensor, or ``(out, extra)`` of shapes
        ``([rows, hs], [rows, return_extra_rows])`` when
        ``return_extra_rows > 0``.
    """
    impl_fn = get_impl_by_name("hyper_conn.hc_mix", impl)
    _check_inputs(
        x,
        down,
        up,
        hc,
        hs,
        return_extra_rows=return_extra_rows,
        is_ascendc=(impl_fn is _ascendc_impl),
    )
    if impl_fn is not _ascendc_impl and torch_npu.get_npu_format(up) not in (
        ND_FORMAT,
        "ND",
    ):
        raise ValueError("hc_mix requires ND up weights outside the ascendc backend")
    return impl_fn(x, down, up, hc, hs, return_extra_rows=return_extra_rows)


hc_mix.SUPPORTS_GENERAL_SHAPES = True
