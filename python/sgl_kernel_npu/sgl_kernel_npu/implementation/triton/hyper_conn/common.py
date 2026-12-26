"""Shared tiling constants and helpers for hyper_conn Triton kernels."""

# Maximum supported stream count for mhc_pre and fused_hc_head. Validation
# rejects larger hc_mult before dispatch; the Triton kernels tile or loop over
# this bound.
MAX_HC_MULT = 64


def bounded_tile(pad, preferred, budget):
    """Largest power-of-two tile <= preferred and <= budget // pad.

    ``pad`` is the live row count of the 2D tile and ``budget`` is its FP32
    element ceiling. The floor of 1 keeps the tile valid (tl.arange requires a
    power of two) for any supported stream count.
    """
    limit = max(1, min(preferred, budget // pad))
    return 1 << (limit.bit_length() - 1)
