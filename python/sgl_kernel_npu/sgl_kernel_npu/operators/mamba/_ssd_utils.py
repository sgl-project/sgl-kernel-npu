"""Shared layout helper for SSD operators."""


def _ensure_last_dim_contiguous(tensor):
    """Materialize unit-stride features for Ascend vector loads."""
    if tensor.stride(-1) != 1:
        return tensor.contiguous()
    return tensor
