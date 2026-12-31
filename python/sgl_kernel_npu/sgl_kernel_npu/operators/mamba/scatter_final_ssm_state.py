"""Public final SSM state scatter operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


def _check_inputs(
    ssm_states: torch.Tensor,
    final_state: torch.Tensor,
    source_indices: torch.Tensor,
) -> int:
    if ssm_states.ndim != 4 or final_state.ndim != 4 or source_indices.ndim != 1:
        raise ValueError(
            "expected ssm_states [pool, H, V, K], final_state [N, H, V, K], "
            f"and source_indices [N]; got {tuple(ssm_states.shape)}, "
            f"{tuple(final_state.shape)}, {tuple(source_indices.shape)}"
        )
    if ssm_states.shape[1:] != final_state.shape[1:]:
        raise ValueError(
            "state shape mismatch: "
            f"ssm_states={tuple(ssm_states.shape)}, "
            f"final_state={tuple(final_state.shape)}"
        )
    if source_indices.shape[0] != final_state.shape[0]:
        raise ValueError(
            "source_indices length must match final_state batch size: "
            f"got {source_indices.shape[0]} and {final_state.shape[0]}"
        )
    if (
        ssm_states.device != final_state.device
        or ssm_states.device != source_indices.device
    ):
        raise ValueError("all inputs must be on the same device")
    if not ssm_states.is_floating_point() or not final_state.is_floating_point():
        raise ValueError("ssm_states and final_state must be floating-point tensors")
    if source_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"source_indices must be int32 or int64, got {source_indices.dtype}"
        )
    num_sequences = source_indices.shape[0]
    if num_sequences == 0 or final_state.numel() == 0:
        return 0
    return num_sequences


@register_impl("mamba.scatter_final_ssm_state", "auto")
@register_impl("mamba.scatter_final_ssm_state", "triton")
def _triton_impl(ssm_states, final_state, source_indices):
    global _triton_fn
    if not _check_inputs(ssm_states, final_state, source_indices):
        return ssm_states
    if _triton_fn is None:
        from ...implementation.triton.mamba.scatter_final_ssm_state import (
            scatter_final_ssm_state,
        )

        _triton_fn = scatter_final_ssm_state
    return _triton_fn(ssm_states, final_state, source_indices)


@register_impl("mamba.scatter_final_ssm_state", "torch_native")
def _torch_native_impl(ssm_states, final_state, source_indices):
    global _torch_native_fn
    if not _check_inputs(ssm_states, final_state, source_indices):
        return ssm_states
    if _torch_native_fn is None:
        from ...implementation.torch_native.mamba.scatter_final_ssm_state import (
            scatter_final_ssm_state,
        )

        _torch_native_fn = scatter_final_ssm_state
    return _torch_native_fn(ssm_states, final_state, source_indices)


@register_operator("mamba.scatter_final_ssm_state")
def scatter_final_ssm_state(
    ssm_states: torch.Tensor,
    final_state: torch.Tensor,
    source_indices: torch.Tensor,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Scatter [N, H, V, K] final recurrent states into ssm_states[source_indices].

    Updates ``ssm_states`` in place, honoring real destination and source strides
    (including transposed ``(-1, -2)`` views) and converting ``final_state`` to
    ``ssm_states.dtype``. Negative entries in ``source_indices`` are skipped on
    device so prefill avoids per-layer ``nonzero()`` D2H stream synchronizations.

    Args:
        ssm_states (Tensor): Writable floating-point [pool, H, V, K] persistent
            state pool.
        final_state (Tensor): Floating-point [N, H, V, K] final states from
            prefill/extend.
        source_indices (Tensor): int32 or int64 [N] destination slot indices;
            negative entries skip that sequence.
        impl (str): Backend to use. Defaults to ``"auto"``, which selects
            ``"triton"``.

    Returns:
        Tensor: The original ``ssm_states`` tensor updated in place.
    """
    return get_impl_by_name("mamba.scatter_final_ssm_state", impl)(
        ssm_states, final_state, source_indices
    )
