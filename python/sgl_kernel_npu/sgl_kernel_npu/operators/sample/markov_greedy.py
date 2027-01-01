"""Public markov_greedy operators and backend registration."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None
_add_argmax_triton_fn = None
_add_argmax_torch_native_fn = None


@register_impl("sample.markov_greedy_step_triton", "auto")
@register_impl("sample.markov_greedy_step_triton", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.sample.markov_greedy import (
            markov_greedy_step_triton,
        )

        _triton_fn = markov_greedy_step_triton
    return _triton_fn(**kwargs)


@register_impl("sample.markov_greedy_step_triton", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.sample.markov_greedy import (
            markov_greedy_step_triton,
        )

        _torch_native_fn = markov_greedy_step_triton
    return _torch_native_fn(**kwargs)


@register_operator("sample.markov_greedy_step_triton")
def markov_greedy_step_triton(
    *, base_logits, prev_embeds, w2_weight, impl="auto", **kwargs
):
    """Dispatch to the selected backend, ignoring extra keyword arguments."""
    return get_impl_by_name("sample.markov_greedy_step_triton", impl)(
        base_logits=base_logits, prev_embeds=prev_embeds, w2_weight=w2_weight
    )


@register_impl("sample.markov_greedy_add_argmax_triton", "auto")
@register_impl("sample.markov_greedy_add_argmax_triton", "triton")
def _add_argmax_triton_impl(**kwargs):
    global _add_argmax_triton_fn
    if _add_argmax_triton_fn is None:
        from ...implementation.triton.sample.markov_greedy import (
            markov_greedy_add_argmax_triton,
        )

        _add_argmax_triton_fn = markov_greedy_add_argmax_triton
    return _add_argmax_triton_fn(**kwargs)


@register_impl("sample.markov_greedy_add_argmax_triton", "torch_native")
def _add_argmax_torch_native_impl(**kwargs):
    global _add_argmax_torch_native_fn
    if _add_argmax_torch_native_fn is None:
        from ...implementation.torch_native.sample.markov_greedy import (
            markov_greedy_add_argmax_triton,
        )

        _add_argmax_torch_native_fn = markov_greedy_add_argmax_triton
    return _add_argmax_torch_native_fn(**kwargs)


@register_operator("sample.markov_greedy_add_argmax_triton")
def markov_greedy_add_argmax_triton(*, base_logits, bias, impl="auto"):
    """Compute ``(base_logits + bias).argmax(dim=-1)`` with exact promoted rounding.

    ``impl="auto"`` selects the Triton backend. Both ``base_logits`` and
    ``bias`` must be 2-D ``[B, V]`` floating-point tensors (FP32/FP16/BF16)
    with matching shapes, ``V > 0``, and unit column stride.
    """
    return get_impl_by_name("sample.markov_greedy_add_argmax_triton", impl)(
        base_logits=base_logits, bias=bias
    )
