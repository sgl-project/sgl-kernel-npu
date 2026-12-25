"""Public markov_sample_step_triton operator and backend registration."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "sample.markov_sample_step_triton",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl("sample.markov_sample_step_triton", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.sample.markov_sample import (
            markov_sample_step_triton,
        )

        _triton_fn = markov_sample_step_triton
    return _triton_fn(**kwargs)


@register_impl(
    "sample.markov_sample_step_triton",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _auto_arch22(**kwargs):
    return _triton_impl(allow_local_greedy=True, **kwargs)


@register_impl("sample.markov_sample_step_triton", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.sample.markov_sample import (
            markov_sample_step_torch,
        )

        _torch_native_fn = markov_sample_step_torch
    return _torch_native_fn(**kwargs)


@register_operator("sample.markov_sample_step_triton")
def markov_sample_step_triton(
    *,
    base_logits,
    bias,
    temperatures,
    key,
    offset,
    step,
    step_dtype,
    vocab_start=0,
    gather=None,
    gather_logits=None,
    logits_out=None,
    has_sampled_rows=None,
    exp_noise=None,
    impl="auto",
    **kwargs,
):
    """Dispatch to the selected backend, ignoring extra keyword arguments."""
    if (
        impl == "auto"
        and has_sampled_rows is False
        and any(
            kwargs.get(name) is not None for name in ("softcap", "vocab_limit", "fold")
        )
    ):
        impl = "triton"
    return get_impl_by_name("sample.markov_sample_step_triton", impl)(
        base_logits=base_logits,
        bias=bias,
        temperatures=temperatures,
        key=key,
        offset=offset,
        step=step,
        step_dtype=step_dtype,
        vocab_start=vocab_start,
        gather=gather,
        gather_logits=gather_logits,
        logits_out=logits_out,
        has_sampled_rows=has_sampled_rows,
        exp_noise=exp_noise,
    )
