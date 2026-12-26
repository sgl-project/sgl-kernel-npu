from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl(
    "speculative.stage_draft_inputs", "auto", supported_generations=[Generation.ARCH35]
)
@register_impl(
    "speculative.stage_draft_inputs",
    "triton",
    supported_generations=[Generation.ARCH35],
)
def _stage_draft_inputs_triton(sources, destinations, counts):
    from ...implementation.triton.speculative.stage_draft_inputs import (
        stage_draft_inputs,
    )

    return stage_draft_inputs(sources, destinations, counts)


@register_impl("speculative.stage_draft_inputs", "torch_native")
def _stage_draft_inputs_torch_native(sources, destinations, counts):
    from ...implementation.torch_native.speculative.stage_draft_inputs import (
        stage_draft_inputs,
    )

    return stage_draft_inputs(sources, destinations, counts)


@register_operator("speculative.stage_draft_inputs")
def stage_draft_inputs(sources, destinations, counts, *, impl="auto"):
    """Stage six non-overlapping Top-1 draft buffers in place. Inputs are lengths, slots, positions, request IDs, probabilities and tokens. Optional count buffers receive the batch size."""
    if len(sources) != 6 or len(destinations) != 6 or len(counts) not in (0, 2):
        raise ValueError("Expected six draft fields and zero or two count buffers")
    rows = sources[0].numel()
    device = sources[0].device
    if not 0 < rows <= 4096:
        raise ValueError("Invalid draft batch size")
    for i, (src, dst) in enumerate(zip(sources, destinations)):
        if (
            src.ndim not in (1, 2)
            or src.size(0) != src.numel()
            or not 0 < src.numel() <= 4096
            or (i != 1 and src.numel() != rows)
            or src.device != device
            or dst.device != device
            or not dst.is_contiguous()
            or dst.numel() < src.numel()
        ):
            raise ValueError("Invalid Top-1 replay field")
    if counts and (
        counts[0].numel() != counts[1].numel()
        or any(
            c.device != device or not c.is_contiguous() or c.numel() > 4096
            for c in counts
        )
    ):
        raise ValueError("Invalid count buffers")
    return get_impl_by_name("speculative.stage_draft_inputs", impl)(
        sources, destinations, counts
    )
