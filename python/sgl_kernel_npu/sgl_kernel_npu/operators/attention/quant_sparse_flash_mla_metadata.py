"""HiFloat8 sparse MLA scheduling metadata on Ascend 950."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .quant_sparse_flash_mla import _bindings
from .sparse_flash_mla_metadata import get_sparse_flash_mla_metadata_size

_torch_metadata_fn = None


def get_quant_sparse_flash_mla_metadata_size(device=None):
    """Size the plan for the selected producer, including the 9.2.0 SDK."""
    _, _, fixed_size = _bindings()
    if fixed_size is not None:
        return fixed_size
    return get_sparse_flash_mla_metadata_size(device)


@register_impl(
    "attention.quant_sparse_flash_mla_metadata",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "attention.quant_sparse_flash_mla_metadata",
    "cann_ops_transformers_cann920",
    supported_generations={Generation.ARCH35},
)
def _metadata(**kwargs):
    _, producer, _ = _bindings()
    return producer(quant_mode=1, **kwargs)


@register_impl(
    "attention.quant_sparse_flash_mla_metadata",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _reference_metadata(**kwargs):
    global _torch_metadata_fn
    if _torch_metadata_fn is None:
        from ...implementation.torch_native.attention.dsv4_sparse_mla_metadata import (
            dsv4_sparse_mla_metadata,
        )

        _torch_metadata_fn = dsv4_sparse_mla_metadata
    return _torch_metadata_fn(quant_mode=1, **kwargs)


@register_operator("attention.quant_sparse_flash_mla_metadata")
def quant_sparse_flash_mla_metadata(*, impl="auto", **kwargs):
    """Build the core-split plan for per-tensor HiF8 Q and KV.

    ``auto`` selects ``cann_ops_transformers_cann920`` on CANN 9.2.x and 9.3.x.
    Pass the same lengths, layouts and TopK width as the paired attention
    call. Returns a flat int32 plan or a ``torch_native`` reference descriptor.
    """
    return get_impl_by_name("attention.quant_sparse_flash_mla_metadata", impl)(**kwargs)
