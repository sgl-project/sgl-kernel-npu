"""HiFloat8 per-tensor sparse MLA on Ascend 950."""

from functools import lru_cache

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .sparse_flash_mla_metadata import get_sparse_flash_mla_metadata_size

_torch_metadata_fn = None
_torch_attention_fn = None


@lru_cache(maxsize=1)
def _bindings():
    version = detect_cann_version()
    if not version.startswith(("9.2.", "9.3.")):
        raise RuntimeError(f"HiF8 sparse MLA requires CANN 9.2 or 9.3, got {version}")
    # Use both entry points from the same pinned build. A system extension
    # can have a different metadata allocation contract on the same SDK.
    try:
        from ..._third_party.sgl_ops_transformer import ops
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "sgl_kernel_npu._third_party",
            "sgl_kernel_npu._third_party.sgl_ops_transformer",
        }:
            raise
        raise RuntimeError(
            f"CANN {version}: missing bundled ops_transformer. Rebuild sgl-kernel-npu "
            "with python3 setup.py --arch-version 3510 and third-party operators enabled."
        ) from exc

    # Older arch35 wheels carry other ops but no QSMLA. The released 9.2.0
    # extension provides a complete pair with a fixed-size metadata ABI.
    names = ("quant_sparse_flash_mla", "quant_sparse_flash_mla_metadata")
    if version == "9.2.0" and all(not hasattr(ops, name) for name in names):
        from cann_ops_transformer.ops.attention.quant_sparse_flash_mla.quant_sparse_flash_mla import (
            QSMLA_METADATA_SIZE,
            quant_sparse_flash_mla,
            quant_sparse_flash_mla_metadata,
        )

        return (
            quant_sparse_flash_mla,
            quant_sparse_flash_mla_metadata,
            QSMLA_METADATA_SIZE,
        )

    for name in names:
        if getattr(ops, name, None) is None:
            raise RuntimeError(
                f"CANN {version}: missing {name} in bundled ops_transformer. "
                "Rebuild and install the arch 3510 sgl-kernel-npu wheel with the HiF8 profile."
            )
    return ops.quant_sparse_flash_mla, ops.quant_sparse_flash_mla_metadata, None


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
    "attention.quant_sparse_flash_mla",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "attention.quant_sparse_flash_mla",
    "cann_ops_transformers_cann920",
    supported_generations={Generation.ARCH35},
)
def _attention(q, **kwargs):
    attention, _, _ = _bindings()
    return attention(q, quant_mode=1, **kwargs)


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


@register_impl(
    "attention.quant_sparse_flash_mla",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _reference_attention(q, **kwargs):
    global _torch_attention_fn
    if _torch_attention_fn is None:
        from ...implementation.torch_native.attention.quant_sparse_flash_mla import (
            quant_sparse_flash_mla,
        )

        _torch_attention_fn = quant_sparse_flash_mla
    return _torch_attention_fn(q, **kwargs)


@register_operator("attention.quant_sparse_flash_mla_metadata")
def quant_sparse_flash_mla_metadata(*, impl="auto", **kwargs):
    """Build the core-split plan for per-tensor HiF8 Q and KV.

    ``auto`` selects ``cann_ops_transformers_cann920`` on CANN 9.2.x and 9.3.x.
    Pass the same lengths, layouts and TopK width as the paired attention
    call. Returns a flat int32 plan or a ``torch_native`` reference descriptor.
    """
    return get_impl_by_name("attention.quant_sparse_flash_mla_metadata", impl)(**kwargs)


@register_operator("attention.quant_sparse_flash_mla")
def quant_sparse_flash_mla(q, *, impl="auto", **kwargs):
    """Run sparse MLA with per-tensor HiF8 Q and shared KV.

    ``auto`` selects ``cann_ops_transformers_cann920`` on CANN 9.2.x and 9.3.x.
    For GLM, q is [T, H, 512] and ori_kv is [pages, page_size, 1, 512].
    Pass FP32 q_descale and ori_kv_descale of shape [1] and matching metadata.
    CANN 9.2.0 also requires FP32 sinks [H], one logit per query head.
    Returns BF16 output shaped like q and FP32 LSE when requested.
    """
    return get_impl_by_name("attention.quant_sparse_flash_mla", impl)(q, **kwargs)
