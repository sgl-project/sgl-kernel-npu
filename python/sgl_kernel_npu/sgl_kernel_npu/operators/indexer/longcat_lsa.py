"""LongCat BF16 paged retrieval with mandatory sink and recent windows."""

from functools import lru_cache
from pathlib import Path

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator


@lru_cache(None)
def load_longcat_lsa():
    """Load the optional Ascend 950 extension before graph capture."""
    lib = Path(__file__).resolve().parents[2] / "lib/liblongcat_lsa_v2_exact.so"
    if get_hardware().generation != Generation.ARCH35 or not lib.is_file():
        return False
    torch.ops.load_library(str(lib))
    return True


def prepare_longcat_lsa(lengths, width):
    """Build once per forward for 1..4 requests with uniform decode or verify width."""
    if (
        width not in (1, 4)
        or lengths.ndim != 1
        or not 1 <= len(lengths) <= 4
        or lengths.dtype != torch.int32
        or lengths.device.type != "npu"
    ):
        raise ValueError("Expected 1..4 int32 NPU lengths and width 1 or 4")
    if not load_longcat_lsa():
        raise RuntimeError("Build with SGL_KERNEL_NPU_LONGCAT_LSA=1 on Ascend 950")
    history = (lengths - 1024).clamp_min(width)
    ends = (
        torch.arange(len(lengths) + 1, device=lengths.device, dtype=torch.int32) * width
    )
    offsets = torch.arange(1, width + 1, device=lengths.device, dtype=torch.int32)
    visible = (lengths[:, None] - width + offsets).flatten()
    return (
        ends,
        history,
        torch.ops.longcat_lsa_v2_exact.metadata(history, width),
        visible,
    )


@register_impl("indexer.longcat_lsa", "auto", supported_generations=[Generation.ARCH35])
@register_impl(
    "indexer.longcat_lsa", "ascendc", supported_generations=[Generation.ARCH35]
)
def _ascendc(query, key, weights, pages, lengths, width, metadata):
    if metadata is None:
        metadata = prepare_longcat_lsa(lengths, width)
    ends, history, plan, visible = metadata
    op = torch.ops.longcat_lsa_v2_exact
    indices, scores = op.forward(
        query, key, weights, ends, history, pages, plan, width, 1024
    )
    return op.restore(indices, scores, visible)


@register_impl("indexer.longcat_lsa", "torch_native")
def _reference(query, key, weights, pages, lengths, width, metadata):
    from ...implementation.torch_native.indexer.longcat_lsa import longcat_lsa

    return longcat_lsa(query, key, weights, pages, lengths, width)


@register_operator("indexer.longcat_lsa")
def longcat_lsa(
    query, key, weights, pages, lengths, width, *, metadata=None, impl="auto"
):
    """Return int32 [T,2048] logical offsets, padded with -1.

    Supply contiguous BF16 query [T,32,128], key [P,128,1,128], FP32 weights
    [T,32] and int32 page IDs [B,N] and inclusive KV lengths [B]. Callers must
    provide valid mapped pages for each live token. T = B * width. Reuse
    metadata only for these lengths and width in the current forward pass.
    For long rows, select a 1024-entry history shortlist before masking the
    16 sink IDs. At least 1008 eligible entries remain for a full window.
    """
    return get_impl_by_name("indexer.longcat_lsa", impl)(
        query, key, weights, pages, lengths, width, metadata
    )
