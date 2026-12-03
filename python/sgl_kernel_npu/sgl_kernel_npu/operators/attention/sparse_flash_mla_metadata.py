"""Public sparse_flash_mla_metadata operator with registered implementations."""

import torch

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

# Metadata ABI: CANN 9.1's SAS_META_SIZE is fixed at 1024 int32 entries.
# Starting from cann/ops-transformer 31d5b79ac, the CANN 9.2 binding sizes
# metadata dynamically from available AI Core counts aligned to 1024 int32
# entries: ((9 * cubes + 8 * vectors + 1023) // 1024) * 1024.
# Graph setup queries this count to allocate buffers without running the producer.
_CANN_910_SPARSE_FLASH_MLA_METADATA_INT32_COUNT = 1024
_CANN_920_SPARSE_FLASH_MLA_METADATA_ALIGNMENT = 1024
_cann_930_fn = None
_cann_920_fn = None
_cann_910_fn = None
_torch_native_fn = None


def _get_available_core_counts(device=None):
    """Return available (cube_core_num, vector_core_num) matching ops-transformer."""
    if device is None or torch.device(device).type != "npu":
        device = torch.device("npu")
    try:
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
    except (AttributeError, RuntimeError):
        # Older runtimes can report only the physical core counts.
        limits = {}
    cubes = limits.get("cube_core_num", 0)
    vectors = limits.get("vector_core_num", 0)
    if cubes > 0 and vectors > 0:
        return cubes, vectors
    properties = torch.npu.get_device_properties(device)
    return (
        cubes if cubes > 0 else properties.cube_core_num,
        vectors if vectors > 0 else properties.vector_core_num,
    )


def get_sparse_flash_mla_metadata_size(device=None):
    """Return metadata length in int32 elements without launching a kernel."""
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        return _CANN_910_SPARSE_FLASH_MLA_METADATA_INT32_COUNT
    if cann_version.startswith("9.2."):
        cubes, vectors = _get_available_core_counts(device)
        align = _CANN_920_SPARSE_FLASH_MLA_METADATA_ALIGNMENT
        return ((9 * cubes + 8 * vectors + align - 1) // align) * align
    if cann_version.startswith("9.3."):
        return 2048
    raise RuntimeError(
        f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
    )


@register_impl(
    "attention.sparse_flash_mla_metadata",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _auto_sparse_flash_mla_metadata(**kwargs):
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        if _uses_native_sparse_inputs(kwargs):
            return _cann_9_1_sparse_flash_mla_metadata(**kwargs)
        backend = "ops_transformers_cann910"
    elif cann_version.startswith("9.2."):
        backend = "cann_ops_transformers_cann920"
    elif cann_version.startswith("9.3."):
        backend = "cann_ops_transformers_cann930"
    else:
        raise RuntimeError(
            f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
        )
    return get_impl_by_name("attention.sparse_flash_mla_metadata", backend)(**kwargs)


@register_impl(
    "attention.sparse_flash_mla_metadata",
    "cann_ops_transformers_cann920",
    supported_generations={Generation.ARCH22},
)
def _cann_sparse_flash_mla_metadata(**kwargs):
    global _cann_920_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.2."):
        raise RuntimeError(
            f"This implementation requires CANN 9.2.x, got {cann_version}"
        )
    if _cann_920_fn is None:
        from ..._third_party.sgl_ops_transformer import ops

        _cann_920_fn = ops.sparse_flash_mla_metadata

    return _call_sparse_flash_mla_metadata(_cann_920_fn, **kwargs)


@register_impl(
    "attention.sparse_flash_mla_metadata",
    "cann_ops_transformers_cann930",
    supported_generations={Generation.ARCH22},
)
def _cann_9_3_sparse_flash_mla_metadata(**kwargs):
    global _cann_930_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.3."):
        raise RuntimeError(
            f"This implementation requires CANN 9.3.x, got {cann_version}"
        )
    if _cann_930_fn is None:
        from cann_ops_transformer.ops import sparse_flash_mla_metadata

        _cann_930_fn = sparse_flash_mla_metadata

    return _call_sparse_flash_mla_metadata(_cann_930_fn, **kwargs)


def _call_sparse_flash_mla_metadata(op, **kwargs):
    args = {
        key: value
        for key, value in kwargs.items()
        if key not in ("cu_seqlens_q_cpu", "seqused_ori_kv_cpu")
    }
    return op(**args)


def _uses_native_sparse_inputs(kwargs):
    return (
        kwargs.get("ori_mask_mode", 4) == 0
        or kwargs.get("ori_topk_length") is not None
        or kwargs.get("ori_topk", 0) > 0
    )


@register_impl("attention.sparse_flash_mla_metadata", "ops_transformers_cann910")
def _ops_transformers_cann910(**kwargs):
    if _uses_native_sparse_inputs(kwargs):
        raise RuntimeError("Explicit sparse metadata requires impl='auto' on CANN 9.1")
    return _cann_9_1_sparse_flash_mla_metadata(**kwargs)


def _cann_9_1_sparse_flash_mla_metadata(**kwargs):
    global _cann_910_fn
    args = {
        key: value
        for key, value in kwargs.items()
        if key not in ("cu_seqlens_q_cpu", "seqused_ori_kv_cpu")
    }
    sparse = _uses_native_sparse_inputs(kwargs)
    if sparse and kwargs.get("has_cmp_kv", False):
        raise RuntimeError(
            "cann_9_1 DSpark explicit original KV cannot be combined with compressed KV"
        )
    args.pop("seqused_cmp_kv", None)
    args.pop("cmp_residual_kv", None)
    args["seqused_kv"] = args.pop("seqused_ori_kv", None)
    layout = args.get("layout_kv", "BSND")
    if layout == "PA_BBND":
        args["layout_kv"] = "PA_ND"
    elif layout not in ("BSND", "TND"):
        raise ValueError(f"Unsupported shared-KV layout: {layout}")
    if args.pop("topk_value_mode", 1) != 1:
        raise RuntimeError(
            "cann_9_1 attention only supports logical compressed top-k indices"
        )
    if args.pop("cmp_topk_length", None) is not None:
        raise RuntimeError("cann_9_1 attention does not accept cmp_topk_length")
    args.pop("ori_topk_length", None)
    args.pop("ori_topk", None)
    if args.get("ori_mask_mode", 4) == 0:
        # Native DSpark selects explicit indices by tensor presence, with the
        # cann_9_1 SWA/window metadata ABI.
        args["ori_mask_mode"] = 4
    if not args.get("has_cmp_kv", True) or args.get("cmp_ratio", 1) == 1:
        args["cmp_mask_mode"] = 3
    # Device metadata has no seqused_q scheduling-bound argument.
    args.pop("seqused_q", None)
    if sparse:
        for public, private in (
            ("cu_seqlens_q_cpu", "cu_seqlens_q"),
            ("seqused_ori_kv_cpu", "seqused_kv"),
        ):
            value = kwargs.get(public)
            if (
                value is None
                or value.device.type != "cpu"
                or value.dtype != torch.int32
            ):
                raise ValueError(
                    f"cann_9_1 host metadata requires an existing CPU int32 {public}; no device copy is performed during capture"
                )
            count = kwargs["batch_size"] + (private == "cu_seqlens_q")
            args[private] = value[:count].contiguous()
        args.pop("max_seqlen_q", None)
        args.pop("max_seqlen_kv", None)
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.1."):
        raise RuntimeError(
            f"This implementation requires CANN 9.1.x, got {cann_version}"
        )
    if sparse:
        op = torch.ops.npu.sparse_attn_sharedkv_metadata_host
    else:
        if _cann_910_fn is None:
            from ..._third_party.sgl_cann_recipes_infer import (
                npu_sparse_attn_sharedkv_metadata,
            )

            _cann_910_fn = npu_sparse_attn_sharedkv_metadata
        op = _cann_910_fn
    return op(**args)


@register_impl("attention.sparse_flash_mla_metadata", "torch_native")
def _torch_sparse_flash_mla_metadata(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.dsv4_sparse_mla_metadata import (
            dsv4_sparse_mla_metadata,
        )

        _torch_native_fn = dsv4_sparse_mla_metadata
    return _torch_native_fn(
        **{
            key: value
            for key, value in kwargs.items()
            if key not in ("cu_seqlens_q_cpu", "seqused_ori_kv_cpu")
        }
    )


@register_operator("attention.sparse_flash_mla_metadata")
def sparse_flash_mla_metadata(
    num_heads_q, num_heads_kv, head_dim, *, impl="auto", **kwargs
):
    """Build BF16 attention metadata.

    impl: auto (SDK-selected), ops_transformers_cann910,
        cann_ops_transformers_cann920, cann_ops_transformers_cann930, or torch_native.
    CANN 9.1 explicit sparse inputs use CPU scheduling internally through auto.
    torch_native is an eager correctness reference, not a graph fallback.
    """
    return get_impl_by_name("attention.sparse_flash_mla_metadata", impl)(
        num_heads_q=num_heads_q, num_heads_kv=num_heads_kv, head_dim=head_dim, **kwargs
    )
