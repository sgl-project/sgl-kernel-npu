"""Public sparse_flash_mla operator with registered implementations."""

import importlib
import inspect
import math
import pkgutil

import torch

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .attention_utils import cann_9_1_dspark_kv_indices_to_physical_slots

_cann_920_fn = None
_cann_910_fn = None
_reference_metadata_type = None
_torch_native_dspark_fn = None
_torch_native_standard_fn = None
_cannbot_dsl_exports_ready = False


class _CANNBotDslLogCompat:
    """Keep old CANNBot DSL checkers usable when diagnostic templates are absent."""

    def __getattr__(self, name):
        def emit_legacy_diagnostic(*args, **kwargs):
            del args, kwargs

        emit_legacy_diagnostic.__name__ = name
        return emit_legacy_diagnostic


def _ensure_cannbot_dsl_exports():
    """Bridge cannbot-dsl exports expected by ops-transformer DSL code."""
    global _cannbot_dsl_exports_ready
    if _cannbot_dsl_exports_ready:
        return

    try:
        import cannbotdsl

        try:
            from cannbotdsl.tensor import from_tensor
        except ImportError:
            from cannbotdsl.tensor import reinterpret

            def from_tensor(input, *args, **kwargs):
                try:
                    return reinterpret(input, *args, **kwargs)
                except ValueError as error:
                    # CANN 9.2 exposes ``reinterpret`` instead of the newer
                    # ``from_tensor`` API.  Its GM path rejects a layout, while
                    # the arch35 PA path only needs a contiguous 1-D view.
                    if (
                        "requires on-chip storage" not in str(error)
                        or kwargs.get("physical_layout") is not None
                        or kwargs.get("data_format") is not None
                        or kwargs.get("offset", 0) != 0
                    ):
                        raise
                    return input.view(math.prod(input.shape))

    except ImportError:
        _cannbot_dsl_exports_ready = True
        return
    if not hasattr(cannbotdsl, "from_tensor"):
        cannbotdsl.from_tensor = from_tensor

    # The CANN 9.2 register API splits squeeze and store into two calls, while
    # the arch35 DSL uses a mask-bearing store call.  Dispatch by call shape so
    # both the vendor DSL and in-repo legacy DSL implementations keep working.
    try:
        from cannbotdsl.ops import reg

        if (
            hasattr(reg, "vstore_unalign_begin")
            and "mask"
            not in inspect.signature(reg.vsqueeze_and_storeunalign).parameters
        ):
            legacy_squeeze_init = reg.vsqueeze_and_storeunalign_init
            legacy_squeeze_store = reg.vsqueeze_and_storeunalign

            def squeeze_and_storeunalign_init(tensor, *args, **kwargs):
                if "mask" in kwargs:
                    return legacy_squeeze_init(tensor, *args, **kwargs)
                return reg.vstore_unalign_begin(tensor, *args, **kwargs)

            def squeeze_and_storeunalign(tensor, offset, src, ureg, *args, **kwargs):
                if "mask" not in kwargs:
                    return legacy_squeeze_store(
                        tensor, offset, src, ureg, *args, **kwargs
                    )
                mask = kwargs.pop("mask")
                squeezed = legacy_squeeze_init(src, mask=mask)
                return legacy_squeeze_store(
                    tensor, offset, squeezed, ureg, *args, **kwargs
                )

            reg.vsqueeze_and_storeunalign_init = squeeze_and_storeunalign_init
            reg.vsqueeze_and_storeunalign = squeeze_and_storeunalign
    except (ImportError, AttributeError, TypeError, ValueError):
        pass

    if hasattr(cannbotdsl, "log"):
        _cannbot_dsl_exports_ready = True
        return

    # CANN 9.2's cannbot-dsl package contains the log module but does not
    # expose it from __init__.py.  The ops-transformer arch35 checker accesses
    # it through the package root, so import the module lazily on first use.
    for module_name in (
        "cannbotdsl.log",
        "cannbotdsl.utils.log",
        "cannbotdsl.logger",
    ):
        try:
            cannbotdsl.log = importlib.import_module(module_name)
            _cannbot_dsl_exports_ready = True
            return
        except ImportError:
            pass
    package_path = getattr(cannbotdsl, "__path__", ())
    for module in pkgutil.iter_modules(package_path):
        if module.name not in ("log", "logger"):
            continue
        try:
            cannbotdsl.log = importlib.import_module(
                f"{cannbotdsl.__name__}.{module.name}"
            )
            _cannbot_dsl_exports_ready = True
            return
        except ImportError:
            pass
    # CANN 9.2 images may ship an older cannbot-dsl without diagnostic
    # templates.  The checker still needs the attribute during valid calls.
    # Its report helper raises the legacy validation error when no template
    # reports an ACL error, so a no-op template preserves that fallback.
    cannbotdsl.log = _CANNBotDslLogCompat()
    _cannbot_dsl_exports_ready = True


@register_impl(
    "attention.sparse_flash_mla",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _auto_sparse_flash_mla(q, **kwargs):
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        if _uses_native_sparse_inputs(kwargs):
            return _cann_9_1_sparse_flash_mla(q, **kwargs)
        return _ops_transformers_cann910(q, **kwargs)
    if cann_version.startswith(("9.2.", "9.3.")):
        return _cann_sparse_flash_mla(q, **kwargs)
    raise RuntimeError(
        f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
    )


@register_impl(
    "attention.sparse_flash_mla",
    "cann_ops_transformers_cann920",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _cann_sparse_flash_mla(q, **kwargs):
    global _cann_920_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith(("9.2.", "9.3.")):
        raise RuntimeError(
            f"This implementation requires CANN 9.2.x or 9.3.x, got {cann_version}"
        )
    _ensure_cannbot_dsl_exports()
    if _cann_920_fn is None:
        from ..._third_party.sgl_ops_transformer import ops

        _cann_920_fn = ops.sparse_flash_mla

    args = {
        key: value
        for key, value in kwargs.items()
        if key not in ("cu_seqlens_q_cpu", "seqused_ori_kv_cpu")
    }
    # Modes 0 and 3 ignore window bounds.  The arch35 binding rejects bounds
    # other than -1 outside sliding-window mode, so normalize both generations
    # before calling the shared CANN 9.2/9.3 sparse MLA binding.
    if args.get("ori_mask_mode", 4) != 4:
        args["ori_win_left"] = -1
        args["ori_win_right"] = -1
    out, lse = _cann_920_fn(q, **args)
    if not kwargs.get("return_softmax_lse", False):
        lse = torch.empty(0, dtype=torch.float32, device=q.device)
    return out, lse


def _uses_native_sparse_inputs(kwargs):
    return kwargs.get("ori_sparse_indices") is not None


@register_impl(
    "attention.sparse_flash_mla",
    "ops_transformers_cann910",
    supported_generations={Generation.ARCH22},
)
def _ops_transformers_cann910(q, **kwargs):
    if _uses_native_sparse_inputs(kwargs):
        raise RuntimeError("Explicit sparse inputs require impl='ascendc' on CANN 9.1")
    return _cann_9_1_sparse_flash_mla(q, **kwargs)


@register_impl(
    "attention.sparse_flash_mla", "ascendc", supported_generations={Generation.ARCH22}
)
def _ascendc(q, **kwargs):
    if not _uses_native_sparse_inputs(kwargs):
        raise RuntimeError(
            "Window-only inputs require impl='ops_transformers_cann910' on CANN 9.1"
        )
    return _cann_9_1_sparse_flash_mla(q, **kwargs)


def _cann_9_1_sparse_flash_mla(q, **kwargs):
    global _cann_910_fn
    indices = kwargs.get("ori_sparse_indices")
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.1."):
        raise RuntimeError(
            f"This implementation requires CANN 9.1.x, got {cann_version}"
        )
    if indices is not None:
        op = torch.ops.npu.sparse_attn_sharedkv
    else:
        if _cann_910_fn is None:
            from ..._third_party.sgl_cann_recipes_infer import npu_sparse_attn_sharedkv

            _cann_910_fn = npu_sparse_attn_sharedkv
        op = _cann_910_fn
    args = {
        key: value
        for key, value in kwargs.items()
        if key not in ("cu_seqlens_q_cpu", "seqused_ori_kv_cpu")
    }
    if args.get("layout_q", "BSND") == "TND":
        # cann_9_1 TND uses cu_seqlens_q and rejects a non-null seqused_q.
        # Its tiling diagnostic misleadingly reports that seqused_q is null.
        args.pop("seqused_q", None)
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
    if kwargs.get("ori_mask_mode", 4) == 0 and indices is None:
        raise ValueError(
            "cann_9_1 explicit sparse attention requires ori_sparse_indices"
        )
    if indices is not None:
        if kwargs.get("cmp_kv") is not None:
            raise RuntimeError(
                "cann_9_1 DSpark explicit original KV cannot be combined with compressed KV"
            )
        args["ori_sparse_indices"] = cann_9_1_dspark_kv_indices_to_physical_slots(
            indices,
            kwargs.get("ori_topk_length"),
            q,
            kwargs.get("ori_block_table"),
            kwargs["ori_kv"],
            kwargs.get("cu_seqlens_q"),
            kwargs.get("layout_q", "BSND"),
        )
    args.pop("has_ori_kv", None)
    args.pop("has_cmp_kv", None)
    out, lse = op(q, **args)
    if not kwargs.get("return_softmax_lse", False):
        lse = torch.empty(0, dtype=torch.float32, device=q.device)
    return out, lse


@register_impl("attention.sparse_flash_mla", "torch_native")
def _torch_sparse_flash_mla(q, **kwargs):
    global _reference_metadata_type, _torch_native_dspark_fn, _torch_native_standard_fn
    if _reference_metadata_type is None:
        from ...implementation.torch_native.attention.dsv4_sparse_mla_metadata import (
            DSV4SparseMLAMetadata,
        )

        _reference_metadata_type = DSV4SparseMLAMetadata

    # DSpark and migrated tests carry independently built reference descriptors.
    # The upstream reference additionally covers BSND/SWA/CSA/HCA inputs with
    # opaque production metadata and the bundled CANN 9.2/9.3 LSE layout.
    if (
        isinstance(kwargs.get("metadata"), _reference_metadata_type)
        or kwargs.get("ori_sparse_indices") is not None
    ):
        if _torch_native_dspark_fn is None:
            from ...implementation.torch_native.attention.dsv4_sparse_mla import (
                dsv4_sparse_mla,
            )

            _torch_native_dspark_fn = dsv4_sparse_mla
        op = _torch_native_dspark_fn
    else:
        if _torch_native_standard_fn is None:
            from ...implementation.torch_native.attention.sparse_flash_mla import (
                sparse_flash_mla,
            )

            _torch_native_standard_fn = sparse_flash_mla
        op = _torch_native_standard_fn
    return op(
        q,
        **{
            key: value
            for key, value in kwargs.items()
            if key not in ("cu_seqlens_q_cpu", "seqused_ori_kv_cpu")
        },
    )


@register_operator("attention.sparse_flash_mla")
def sparse_flash_mla(q, *, impl="auto", **kwargs):
    """Compute BF16 shared-KV sparse attention; return output and LSE.

    impl: auto (SDK-selected), ops_transformers_cann910, ascendc, cann_ops_transformers_cann920, or torch_native.
    torch_native is an eager correctness reference, not a graph fallback.
    """
    return get_impl_by_name("attention.sparse_flash_mla", impl)(q, **kwargs)
