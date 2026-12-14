"""Dense FlashAttn and metadata from the wheel's arch35/CANN >= 9.2.0 profile."""

import importlib
import inspect
import json
from functools import lru_cache
from pathlib import Path

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_BUNDLE = "sgl_kernel_npu._third_party.sgl_ops_transformer"
_EXPORTS = ("flash_attn", "flash_attn_metadata")
_BACKEND = "cann_ops_transformers_cann920"
_TORCH_NAMESPACE = "sgl_kernel_npu_dense_flash_attn"
_GENERATIONS = {Generation.ARCH35}


def _supported_cann_version(version):
    # Build manifests and SDK detection use exact major.minor.patch releases.
    return tuple(map(int, version.split("."))) >= (9, 2, 0)


def _pair_is_packaged():
    """Consult the installed wheel, not registry declarations or external packages."""
    package = Path(__file__).resolve().parents[2]
    manifest_path = package / "_build_manifest.json"
    if not manifest_path.is_file():
        if (package / "_third_party/sgl_ops_transformer").exists():
            raise RuntimeError("Bundled ops-transformer has no build manifest")
        return False

    # Invalid JSON/structure must not be reported as an absent optional feature.
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema_version"] != 1:
        raise RuntimeError("Unsupported SGLang kernel build manifest schema")
    if manifest["arch_version"] != "3510":
        return False
    dependencies = manifest["third_party"]
    if not isinstance(dependencies, list):
        raise TypeError("Build manifest third_party must be a list")
    for dependency in dependencies:
        if dependency["name"] != "sgl_ops_transformer":
            continue
        if dependency["python_package"] != "sgl_ops_transformer":
            raise RuntimeError("Unexpected bundled ops-transformer package name")
        if dependency["arch_version"] != "3510" or not _supported_cann_version(
            dependency["cann_version"]
        ):
            return False
        if not isinstance(dependency["ops"], (list, dict)):
            raise TypeError("Build manifest ops must be a list or mapping")
        if not set(_EXPORTS).issubset(dependency["ops"]):
            return False
        if not isinstance(dependency["python_bindings"], bool):
            raise TypeError("Build manifest python_bindings must be boolean")
        if dependency["binding"] not in ("upstream_jit", "vendor_only"):
            raise RuntimeError("Unexpected ops-transformer binding type")
        if dependency["python_bindings"] != (dependency["binding"] == "upstream_jit"):
            raise RuntimeError("Inconsistent ops-transformer binding manifest")
        return dependency["python_bindings"]
    return False


def _validate_pair(functions, binding):
    """Check dispatcher identity/ABI before loading or executing the bridge."""
    from torch._C import parse_schema

    declarations = binding.flash_attn_op_builder.schema()
    if not isinstance(declarations, (list, tuple)) or len(declarations) != 2:
        raise RuntimeError("Unexpected bundled dense FlashAttn schema declarations")
    expected = {}
    for declaration in declarations:
        schema = parse_schema(f"{_TORCH_NAMESPACE}::{declaration}")
        if schema.name in expected:
            raise RuntimeError("Duplicate bundled dense FlashAttn schema declaration")
        expected[schema.name] = schema

    for name, function in zip(_EXPORTS, functions):
        schema = expected.get(f"{_TORCH_NAMESPACE}::{name}")
        public_arguments = tuple(
            key for key in inspect.signature(globals()[name]).parameters if key != "impl"
        )
        actual = getattr(getattr(function, "default", None), "_schema", None)
        if (
            schema is None
            or tuple(arg.name for arg in schema.arguments) != public_arguments
            or str(actual) != str(schema)
            or function is not getattr(binding, name)
        ):
            raise RuntimeError(
                f"Bundled {name} dispatcher ABI mismatch: expected {schema}, got {actual}. "
                "Rebuild and reinstall sgl-kernel-npu with the isolated dense FlashAttn "
                "bindings; external cann_ops_transformer registrations must not be reused."
            )


@lru_cache(maxsize=1)
def _load_pair():
    if not _pair_is_packaged():
        raise RuntimeError(
            "This wheel does not bundle dense flash_attn and flash_attn_metadata "
            "for arch35/CANN >= 9.2.0; rebuild with the ops_transformer profile"
        )
    # Once the manifest declares the pair, missing modules/exports, load errors
    # and ABI failures are broken installations. Intentionally do not catch them.
    ops = importlib.import_module(_BUNDLE + ".ops")
    functions = tuple(getattr(ops, name) for name in _EXPORTS)
    for name, function in zip(_EXPORTS, functions):
        if not callable(function):
            raise TypeError(f"Bundled {name} is not callable")

    # In the pinned source both exports share this builder. Importing ops only
    # registers schemas; load the existing C++ bridge too, without calling an
    # attention/metadata kernel. The upstream loader may JIT-build it on first
    # use. This avoids reporting True for a merely registered, broken binding.
    binding = importlib.import_module(_BUNDLE + ".ops.attention.flash_attn.flash_attn")
    _validate_pair(functions, binding)
    extension = binding.flash_attn_op_builder.load()
    for name in _EXPORTS:
        if not callable(getattr(extension, name)):
            raise TypeError(f"Bundled extension entry {name} is not callable")
    return functions


def supports_dense_flash_attn_sinks():
    """Whether this wheel can load the native dense sink-attention pair.

    False means unsupported architecture/CANN profile or optional bindings not
    packaged. Hardware/SDK detection, manifest, import and C++ loading errors
    propagate. Only the wheel's private ops-transformer package is considered.

    No NPU tensor is allocated and no NPU kernel is launched by this query. The
    upstream C++ bridge loader may compile on its first use. Success establishes
    isolated dispatcher ABI compatibility and Python/native bridge loadability.
    ACLNN symbols are resolved on execution;
    this query does not validate them, device kernels, numerical accuracy or
    any particular shape or SWA window. Execution errors also propagate.
    """
    if get_hardware().generation not in _GENERATIONS:
        return False
    # A wheel without this optional pair needs no SDK discovery or native load.
    # Once a candidate is declared, SDK/extension errors must still propagate.
    if not _pair_is_packaged() or not _supported_cann_version(detect_cann_version()):
        return False
    _load_pair()
    return True


def _require_cann_version():
    version = detect_cann_version()
    if not _supported_cann_version(version):
        raise RuntimeError(
            f"Dense FlashAttn requires CANN >= 9.2.0; detected CANN {version}"
        )


@register_impl("attention.flash_attn", "auto", supported_generations=_GENERATIONS)
@register_impl(
    "attention.flash_attn", _BACKEND, supported_generations=_GENERATIONS
)
def _cann_impl(*args, **kwargs):
    _require_cann_version()
    return _load_pair()[0](*args, **kwargs)


@register_impl(
    "attention.flash_attn_metadata", "auto", supported_generations=_GENERATIONS
)
@register_impl(
    "attention.flash_attn_metadata", _BACKEND, supported_generations=_GENERATIONS
)
def _cann_metadata(*args, **kwargs):
    _require_cann_version()
    return _load_pair()[1](*args, **kwargs)


@register_operator("attention.flash_attn")
def flash_attn(
    q,
    k,
    v,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None,
    *,
    impl="auto",
):
    """Forward the pinned CANN dense FlashAttn schema without a fallback.

    Both auto and cann_ops_transformers_cann920 require arch35 with CANN
    >= 9.2.0 and require the native pair to be packaged in the installed wheel.
    Parameters/defaults match the bundled d2f3da154d26a02e220dbd224f74dd1e5368b925
    binding; inputs are passed unchanged. This is not sparse MLA or quantized FA.
    Dropout defaults to disabled; seed and offset are forwarded to the native op.

    For BF16 paged GQA: q is TND [T, Hq, D], k/v are PA_BBND
    [pages, page_size, Hkv, D], block_table is INT32 [B, max_pages], and sinks
    are FP32 [Hq] logits added to the softmax denominator (with no value row).
    cu_seqlens_q starts with zero; seqused_kv includes the prefix, and paged KV
    uses cu_seqlens_kv=None. Supply the actual flash_attn_metadata result and
    matching lengths, maximum lengths, layouts and masking attributes.

    mask_mode=3 is right-aligned causal, with win_left=win_right=-1. Mode 4
    takes sliding-window bounds. The tests propose left=127/right=0 for an
    inclusive 128-token GPT-OSS window; this mapping awaits device validation.
    Both modes require the pinned operator's compressed INT8 mask.

    Returns (output, softmax_lse). Output uses q.dtype and layout_out; TND is
    [T, Hq, Dv]. LSE is FP32 [Hq, T] for TND when enabled, otherwise shape [0].
    """
    return get_impl_by_name("attention.flash_attn", impl)(
        q,
        k,
        v,
        block_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        sinks=sinks,
        attn_mask=attn_mask,
        metadata=metadata,
        softmax_scale=softmax_scale,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_out=layout_out,
        return_softmax_lse=return_softmax_lse,
        dropout_p=dropout_p,
        seed=seed,
        offset=offset,
    )


@register_operator("attention.flash_attn_metadata")
def flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    head_dim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    mask_mode=None,
    win_left=None,
    win_right=None,
    layout_q=None,
    layout_kv=None,
    layout_out=None,
    is_grad_enabled=False,
    dropout_p=0.0,
    impl="auto",
):
    """Build opaque native scheduling metadata; no attention computation.

    None scalar defaults are normalized to the pinned native ABI: mask mode 0,
    BSND layouts and -1 for unspecified dimensions, maxima and window bounds.
    TND requires cumulative lengths; paged KV requires seqused_kv. Dense BSND
    and BNSD may omit length tensors when batch_size and positive Q/KV maxima
    are supplied. Otherwise a length tensor must establish the missing length.
    No tensor values are read or copied to infer maxima.

    Pass lengths, layouts, maxima, mask/window and dropout attributes matching
    flash_attn; the pair cannot validate consistency between calls. Length
    tensors are INT32; paged KV uses cu_seqlens_kv=None. For inference use
    is_grad_enabled=False and dropout_p=0.0. batch_size is the request count.

    Returns a one-dimensional INT32 NPU tensor with upstream-defined capacity;
    callers must not hard-code its size. auto and cann_ops_transformers_cann920
    both require arch35 with CANN >= 9.2.0 and use only the wheel's bundled
    implementation. Registration alone does not imply the pair is packaged.
    """
    layout_q = "BSND" if layout_q is None else layout_q
    layout_kv = "BSND" if layout_kv is None else layout_kv
    layout_out = "BSND" if layout_out is None else layout_out
    if layout_q == "TND":
        if cu_seqlens_q is None:
            raise ValueError("layout_q=TND requires cu_seqlens_q")
    elif layout_q in ("BSND", "BNSD"):
        if cu_seqlens_q is not None:
            raise ValueError(f"layout_q={layout_q} does not accept cu_seqlens_q")
        if seqused_q is None:
            if max_seqlen_q is None or max_seqlen_q <= 0:
                raise ValueError(
                    f"layout_q={layout_q} requires seqused_q or positive max_seqlen_q"
                )
            if batch_size is None or batch_size <= 0:
                raise ValueError(
                    f"layout_q={layout_q} requires seqused_q or positive batch_size"
                )
    else:
        raise ValueError(f"Unsupported layout_q: {layout_q}")

    if layout_kv == "TND":
        if cu_seqlens_kv is None:
            raise ValueError("layout_kv=TND requires cu_seqlens_kv")
    elif layout_kv in ("PA_BBND", "PA_BNBD", "PA_NZ"):
        if seqused_kv is None:
            raise ValueError(f"layout_kv={layout_kv} requires seqused_kv")
    elif layout_kv in ("BSND", "BNSD"):
        if cu_seqlens_kv is not None:
            raise ValueError(f"layout_kv={layout_kv} does not accept cu_seqlens_kv")
        if seqused_kv is None and (max_seqlen_kv is None or max_seqlen_kv <= 0):
            raise ValueError(
                f"layout_kv={layout_kv} requires seqused_kv or positive max_seqlen_kv"
            )
    else:
        raise ValueError(f"Unsupported layout_kv: {layout_kv}")

    max_seqlen_q = -1 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_kv = -1 if max_seqlen_kv is None else max_seqlen_kv
    if is_grad_enabled and (max_seqlen_q < 0 or max_seqlen_kv < 0):
        raise ValueError("is_grad_enabled=True requires nonnegative Q and KV maxima")

    return get_impl_by_name("attention.flash_attn_metadata", impl)(
        num_heads_q,
        num_heads_kv,
        head_dim,
        head_dim_v=-1 if head_dim_v is None else head_dim_v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        batch_size=-1 if batch_size is None else batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        mask_mode=0 if mask_mode is None else mask_mode,
        win_left=-1 if win_left is None else win_left,
        win_right=-1 if win_right is None else win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_out=layout_out,
        is_grad_enabled=is_grad_enabled,
        dropout_p=dropout_p,
    )
