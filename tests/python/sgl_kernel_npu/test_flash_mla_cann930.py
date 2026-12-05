"""CPU coverage for the CANN 9.3 Flash MLA argument adapters."""

import sys
from importlib import import_module
from inspect import signature
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, sentinel

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "python/sgl_kernel_npu/sgl_kernel_npu"


@pytest.fixture
def flash_mla_module(monkeypatch):
    # Load the production registry and operator without importing the NPU wheel.
    namespace = "_flash_mla_cann930_tests"
    for relative in ("", "operators", "operators.attention"):
        name = f"{namespace}.{relative}" if relative else namespace
        package = ModuleType(name)
        package.__path__ = [str(SOURCE.joinpath(*relative.split(".")))]
        monkeypatch.setitem(sys.modules, name, package)

    try:
        generation = import_module(f"{namespace}.operators.utils.generation")
        monkeypatch.setattr(
            generation,
            "get_hardware",
            lambda: generation.Hardware(3510, generation.Generation.ARCH35),
        )
        module = import_module(f"{namespace}.operators.attention.flash_mla")
        monkeypatch.setattr(module, "detect_cann_version", lambda: "9.3.0")
        yield module
    finally:
        for name in tuple(sys.modules):
            if name.startswith(f"{namespace}."):
                sys.modules.pop(name)


@pytest.fixture
def system_ops(monkeypatch):
    package = ModuleType("cann_ops_transformer")
    package.ops = ModuleType("cann_ops_transformer.ops")
    package.ops.flash_mla = Mock(return_value=(sentinel.output, sentinel.lse))
    package.ops.flash_mla_metadata = Mock(return_value=sentinel.metadata)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.ops.__name__, package.ops)
    return package.ops


@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
@pytest.mark.parametrize(
    ("name", "args", "argument", "value"),
    [
        ("flash_mla", (sentinel.q, sentinel.k), "sinks", sentinel.sinks),
        ("flash_mla", (sentinel.q, sentinel.k), "win_left", 16),
        ("flash_mla", (sentinel.q, sentinel.k), "win_right", 4),
        ("flash_mla_metadata", (sentinel.lengths, 16, 1), "win_left", 16),
        ("flash_mla_metadata", (sentinel.lengths, 16, 1), "win_right", 4),
    ],
)
def test_removed_argument_is_rejected(
    flash_mla_module, system_ops, name, args, argument, value, positional
):
    operator = getattr(flash_mla_module, name)
    kwargs = {argument: value}
    if positional:
        bound = signature(operator).bind(*args, **kwargs)
        bound.apply_defaults()
        args, kwargs = bound.args, bound.kwargs
    with pytest.raises(ValueError, match=f"system {name} does not support {argument}="):
        operator(*args, **kwargs)
    getattr(system_ops, name).assert_not_called()


@pytest.mark.parametrize("impl", ["auto", "cann_ops_transformers_cann930"])
def test_flash_mla_forwards_supported_arguments(flash_mla_module, system_ops, impl):
    result = flash_mla_module.flash_mla(
        sentinel.q,
        sentinel.k,
        attn_mask=sentinel.mask,
        return_softmax_lse=True,
        impl=impl,
    )
    assert result == (sentinel.output, sentinel.lse)
    system_ops.flash_mla.assert_called_once_with(
        sentinel.q,
        sentinel.k,
        block_table=None,
        cache_seqlens=None,
        cu_seqlens_q=None,
        seqused_q=None,
        attn_mask=sentinel.mask,
        metadata=None,
        head_dim_v=512,
        softmax_scale=1.0,
        mask_mode=0,
        max_seqlen_q=-1,
        max_seqlen_kv=-1,
        layout_q="BSND",
        layout_kv="PA_BBND",
        layout_out="BSND",
        return_softmax_lse=True,
    )


@pytest.mark.parametrize("impl", ["auto", "cann_ops_transformers_cann930"])
def test_flash_mla_metadata_forwards_supported_arguments(
    flash_mla_module, system_ops, impl
):
    result = flash_mla_module.flash_mla_metadata(
        sentinel.lengths, 16, 1, max_seqlen_kv=256, impl=impl
    )
    assert result is sentinel.metadata
    system_ops.flash_mla_metadata.assert_called_once_with(
        sentinel.lengths,
        16,
        1,
        cu_seqlens_q=None,
        seqused_q=None,
        max_seqlen_q=-1,
        max_seqlen_kv=256,
        head_dim_qk=576,
        head_dim_v=512,
        mask_mode=0,
        layout_q="BSND",
    )
