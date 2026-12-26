"""Exercise registered DeepGEMM entry points without allocating an EP group."""

import sys
from importlib import import_module
from types import ModuleType
from unittest.mock import Mock, sentinel

import pytest


@pytest.fixture
def providers(monkeypatch):
    adapter = import_module("sgl_kernel_npu.operators.moe.deepgemm_mega_moe")
    adapter._provider.cache_clear()
    modules = {}
    for name in ("deep_gemm", "deep_gemm_pod"):
        module = ModuleType(name)
        module.SymmBuffer = type(
            "SymmBuffer", (), {"__init__": Mock(return_value=None)}
        )
        module.fp8_fp4_mega_moe = Mock(return_value=None)
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    yield modules
    adapter._provider.cache_clear()


def make_buffer(**kwargs):
    from sgl_kernel_npu.operators.moe import get_deepgemm_mega_moe_buffer

    return get_deepgemm_mega_moe_buffer(
        sentinel.group, 384, 4096, 6, 5120, 2304, **kwargs
    )


@pytest.mark.parametrize("impl", ["auto", "deep_gemm", "deep_gemm_pod"])
def test_buffer_and_launch_use_same_provider(providers, impl):
    from sgl_kernel_npu.operators.moe import deepgemm_mega_moe
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
    from sgl_kernel_npu.operators.utils.registry import UnsupportedGenerationError

    if get_hardware().generation != Generation.ARCH35:
        with pytest.raises(UnsupportedGenerationError):
            make_buffer(impl=impl)
        return

    provider = providers["deep_gemm" if impl == "auto" else impl]
    root = make_buffer(impl=impl, num_shared_experts=1)
    view = make_buffer(impl=impl, base=root, num_shared_experts=1)
    provider.SymmBuffer.__init__.assert_called_with(
        sentinel.group, 384, 4096, 6, 5120, 2304, base=root, num_shared_experts=1
    )
    args = (sentinel.y, sentinel.gate_up, sentinel.down, view)
    options = {
        "shared_l1_weights": sentinel.shared_up,
        "shared_l2_weights": sentinel.shared_down,
        "shared_routed_post_scale": 1.0,
        "low_latency": True,
        "num_ai_cores": 20,
    }
    assert deepgemm_mega_moe(*args, impl=impl, **options) is None
    provider.fp8_fp4_mega_moe.assert_called_once_with(*args, **options)


def test_unknown_impl_never_launches(providers):
    from sgl_kernel_npu.operators.utils.registry import ImplementationNotFoundError

    with pytest.raises(ImplementationNotFoundError):
        make_buffer(impl="cann_ops_transformer")
    for module in providers.values():
        module.SymmBuffer.__init__.assert_not_called()


@pytest.fixture
def arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("Requires ARCH35 registration")


def test_reject_foreign_handle_before_dispatch(arch35, providers):
    from sgl_kernel_npu.operators.moe import deepgemm_mega_moe

    buffer = make_buffer()
    with pytest.raises(TypeError, match="deep_gemm_pod.SymmBuffer"):
        make_buffer(impl="deep_gemm_pod", base=buffer)
    with pytest.raises(TypeError, match="deep_gemm_pod.SymmBuffer"):
        deepgemm_mega_moe(
            sentinel.y, sentinel.up, sentinel.down, buffer, impl="deep_gemm_pod"
        )
    providers["deep_gemm_pod"].fp8_fp4_mega_moe.assert_not_called()


def test_missing_provider_does_not_fall_back(arch35, providers, monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    with pytest.raises(ModuleNotFoundError, match="deep_gemm"):
        make_buffer()
    providers["deep_gemm_pod"].SymmBuffer.__init__.assert_not_called()


def test_default_forward_preserves_provider_defaults(arch35, providers):
    from sgl_kernel_npu.operators.moe import deepgemm_mega_moe

    # Omitting the scale and explicitly passing 1.0 select different kernels.
    args = (sentinel.y, sentinel.gate_up, sentinel.down, make_buffer())
    deepgemm_mega_moe(*args)
    providers["deep_gemm"].fp8_fp4_mega_moe.assert_called_once_with(*args)
